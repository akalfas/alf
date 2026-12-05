"""Right-aligned 1,000 ms KWS dataset, online augmentations, and collector ZIP loader.

Why right-align training clips (`15-165 ms` from the right edge)?
At inference time, the browser streams a causal 1,000 ms ring buffer every 35 ms. Placing the
end of each training word near the right edge teaches the network to fire ~50-150 ms after the
speaker finishes the word, while still fitting long ~850 ms drawn-out commands without clipping.

Train/val discipline:
- Validation split (`val_set`) contains only real human recordings (when present), split before
  any augmentation so augmented copies of the same recording never leak across train and val.
- Real training clips are upweighted 3x and class `unknown` 2x via `WeightedRandomSampler`.
"""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .config import (
    CLASS_TO_IDX,
    CLASSES,
    NUM_FRAMES,
    SAMPLE_RATE,
    TAIL_MARGIN_MAX_MS,
    TAIL_MARGIN_MIN_MS,
    WINDOW_SAMPLES,
)
from .dsp import extract_log_mel_np, trim_silence


@dataclass(frozen=True)
class AudioClipRecord:
    """Metadata and preloaded 16 kHz mono waveform for a single KWS sample."""

    label: str
    class_idx: int
    waveform: np.ndarray  # float32 1D @ 16 kHz
    is_real: bool
    env: str = "synthetic"
    source_path: str = ""


def load_wav_16k(path: Path) -> np.ndarray | None:
    """Read WAV/FLAC/MP3 audio via soundfile, convert to mono float32, and resample to 16 kHz."""
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        return None

    if audio.size == 0 or not np.all(np.isfinite(audio)):
        return None

    mono = np.mean(audio, axis=1).astype(np.float32)
    if sr != SAMPLE_RATE:
        gcd = math.gcd(int(sr), SAMPLE_RATE)
        up = SAMPLE_RATE // gcd
        down = int(sr) // gcd
        mono = scipy.signal.resample_poly(mono, up, down).astype(np.float32)

    if mono.size < int(0.08 * SAMPLE_RATE):  # Drop corrupt <80 ms fragments
        return None
    return mono


def unpack_collector_zips(real_dir: Path) -> Path:
    """Unpack any `alf_kws_raw_*.zip` archives inside `real_dir` into `real_dir/unpacked/`."""
    unpacked_root = real_dir / "unpacked"
    for zip_path in sorted(real_dir.glob("*.zip")):
        target_dir = unpacked_root / zip_path.stem
        marker = target_dir / ".unpacked_ok"
        if marker.exists():
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        marker.write_text("ok\n", encoding="utf-8")
    return unpacked_root


def discover_audio_records(root_dir: Path, is_real: bool) -> tuple[list[AudioClipRecord], dict]:
    """Scan `<label>/*.wav` folders (and optional `manifest.json`), filtering invalid clips."""
    records: list[AudioClipRecord] = []
    stats = {"scanned": 0, "valid": 0, "dropped_invalid": 0, "clipping_warnings": 0, "by_class": {}}

    if not root_dir.exists():
        return records, stats

    manifest_env_by_rel: dict[str, str] = {}
    for manifest_path in root_dir.rglob("manifest.json"):
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            base = manifest_path.parent
            for item in entries:
                fname = item.get("filename", "")
                if fname:
                    manifest_env_by_rel[str((base / fname).resolve())] = str(item.get("env", "unknown"))
        except Exception:
            continue

    for wav_path in sorted(root_dir.rglob("*.wav")):
        label = wav_path.parent.name.lower().strip()
        if label not in CLASS_TO_IDX:
            continue
        stats["scanned"] += 1
        mono = load_wav_16k(wav_path)
        if mono is None:
            stats["dropped_invalid"] += 1
            continue

        peak = float(np.max(np.abs(mono)))
        if peak > 0.98:
            stats["clipping_warnings"] += 1

        resolved = str(wav_path.resolve())
        env = manifest_env_by_rel.get(resolved)
        if not env:
            stem_parts = wav_path.stem.split("_")
            env = stem_parts[1] if len(stem_parts) >= 2 else ("real" if is_real else "synthetic")

        rec = AudioClipRecord(
            label=label,
            class_idx=CLASS_TO_IDX[label],
            waveform=mono if label == "noise" else trim_silence(mono),
            is_real=is_real,
            env=env,
            source_path=str(wav_path),
        )
        records.append(rec)
        stats["valid"] += 1
        stats["by_class"][label] = stats["by_class"].get(label, 0) + 1

    return records, stats


def split_real_train_val(
    real_records: list[AudioClipRecord],
    val_fraction: float = 0.22,
    seed: int = 42,
) -> tuple[list[AudioClipRecord], list[AudioClipRecord]]:
    """Stratified split of real human recordings by `(label, env)` before featurization."""
    rng = np.random.default_rng(seed)
    buckets: dict[tuple[str, str], list[AudioClipRecord]] = {}
    for rec in real_records:
        buckets.setdefault((rec.label, rec.env), []).append(rec)

    train_split: list[AudioClipRecord] = []
    val_split: list[AudioClipRecord] = []

    for group in buckets.values():
        indices = rng.permutation(len(group))
        n_val = max(1, int(round(len(group) * val_fraction))) if len(group) >= 4 else (1 if len(group) >= 2 else 0)
        for rank, idx in enumerate(indices):
            if rank < n_val:
                val_split.append(group[int(idx)])
            else:
                train_split.append(group[int(idx)])

    return train_split, val_split


def expand_long_noise_records(records: list[AudioClipRecord]) -> list[AudioClipRecord]:
    """Slice multi-second `noise` recordings into non-overlapping 750 ms windows AFTER splitting.

    Prevents any group leakage between train and validation while turning an 8-second
    held-out real ambient recording into 10 independent validation windows.
    """
    expanded: list[AudioClipRecord] = []
    for rec in records:
        if rec.label != "noise" or rec.waveform.size < WINDOW_SAMPLES * 2:
            expanded.append(rec)
            continue
        n_chunks = rec.waveform.size // WINDOW_SAMPLES
        for k in range(n_chunks):
            chunk = rec.waveform[k * WINDOW_SAMPLES : (k + 1) * WINDOW_SAMPLES].copy()
            expanded.append(
                AudioClipRecord(
                    label=rec.label,
                    class_idx=rec.class_idx,
                    waveform=chunk,
                    is_real=rec.is_real,
                    env=rec.env,
                    source_path=f"{rec.source_path}#chunk{k:02d}",
                )
            )
    return expanded


def _synthesize_ambient_bed(rng: np.random.Generator, length: int = WINDOW_SAMPLES) -> np.ndarray:
    """Procedural pink/wind/footstep room noise bed when real noise clips are scarce."""
    white = rng.standard_normal(length).astype(np.float32)
    # 1-pole low-pass for warm indoor/outdoor wind rumble + light high-freq hiss
    alpha = float(rng.uniform(0.82, 0.96))
    b = np.array([1.0 - alpha], dtype=np.float32)
    a = np.array([1.0, -alpha], dtype=np.float32)
    pinkish = scipy.signal.lfilter(b, a, white).astype(np.float32)
    bed = 0.75 * pinkish + 0.25 * white

    # Occasional soft clothing rustle / footstep transient
    if rng.random() < 0.35:
        pos = int(rng.integers(0, max(1, length - 1200)))
        burst_len = int(rng.integers(400, 1200))
        env = np.hanning(burst_len).astype(np.float32)
        bed[pos : pos + burst_len] += rng.standard_normal(burst_len).astype(np.float32) * env * 0.8

    rms = float(np.sqrt(np.mean(bed.astype(np.float64) ** 2) + 1e-12))
    return (bed / rms) * float(rng.uniform(0.004, 0.045))


def _warp_intonation_and_tempo(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Time-varying resample warp that varies speaking speed (0.75x-1.35x) AND bends pitch/vowel contour.

    Simulates both crisp clipped commands and drawn-out / rising / falling intonations
    without introducing phase-vocoder metallic artifacts on short plosives/sibilants.
    """
    if x.size < 32:
        return x
    base_rate = float(rng.uniform(0.76, 1.34))
    contour_tilt = float(rng.uniform(-0.28, 0.28))  # <0 elongates/lowers coda; >0 rises/clips coda
    new_len = max(32, int(round(x.size / base_rate)))
    u = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
    # Smooth quadratic cumulative phase warp mapping u in [0, 1] -> [0, 1] monotonically
    warped_u = np.clip(u + contour_tilt * u * (1.0 - u), 0.0, 1.0)
    grid = (warped_u * float(x.size - 1)).astype(np.float32)
    return np.interp(grid, np.arange(x.size, dtype=np.float32), x).astype(np.float32)


def _apply_synthetic_rir(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Convolve with a lightweight stochastic room impulse response (RT60 = 120-420 ms)."""
    rt60 = float(rng.uniform(0.12, 0.42))
    rir_len = int(min(0.35, rt60) * SAMPLE_RATE)
    t = np.arange(rir_len, dtype=np.float32) / float(SAMPLE_RATE)
    decay = np.exp(-6.9078 * t / rt60).astype(np.float32)
    rir = rng.standard_normal(rir_len).astype(np.float32) * decay * 0.14
    rir[0] = 1.0  # Direct path
    for _ in range(3):
        early_idx = int(rng.integers(24, min(480, rir_len)))
        rir[early_idx] += float(rng.uniform(0.15, 0.45)) * (1.0 if rng.random() < 0.5 else -1.0)
    rir /= float(np.sqrt(np.sum(rir.astype(np.float64) ** 2) + 1e-12))
    wet = scipy.signal.fftconvolve(x, rir, mode="full")[: x.size]
    return wet.astype(np.float32)


class RightAlignedKWSDataset(Dataset):
    """Constructs 750 ms right-aligned windows (`[40, 73]` Log-Mel) with online augmentation."""

    def __init__(
        self,
        records: list[AudioClipRecord],
        noise_pool: list[np.ndarray] | None = None,
        is_train: bool = True,
        seed: int = 1234,
    ) -> None:
        super().__init__()
        self.records = records
        self.noise_pool = noise_pool or []
        self.unknown_pool = [r.waveform for r in records if r.label == "unknown" and r.waveform.size > 800]
        self.is_train = is_train
        self.base_seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def _sample_noise_bed(self, rng: np.random.Generator) -> np.ndarray:
        if self.noise_pool and (not self.is_train or rng.random() < 0.75):
            clip = self.noise_pool[int(rng.integers(0, len(self.noise_pool)))]
            if clip.size >= WINDOW_SAMPLES:
                start = int(rng.integers(0, clip.size - WINDOW_SAMPLES + 1))
                return clip[start : start + WINDOW_SAMPLES].copy()
            reps = (WINDOW_SAMPLES // max(1, clip.size)) + 2
            tiled = np.tile(clip, reps)
            return tiled[:WINDOW_SAMPLES].copy()
        return _synthesize_ambient_bed(rng, WINDOW_SAMPLES)

    def _apply_mel_prosody_invariance(self, log_mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """F0 pitch-band invariance + Lombard spectral tilt WITHOUT distorting F1/F2 vowel formants."""
        n_mels, _ = log_mel.shape
        out = log_mel.copy()

        # 1. Perturb fundamental pitch band (bins 0..8, ~60-480 Hz) so low calm F0 vs high
        # excited F0 cannot dominate classification while F1/F2 formants (bins 9..39) stay crisp!
        if rng.random() < 0.80:
            f0_gain = float(rng.uniform(-0.95, 0.95))
            f0_shift = int(rng.integers(-2, 3))
            low_band = out[:9, :].copy()
            if f0_shift > 0:
                out[f0_shift:9, :] = low_band[: 9 - f0_shift, :]
            elif f0_shift < 0:
                out[: 9 + f0_shift, :] = low_band[-f0_shift:9, :]
            taper = np.linspace(1.0, 0.0, 9, dtype=np.float32)[:, np.newaxis]
            out[:9, :] += f0_gain * taper

        # 2. Gentle multi-speaker formant shift (±0.85 Mel bins = ±6% vocal tract length)
        # so new speakers (different male/female vocal tracts) generalize cleanly without merging /u/ and /ə/!
        if rng.random() < 0.70:
            vtlp_scale = float(rng.uniform(0.94, 1.06))
            bins = np.arange(n_mels, dtype=np.float64)
            src = np.clip(bins * vtlp_scale, 0.0, float(n_mels - 1))
            i0 = np.floor(src).astype(np.int32)
            i1 = np.minimum(n_mels - 1, i0 + 1)
            fr = (src - i0).astype(np.float32)[:, np.newaxis]
            out = (1.0 - fr) * out[i0, :] + fr * out[i1, :]

        # 3. Random spectral tilt (soft/casual low-effort voice vs bright/loud projected voice)
        if rng.random() < 0.80:
            tilt_amp = float(rng.uniform(-0.75, 0.75))
            ramp = np.linspace(-tilt_amp, tilt_amp, n_mels, dtype=np.float32)[:, np.newaxis]
            out = out + ramp

        # Re-apply floored instance normalization so scale matches browser inference
        mean = float(np.mean(out, dtype=np.float64))
        std = max(float(np.sqrt(np.mean((out.astype(np.float64) - mean) ** 2))), 0.8)
        return ((out - np.float32(mean)) / np.float32(std)).astype(np.float32)

    def _apply_spec_augment(self, log_mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = log_mel.copy()
        fill_val = float(np.mean(out))

        # 1 frequency mask (max width 6 out of 40)
        f_width = int(rng.integers(1, 7))
        f0 = int(rng.integers(0, max(1, out.shape[0] - f_width + 1)))
        out[f0 : f0 + f_width, :] = fill_val

        # 1 light time mask (max width 4), strictly sparing the rightmost 22 frames so
        # initial onset syllables (`cul-` vs `mân-` / `căl-`) are never wiped out!
        safe_time_limit = max(1, NUM_FRAMES - 22)
        t_width = int(rng.integers(1, 5))
        t0 = int(rng.integers(0, max(1, safe_time_limit - t_width + 1)))
        out[:, t0 : t0 + t_width] = fill_val
        return out

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[index]
        seed = (self.base_seed + index * 7919 + (int(torch.randint(0, 1_000_000, (1,)).item()) if self.is_train else 0))
        rng = np.random.default_rng(seed)

        if rec.label == "noise":
            if rec.waveform.size >= WINDOW_SAMPLES:
                max_off = rec.waveform.size - WINDOW_SAMPLES
                off = int(rng.integers(0, max_off + 1)) if self.is_train else (max_off // 2)
                window = rec.waveform[off : off + WINDOW_SAMPLES].copy()
            else:
                window = self._sample_noise_bed(rng)
        else:
            word = rec.waveform.copy()
            # In Romanian casual speech, final '-p' in "stop" is often unreleased (no puff of air);
            # attenuate the final 30-55 ms burst 40% of the time so unreleased [stop̚] matches too!
            if self.is_train and rec.label == "stop" and word.size > 1600 and rng.random() < 0.42:
                taper_len = min(word.size // 3, int(rng.uniform(0.030, 0.055) * SAMPLE_RATE))
                word[-taper_len:] *= np.linspace(1.0, 0.08, taper_len, dtype=np.float32)

            if self.is_train and rng.random() < 0.82:
                word = _warp_intonation_and_tempo(word, rng)

            tail_ms = float(rng.uniform(TAIL_MARGIN_MIN_MS, TAIL_MARGIN_MAX_MS)) if self.is_train else 45.0
            tail_samples = int(round((tail_ms / 1000.0) * SAMPLE_RATE))
            end_pos = WINDOW_SAMPLES - tail_samples
            max_word_len = end_pos

            if word.size > max_word_len:
                # Keep rightmost segment containing the word completion
                word = word[-max_word_len:]

            start_pos = end_pos - word.size
            bed = self._sample_noise_bed(rng)

            # Mix continuous background noise at SNR in [+3 dB, +22 dB]
            word_rms = float(np.sqrt(np.mean(word.astype(np.float64) ** 2) + 1e-12))
            bed_rms = float(np.sqrt(np.mean(bed.astype(np.float64) ** 2) + 1e-12))
            snr_db = float(rng.uniform(3.0, 22.0)) if self.is_train else 15.0
            target_bed_rms = word_rms / (10.0 ** (snr_db / 20.0))
            if bed_rms > 1e-7:
                bed = bed * min(3.0, target_bed_rms / bed_rms)

            window = bed
            # In 20% of training samples, prepend a quiet syllable 200-350 ms earlier
            if self.is_train and self.unknown_pool and start_pos > int(0.28 * SAMPLE_RATE) and rng.random() < 0.20:
                unk = self.unknown_pool[int(rng.integers(0, len(self.unknown_pool)))]
                syl_len = min(unk.size, int(rng.integers(1200, 2800)))
                gap = int(rng.uniform(0.20, 0.35) * SAMPLE_RATE)
                syl_end = max(syl_len, start_pos - gap // 2)
                syl_start = max(0, syl_end - syl_len)
                actual_len = syl_end - syl_start
                if actual_len > 160:
                    window[syl_start:syl_end] += unk[:actual_len] * float(rng.uniform(0.18, 0.45))

            window[start_pos:end_pos] += word

            if self.is_train and rng.random() < 0.35:
                window = _apply_synthetic_rir(window, rng)

        if self.is_train:
            gain_db = float(rng.uniform(-12.0, 6.0))
            window = window * (10.0 ** (gain_db / 20.0))

        window = np.clip(window, -1.0, 1.0).astype(np.float32)
        log_mel = extract_log_mel_np(window)

        if self.is_train:
            log_mel = self._apply_mel_prosody_invariance(log_mel, rng)
            if rng.random() < 0.60:
                log_mel = self._apply_spec_augment(log_mel, rng)

        return torch.from_numpy(log_mel), torch.tensor(rec.class_idx, dtype=torch.long)


def build_weighted_sampler(records: list[AudioClipRecord]) -> WeightedRandomSampler:
    """Balance all 7 classes equally (with 1.7x on `unknown`), while upweighting real clips 5x within each class."""
    raw_weights = np.zeros(len(records), dtype=np.float64)
    class_weight_sums = np.zeros(len(CLASSES), dtype=np.float64)

    for i, rec in enumerate(records):
        within_w = 5.0 if (rec.is_real and rec.label != "noise") else 1.0
        raw_weights[i] = within_w
        class_weight_sums[rec.class_idx] += within_w

    class_weight_sums = np.maximum(class_weight_sums, 1e-8)
    target_class_share = {
        "stop": 1.18,
        "unknown": 1.65,
        "noise": 1.1,
    }

    weights: list[float] = []
    for i, rec in enumerate(records):
        cls_share = target_class_share.get(rec.label, 1.0)
        w = cls_share * (raw_weights[i] / class_weight_sums[rec.class_idx])
        weights.append(float(w))

    return WeightedRandomSampler(weights=weights, num_samples=len(records), replacement=True)


def generate_smoke_test_samples(
    samples_per_class: int = 64,
    seed: int = 7,
) -> tuple[list[AudioClipRecord], list[AudioClipRecord]]:
    """Generate distinct synthetic acoustic archetypes per class for Phase 1 smoke testing."""
    rng = np.random.default_rng(seed)
    train_recs: list[AudioClipRecord] = []
    val_recs: list[AudioClipRecord] = []

    def make_clip(label: str) -> np.ndarray:
        dur = float(rng.uniform(0.32, 0.56))
        n = int(dur * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
        f0 = float(rng.uniform(115.0, 235.0))

        if label == "sezi":
            # Sibilant high-freq onset ('ș') + front vowel harmonics ('e-i')
            sib_len = int(0.11 * SAMPLE_RATE)
            sig = np.zeros(n, dtype=np.float32)
            noise = rng.standard_normal(sib_len).astype(np.float32)
            b, a = scipy.signal.butter(3, [2200.0 / 8000.0, 6200.0 / 8000.0], btype="band")
            sig[:sib_len] = scipy.signal.lfilter(b, a, noise).astype(np.float32) * 0.45
            vt = t[sib_len:]
            sig[sib_len:] = 0.45 * np.sin(2 * np.pi * f0 * vt) + 0.30 * np.sin(2 * np.pi * 2100.0 * vt)
        elif label == "culcat":
            # Two-syllable plosive envelope ('cul-cat')
            env = np.exp(-((t - dur * 0.25) ** 2) / 0.006) + 0.9 * np.exp(-((t - dur * 0.72) ** 2) / 0.007)
            sig = env.astype(np.float32) * (
                0.5 * np.sin(2 * np.pi * f0 * t) + 0.35 * np.sin(2 * np.pi * 820.0 * t)
            )
        elif label == "pas":
            # Short bilabial burst ('p') + open 'a' + trailing 's'
            s_start = int(0.62 * n)
            sig = 0.55 * np.sin(2 * np.pi * f0 * t) + 0.35 * np.sin(2 * np.pi * 1150.0 * t)
            noise = rng.standard_normal(n - s_start).astype(np.float32)
            b, a = scipy.signal.butter(3, 3600.0 / 8000.0, btype="high")
            sig[s_start:] = scipy.signal.lfilter(b, a, noise).astype(np.float32) * 0.4
        elif label == "stop":
            # Initial sibilant-plosive 'st-' + rounded mid-back 'o' + abrupt stop '-p'
            st_len = int(0.14 * SAMPLE_RATE)
            sig = np.zeros(n, dtype=np.float32)
            noise = rng.standard_normal(st_len).astype(np.float32)
            b, a = scipy.signal.butter(3, 3200.0 / 8000.0, btype="high")
            sig[:st_len] = scipy.signal.lfilter(b, a, noise).astype(np.float32) * 0.42
            vt = t[st_len:]
            sig[st_len:] = 0.52 * np.sin(2 * np.pi * f0 * vt) + 0.36 * np.sin(2 * np.pi * 520.0 * vt)
        elif label == "bravo":
            # Rising F0 contour + rich low-mid harmonics ('bra-vo!')
            chirp_phase = 2 * np.pi * (f0 * t + 110.0 * (t**2) / max(dur, 0.1))
            sig = 0.50 * np.sin(chirp_phase) + 0.30 * np.sin(2.0 * chirp_phase) + 0.20 * np.sin(3.0 * chirp_phase)
        elif label == "unknown":
            # Random steady mid-band formants distinct from the 4 command contours
            f_form = float(rng.uniform(450.0, 1650.0))
            sig = 0.45 * np.sin(2 * np.pi * (f0 * 1.15) * t) + 0.35 * np.sin(2 * np.pi * f_form * t)
        else:  # noise
            return _synthesize_ambient_bed(rng, WINDOW_SAMPLES)

        fade = min(160, n // 6)
        win = np.ones(n, dtype=np.float32)
        win[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        win[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        return (sig * win * 0.7).astype(np.float32)

    for label in CLASSES:
        idx = CLASS_TO_IDX[label]
        for i in range(samples_per_class):
            rec = AudioClipRecord(
                label=label,
                class_idx=idx,
                waveform=make_clip(label),
                is_real=True,
                env="indoor" if i % 2 == 0 else "outdoor",
                source_path=f"smoke://{label}/{i:03d}.wav",
            )
            if i < int(samples_per_class * 0.8):
                train_recs.append(rec)
            else:
                val_recs.append(rec)

    return train_recs, val_recs
