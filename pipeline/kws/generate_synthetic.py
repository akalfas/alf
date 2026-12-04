"""Async synthetic Romanian KWS dataset generator powered by Google Gemini TTS (`ro-RO`).

Why generate synthetic clips alongside real microphone recordings?
Recording one person on a phone makes a 148k-parameter keyword spotter overfit to that single
speaker's pitch and vocal-tract length. Synthesizing single-word Romanian cues and close-sounding
phonetic decoys (`călcat`, `șase`, `lasă`, `opt`, `vreau`) across 32 prebuilt Gemini voices
(including native `ro-ro-podcaster-1` and `ro-ro-podcaster-2`) helps the classifier generalize
across male/female speakers while staying within Google Gemini API's Terms of Service (which only
prohibit training models that compete with Gemini API, unlike providers that ban any ML training).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import os
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from scipy.signal import resample_poly

from .config import (
    COMMAND_CLASSES,
    GENERAL_UNKNOWN_WORDS,
    HARD_NEGATIVES_BY_TARGET,
    REPO_ROOT,
    SAMPLE_RATE,
    SYNTHETIC_DATA_DIR,
)
from .dsp import trim_silence

GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
)

# 2 native Romanian voices + 30 multilingual Gemini prebuilt voices (all driven with languageCode="ro-RO")
GEMINI_VOICES: tuple[str, ...] = (
    "ro-ro-podcaster-1",
    "ro-ro-podcaster-2",
    "Achernar",
    "Achird",
    "Algenib",
    "Algieba",
    "Alnilam",
    "Aoede",
    "Autonoe",
    "Callirrhoe",
    "Charon",
    "Despina",
    "Enceladus",
    "Erinome",
    "Fenrir",
    "Gacrux",
    "Iapetus",
    "Kore",
    "Laomedeia",
    "Leda",
    "Orus",
    "Puck",
    "Pulcherrima",
    "Rasalgethi",
    "Sadachbia",
    "Sadaltager",
    "Schedar",
    "Sulafat",
    "Umbriel",
    "Vindemiatrix",
    "Zephyr",
    "Zubenelgenubi",
)

COMMAND_BATCH_STYLES: tuple[tuple[str, ...], ...] = (
    ("Șezi!", "Culcat!", "Pas!", "Stop!", "Bravo!"),
    ("Șezi.", "Culcat.", "Pas.", "Stop.", "Bravo."),
    ("șezi.", "culcat.", "pas.", "stop.", "bravo."),
)

STOP_SOLO_VARIANTS: tuple[str, ...] = (
    "Stop!",
    "Stop.",
    "stop",
)


def _job_digest(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def _decode_and_resample_16k(wav_bytes: bytes) -> np.ndarray:
    """Decode Gemini WAV output (typically 24 kHz mono) and polyphase-resample to 16 kHz float32."""
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1).astype(np.float32)
    if sr == SAMPLE_RATE:
        return audio.astype(np.float32)
    gcd = int(np.gcd(int(sr), int(SAMPLE_RATE)))
    up = SAMPLE_RATE // gcd
    down = int(sr) // gcd
    return resample_poly(audio, up=up, down=down).astype(np.float32)


def _split_speech_islands_16k(
    audio_16k: np.ndarray,
    rms_thresh: float = 0.011,
    bridge_ms: float = 140.0,
    min_dur_ms: float = 90.0,
    max_dur_ms: float = 1050.0,
    collar_ms: float = 55.0,
) -> list[np.ndarray]:
    """Segment isolated words separated by `\n\n` pauses in clean synthetic TTS audio.

    Bridges brief intra-word stop closures (< 140 ms before 't' in 'culcat' or 'p' in 'stop')
    and keeps a 55 ms collar so leading fricatives ('Ș', 'S') and plosive releases stay intact.
    """
    hop = int(0.010 * SAMPLE_RATE)  # 160 samples (10 ms)
    win = int(0.025 * SAMPLE_RATE)  # 400 samples (25 ms)
    if audio_16k.size <= win:
        return []

    n_frames = (audio_16k.size - win) // hop
    rms = np.array(
        [float(np.sqrt(np.mean(audio_16k[i * hop : i * hop + win] ** 2))) for i in range(n_frames)],
        dtype=np.float32,
    )
    active = rms > rms_thresh
    bridge_frames = max(1, int(round(bridge_ms / 10.0)))
    for i in range(1, max(1, n_frames - bridge_frames)):
        if active[i - 1] and not active[i] and bool(np.any(active[i : i + bridge_frames])):
            active[i] = True

    min_frames = max(1, int(round(min_dur_ms / 10.0)))
    max_frames = int(round(max_dur_ms / 10.0))
    collar_samples = int(round((collar_ms / 1000.0) * SAMPLE_RATE))

    islands: list[np.ndarray] = []
    in_seg = False
    start_f = 0
    for idx, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            start_f = idx
        elif not flag and in_seg:
            in_seg = False
            dur_f = idx - start_f
            if min_frames <= dur_f <= max_frames:
                s0 = max(0, start_f * hop - collar_samples)
                s1 = min(audio_16k.size, idx * hop + win + collar_samples)
                islands.append(audio_16k[s0:s1].copy())
    if in_seg:
        dur_f = n_frames - start_f
        if min_frames <= dur_f <= max_frames:
            s0 = max(0, start_f * hop - collar_samples)
            islands.append(audio_16k[s0:].copy())

    return islands


def _normalize_and_save_clip(seg_16k: np.ndarray, out_path: Path, collar_ms: float = 45.0) -> bool:
    trimmed = trim_silence(seg_16k, sample_rate=SAMPLE_RATE, top_db=26.0, collar_ms=collar_ms)
    if trimmed.size < int(0.09 * SAMPLE_RATE):
        return False
    peak = float(np.max(np.abs(trimmed)))
    if peak < 1e-4:
        return False
    normed = (trimmed / peak) * 0.85
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), normed, SAMPLE_RATE, subtype="PCM_16")
    return True


async def _call_gemini_tts(
    client: httpx.AsyncClient,
    api_key: str,
    model_id: str,
    voice_name: str,
    transcript: str,
    sem: asyncio.Semaphore,
) -> bytes | None:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": transcript}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "languageCode": "ro-RO",
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}},
            },
        },
    }
    async with sem:
        for attempt in range(4):
            try:
                resp = await client.post(url, json=payload, timeout=35.0)
                if resp.status_code == 429 or resp.status_code >= 500:
                    await asyncio.sleep(1.5 * (2**attempt))
                    continue
                if resp.status_code != 200:
                    return None
                data = resp.json()
                b64 = data["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
                return base64.b64decode(b64)
            except Exception:
                await asyncio.sleep(1.0 * (attempt + 1))
    return None


async def _run_command_five_pack(
    client: httpx.AsyncClient,
    api_key: str,
    model_id: str,
    voice_name: str,
    style_idx: int,
    words: tuple[str, ...],
    out_dir: Path,
    sem: asyncio.Semaphore,
) -> int:
    tag = _job_digest(f"5pack|{model_id}|{voice_name}|{style_idx}|{'|'.join(words)}")
    v_slug = voice_name.lower().replace("-", "")[:10]
    m_slug = "lite" if "lite" in model_id else "full"
    targets = [out_dir / cmd / f"gemini_{m_slug}_{v_slug}_{tag}.wav" for cmd in COMMAND_CLASSES]
    if all(p.exists() for p in targets):
        return len(targets)

    transcript = "\n\n".join(words)
    wav_bytes = await _call_gemini_tts(client, api_key, model_id, voice_name, transcript, sem)
    if not wav_bytes:
        return 0

    def _process() -> int:
        audio_16k = _decode_and_resample_16k(wav_bytes)
        islands = _split_speech_islands_16k(audio_16k)
        # Strict count check: only accept if the 5 words separated cleanly into 5 islands
        if len(islands) != len(COMMAND_CLASSES):
            return 0
        saved = 0
        for cmd, seg, path in zip(COMMAND_CLASSES, islands, targets):
            collar = 65.0 if cmd == "stop" else 45.0
            if _normalize_and_save_clip(seg, path, collar_ms=collar):
                saved += 1
        return saved

    return await asyncio.to_thread(_process)


async def _run_solo_stop_job(
    client: httpx.AsyncClient,
    api_key: str,
    model_id: str,
    voice_name: str,
    text: str,
    rep_idx: int,
    out_dir: Path,
    sem: asyncio.Semaphore,
) -> int:
    tag = _job_digest(f"stop_solo|{model_id}|{voice_name}|{text}|{rep_idx}")
    v_slug = voice_name.lower().replace("-", "")[:10]
    m_slug = "lite" if "lite" in model_id else "full"
    out_path = out_dir / "stop" / f"gemini_stop_{m_slug}_{v_slug}_{tag}.wav"
    if out_path.exists():
        return 1

    wav_bytes = await _call_gemini_tts(client, api_key, model_id, voice_name, text, sem)
    if not wav_bytes:
        return 0

    def _process() -> int:
        audio_16k = _decode_and_resample_16k(wav_bytes)
        return 1 if _normalize_and_save_clip(audio_16k, out_path, collar_ms=65.0) else 0

    return await asyncio.to_thread(_process)


async def _run_unknown_pack(
    client: httpx.AsyncClient,
    api_key: str,
    model_id: str,
    voice_name: str,
    batch_idx: int,
    words: list[str],
    out_dir: Path,
    sem: asyncio.Semaphore,
) -> int:
    tag = _job_digest(f"unk|{model_id}|{voice_name}|{batch_idx}|{'|'.join(words)}")
    v_slug = voice_name.lower().replace("-", "")[:10]
    m_slug = "lite" if "lite" in model_id else "full"
    existing = list((out_dir / "unknown").glob(f"gemini_unk_{m_slug}_{v_slug}_{tag}_*.wav"))
    if len(existing) >= max(4, len(words) - 2):
        return len(existing)

    transcript = "\n\n".join(words)
    wav_bytes = await _call_gemini_tts(client, api_key, model_id, voice_name, transcript, sem)
    if not wav_bytes:
        return 0

    def _process() -> int:
        audio_16k = _decode_and_resample_16k(wav_bytes)
        islands = _split_speech_islands_16k(audio_16k, max_dur_ms=1200.0)
        saved = 0
        for k, seg in enumerate(islands):
            p = out_dir / "unknown" / f"gemini_unk_{m_slug}_{v_slug}_{tag}_{k:02d}.wav"
            if _normalize_and_save_clip(seg, p, collar_ms=45.0):
                saved += 1
        return saved

    return await asyncio.to_thread(_process)


async def run_generation(concurrency: int, out_dir: Path) -> None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(Path.home() / ".env")
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found in .env or ~/.env. "
            "Add GEMINI_API_KEY before running synthetic Romanian KWS generation."
        )

    sem = asyncio.Semaphore(concurrency)
    tasks: list[asyncio.Task[int]] = []

    async with httpx.AsyncClient() as client:
        # 1. 5-command packs across all 32 voices x 2 models x 3 prosody/punctuation variants (192 packs -> ~192/cmd)
        for model_id in GEMINI_MODELS:
            for voice_name in GEMINI_VOICES:
                for style_idx, words in enumerate(COMMAND_BATCH_STYLES):
                    tasks.append(
                        asyncio.create_task(
                            _run_command_five_pack(
                                client, gemini_key, model_id, voice_name, style_idx, words, out_dir, sem
                            )
                        )
                    )

        # 2. Extra dedicated single-word Romanian "Stop" takes (since `stop` has no real recordings yet)
        for model_id in GEMINI_MODELS:
            for i, voice_name in enumerate(GEMINI_VOICES):
                text = STOP_SOLO_VARIANTS[i % len(STOP_SOLO_VARIANTS)]
                tasks.append(
                    asyncio.create_task(
                        _run_solo_stop_job(client, gemini_key, model_id, voice_name, text, 0, out_dir, sem)
                    )
                )
            # Extra native Romanian speaker takes on "Stop"
            for ro_voice in ("ro-ro-podcaster-1", "ro-ro-podcaster-2"):
                for r_i, text in enumerate(STOP_SOLO_VARIANTS):
                    tasks.append(
                        asyncio.create_task(
                            _run_solo_stop_job(
                                client, gemini_key, model_id, ro_voice, text, r_i + 1, out_dir, sem
                            )
                        )
                    )

        # 3. Phonetic hard-negative + conversational Romanian unknown packs (96 packs x 8 words -> ~740 clips)
        single_word_negatives = [
            w
            for group in HARD_NEGATIVES_BY_TARGET.values()
            for w in group
            if " " not in w
        ] + [w for w in GENERAL_UNKNOWN_WORDS if " " not in w]

        rng = np.random.default_rng(2026)
        for b_idx in range(96):
            model_id = GEMINI_MODELS[b_idx % len(GEMINI_MODELS)]
            voice_name = GEMINI_VOICES[b_idx % len(GEMINI_VOICES)]
            chosen = list(rng.choice(single_word_negatives, size=8, replace=False))
            punct = ("!", ".", "")[b_idx % 3]
            words = [f"{w}{punct}" for w in chosen]
            tasks.append(
                asyncio.create_task(
                    _run_unknown_pack(client, gemini_key, model_id, voice_name, b_idx, words, out_dir, sem)
                )
            )

        print(f"[Gemini TTS] Dispatched {len(tasks)} synthesis batches across {len(GEMINI_VOICES)} voices...")
        done_clips = 0
        completed = 0
        for coro in asyncio.as_completed(tasks):
            n_saved = await coro
            done_clips += n_saved
            completed += 1
            if completed % 40 == 0 or completed == len(tasks):
                print(f"  Progress: {completed}/{len(tasks)} batches -> {done_clips} WAV clips saved")

    for sub in (*COMMAND_CLASSES, "unknown"):
        cnt = len(list((out_dir / sub).glob("*.wav"))) if (out_dir / sub).exists() else 0
        print(f"  Class {sub:8s}: {cnt} synthetic Gemini WAVs")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Romanian KWS dataset via Google Gemini TTS.")
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrent HTTP requests")
    parser.add_argument("--out-dir", type=Path, default=SYNTHETIC_DATA_DIR, help="Output directory")
    args = parser.parse_args()
    asyncio.run(run_generation(args.concurrency, args.out_dir))


if __name__ == "__main__":
    main()
