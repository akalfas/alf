"""Causal Log-Mel extractor shared with TypeScript (`web/src/voice/dsp/logMel.ts`).

Why write our own NumPy/PyTorch STFT + Mel projection instead of `torchaudio`?
`torchaudio.transforms.MelSpectrogram` defaults to centered `reflect` padding and subtle
normalization choices that are awkward to replicate identically in browser JavaScript.
Using explicit unpadded causal frames here lets `logMel.ts` match `[40, 98]` float32
tensors within `< 1e-5` without shipping a DSP library to the browser.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .config import (
    F_MAX,
    F_MIN,
    HOP_LENGTH,
    MEL_EPS,
    N_FFT,
    N_FREQ_BINS,
    N_MELS,
    NORM_STD_FLOOR,
    NUM_FRAMES,
    SAMPLE_RATE,
    WIN_LENGTH,
    WINDOW_SAMPLES,
)


def _hz_to_mel_slaney(freq_hz: np.ndarray | float) -> np.ndarray | float:
    """Convert frequency in Hz to Slaney Mel scale (linear below 1 kHz, log above)."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    arr = np.asarray(freq_hz, dtype=np.float64)
    mels = arr / f_sp
    log_mask = arr >= min_log_hz
    if np.any(log_mask):
        mels = np.where(log_mask, min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep, mels)
    return float(mels) if np.isscalar(freq_hz) else mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    """Convert Slaney Mel values back to Hz."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    arr = np.asarray(mels, dtype=np.float64)
    freqs = f_sp * arr
    log_mask = arr >= min_log_mel
    if np.any(log_mask):
        freqs = np.where(log_mask, min_log_hz * np.exp(logstep * (arr - min_log_mel)), freqs)
    return freqs


def create_periodic_hann_window(win_length: int = WIN_LENGTH) -> np.ndarray:
    """Create periodic Hann window of length `win_length` quantized to float32."""
    n = np.arange(win_length, dtype=np.float64)
    window = 0.5 - 0.5 * np.cos((2.0 * math.pi * n) / float(win_length))
    return window.astype(np.float32)


def create_slaney_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> np.ndarray:
    """Create Slaney-normalized Mel filterbank of shape `[n_mels, n_fft // 2 + 1]` in float32."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)

    mel_min = _hz_to_mel_slaney(f_min)
    mel_max = _hz_to_mel_slaney(f_max)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz_slaney(mel_points)

    fdiff = np.diff(hz_points)
    ramps = np.subtract.outer(hz_points, fft_freqs)  # [n_mels + 2, n_freqs]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization: 2 / (hz_upper - hz_lower)
    enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


HANN_WINDOW_NP: np.ndarray = create_periodic_hann_window()
MEL_BASIS_NP: np.ndarray = create_slaney_mel_filterbank()


def export_filterbank_json(output_path: Path) -> dict:
    """Export float32-exact `hann_window` and `mel_basis` so TypeScript uses identical weights."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "n_fft": N_FFT,
        "n_freq_bins": N_FREQ_BINS,
        "win_length": WIN_LENGTH,
        "hop_length": HOP_LENGTH,
        "num_frames": NUM_FRAMES,
        "n_mels": N_MELS,
        "f_min": F_MIN,
        "f_max": F_MAX,
        "mel_eps": MEL_EPS,
        "norm_std_floor": NORM_STD_FLOOR,
        "hann_window": [float(x) for x in HANN_WINDOW_NP.tolist()],
        "mel_basis": [[float(x) for x in row] for row in MEL_BASIS_NP.tolist()],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def extract_log_mel_np(waveform: np.ndarray) -> np.ndarray:
    """Compute normalized `[40, 98]` Log-Mel spectrogram from a `16,000`-sample (1,000 ms) float32 array."""
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim != 1 or x.shape[0] != WINDOW_SAMPLES:
        raise ValueError(f"Expected 1D waveform of length {WINDOW_SAMPLES}, got shape {x.shape}")

    # Causal unpadded framing: frame `t` reads `x[t * 160 : t * 160 + 400]`
    strides = (x.strides[0] * HOP_LENGTH, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        x,
        shape=(NUM_FRAMES, WIN_LENGTH),
        strides=strides,
        writeable=False,
    )
    windowed = frames * HANN_WINDOW_NP[np.newaxis, :]  # [98, 400] float32

    # Right-pad each 400-sample windowed frame with zeros to N_FFT = 512
    padded = np.zeros((NUM_FRAMES, N_FFT), dtype=np.float32)
    padded[:, :WIN_LENGTH] = windowed

    spectrum = np.fft.rfft(padded, n=N_FFT, axis=-1)  # [98, 257] complex
    power = (spectrum.real.astype(np.float32) ** 2) + (spectrum.imag.astype(np.float32) ** 2)

    # Project onto 40 Mel bands -> [40, 98]
    mel_energy = np.matmul(MEL_BASIS_NP, power.T, dtype=np.float32)
    log_mel = np.log(np.maximum(mel_energy, np.float32(MEL_EPS))).astype(np.float32)

    # Per-window instance normalization with floored std so silence stays flat
    mean = np.mean(log_mel, dtype=np.float64)
    var = np.mean((log_mel.astype(np.float64) - mean) ** 2)
    std = max(math.sqrt(float(var)), NORM_STD_FLOOR)
    norm_log_mel = ((log_mel - np.float32(mean)) / np.float32(std)).astype(np.float32)
    return norm_log_mel


class LogMelExtractorTorch(torch.nn.Module):
    """Batched PyTorch Log-Mel extractor matching `extract_log_mel_np` & `logMel.ts`."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("hann_window", torch.from_numpy(HANN_WINDOW_NP.copy()), persistent=False)
        self.register_buffer("mel_basis", torch.from_numpy(MEL_BASIS_NP.copy()), persistent=False)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Convert `[B, 16000]` float32 waveforms into `[B, 40, 98]` normalized Log-Mel tensors."""
        if waveforms.ndim == 1:
            waveforms = waveforms.unsqueeze(0)
        if waveforms.shape[-1] != WINDOW_SAMPLES:
            raise ValueError(f"Expected last dim {WINDOW_SAMPLES}, got {waveforms.shape}")

        # Unfold causal frames: [B, 98, 400]
        frames = waveforms.unfold(dimension=-1, size=WIN_LENGTH, step=HOP_LENGTH)
        windowed = frames * self.hann_window.unsqueeze(0).unsqueeze(0)

        # Right-pad from 400 -> 512 samples and run FFT + stats in float64 to match `np.fft.rfft` & `logMel.ts`
        padded = torch.nn.functional.pad(windowed, (0, N_FFT - WIN_LENGTH), mode="constant", value=0.0)
        spectrum = torch.fft.rfft(padded.to(torch.float64), n=N_FFT, dim=-1)
        power = spectrum.real.to(torch.float32).square() + spectrum.imag.to(torch.float32).square()  # [B, 98, 257]

        # [40, 257] @ [B, 257, 98] -> [B, 40, 98]
        mel_energy = torch.matmul(self.mel_basis, power.transpose(-1, -2))
        log_mel = torch.log(torch.clamp(mel_energy, min=MEL_EPS))

        log_mel_f64 = log_mel.to(torch.float64)
        mean = log_mel_f64.mean(dim=(-2, -1), keepdim=True)
        std = torch.sqrt(torch.mean((log_mel_f64 - mean).square(), dim=(-2, -1), keepdim=True))
        std = torch.clamp(std, min=NORM_STD_FLOOR)
        return (log_mel - mean.to(torch.float32)) / std.to(torch.float32)


def trim_silence(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    top_db: float = 20.0,
    collar_ms: float = 30.0,
) -> np.ndarray:
    """Trim leading and trailing silence using an adaptive noise-floor + RMS envelope.

    Uses `max(peak * 10^(-top_db/20), p15_noise_floor * 2.8)` so 350 ms VAD pre/post-rolls
    on indoor/outdoor mobile mics are cleanly stripped while `collar_ms` protects `Ș`, `P`, `C`.
    """
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x

    frame_len = int(0.015 * sample_rate)  # 15 ms
    hop = int(0.005 * sample_rate)  # 5 ms
    if x.size <= frame_len:
        return x

    n_frames = 1 + (x.size - frame_len) // hop
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, frame_len), strides=strides, writeable=False)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=-1) + 1e-12)
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-5:
        return x

    noise_floor = float(np.percentile(rms, 15))
    threshold = max(peak_rms * (10.0 ** (-top_db / 20.0)), noise_floor * 2.8)
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return x

    collar_samples = int((collar_ms / 1000.0) * sample_rate)
    start_sample = max(0, int(active[0]) * hop - collar_samples)
    end_sample = min(x.size, int(active[-1]) * hop + frame_len + collar_samples)
    return x[start_sample:end_sample].copy()
