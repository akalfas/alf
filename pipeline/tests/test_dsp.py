"""Independent unit tests for `pipeline.kws.dsp` and `pipeline.kws.dataset` helpers."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pipeline.kws.config import N_FREQ_BINS, N_MELS, SAMPLE_RATE, WINDOW_SAMPLES
from pipeline.kws.dsp import (
    LogMelExtractorTorch,
    _hz_to_mel_slaney,
    _mel_to_hz_slaney,
    create_periodic_hann_window,
    create_slaney_mel_filterbank,
    extract_log_mel_np,
    trim_silence,
)


class DspUnitTests(unittest.TestCase):
    def test_slaney_mel_hz_roundtrip_across_linear_and_log_regions(self) -> None:
        freqs = np.array([0.0, 80.0, 440.0, 999.9, 1000.0, 2450.0, 7600.0], dtype=np.float64)
        mels = _hz_to_mel_slaney(freqs)
        recovered = _mel_to_hz_slaney(np.asarray(mels))
        np.testing.assert_allclose(recovered, freqs, rtol=1e-10, atol=1e-10)

    def test_filterbank_and_hann_shapes_and_dtypes(self) -> None:
        hann = create_periodic_hann_window()
        self.assertEqual(hann.dtype, np.float32)
        self.assertEqual(hann.shape, (400,))
        self.assertAlmostEqual(float(hann[0]), 0.0, places=6)
        self.assertAlmostEqual(float(hann[200]), 1.0, places=6)

        fb = create_slaney_mel_filterbank()
        self.assertEqual(fb.dtype, np.float32)
        self.assertEqual(fb.shape, (N_MELS, N_FREQ_BINS))
        self.assertTrue(np.all(fb >= 0.0))
        # Every Mel band must have positive total support over [80 Hz, 7600 Hz]
        self.assertTrue(np.all(fb.sum(axis=1) > 0.0))

    def test_numpy_and_pytorch_log_mel_extractors_match_within_1e5(self) -> None:
        t = np.arange(WINDOW_SAMPLES, dtype=np.float32)
        batch = np.stack(
            [
                np.zeros(WINDOW_SAMPLES, dtype=np.float32),
                np.full(WINDOW_SAMPLES, 0.35, dtype=np.float32),
                (0.6 * np.sin(2.0 * np.pi * 420.0 * t / SAMPLE_RATE)).astype(np.float32),
                np.where((t.astype(np.int32) % 64) < 32, 1.0, -1.0).astype(np.float32),
                np.eye(1, WINDOW_SAMPLES, k=8000, dtype=np.float32)[0],
            ],
            axis=0,
        )

        torch_extractor = LogMelExtractorTorch().eval()
        with torch.no_grad():
            torch_out = torch_extractor(torch.from_numpy(batch)).numpy()

        for idx in range(batch.shape[0]):
            np_out = extract_log_mel_np(batch[idx])
            self.assertEqual(np_out.shape, (N_MELS, 98))
            self.assertTrue(np.all(np.isfinite(np_out)))
            max_diff = float(np.max(np.abs(np_out - torch_out[idx])))
            self.assertLess(max_diff, 1e-5, f"NumPy vs Torch Log-Mel diff={max_diff} on signal {idx}")

    def test_extract_log_mel_rejects_wrong_window_length(self) -> None:
        with self.assertRaises(ValueError):
            extract_log_mel_np(np.zeros(8000, dtype=np.float32))

    def test_trim_silence_strips_padding_and_preserves_speech_burst(self) -> None:
        # 400 ms quiet room floor + 300 ms speech burst + 400 ms quiet room floor (1,100 ms = 17,600 samples)
        rng = np.random.default_rng(42)
        clip = rng.normal(0.0, 0.001, size=int(1.1 * SAMPLE_RATE)).astype(np.float32)
        speech_start = int(0.40 * SAMPLE_RATE)
        speech_end = int(0.70 * SAMPLE_RATE)
        t = np.arange(speech_end - speech_start, dtype=np.float32)
        clip[speech_start:speech_end] += 0.35 * np.sin(2.0 * np.pi * 320.0 * t / SAMPLE_RATE)

        trimmed = trim_silence(clip, sample_rate=SAMPLE_RATE, top_db=20.0, collar_ms=30.0)
        # Trimmed length should be ~300 ms + 2*30 ms collar (~360 ms = ~5,760 samples), well below 17,600
        self.assertGreater(trimmed.size, int(0.28 * SAMPLE_RATE))
        self.assertLess(trimmed.size, int(0.45 * SAMPLE_RATE))

        # Degenerate inputs (empty and silent) return safely without crashing
        self.assertEqual(trim_silence(np.array([], dtype=np.float32)).size, 0)
        silent = np.zeros(4000, dtype=np.float32)
        self.assertEqual(trim_silence(silent).size, 4000)


if __name__ == "__main__":
    unittest.main()
