"""Export `RomanianKWSNet` to single-file FP32 ONNX + generate TypeScript parity fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .config import (
    CLASSES,
    FILTERBANK_FILENAME,
    N_MELS,
    NUM_FRAMES,
    ONNX_FILENAME,
    PARITY_FIXTURE_FILENAME,
    SAMPLE_RATE,
    WEB_FIXTURES_DIR,
    WEB_MODELS_DIR,
    WINDOW_SAMPLES,
)
from .dsp import LogMelExtractorTorch, export_filterbank_json, extract_log_mel_np
from .model import RomanianKWSNet


def export_onnx_and_fixtures(
    model: RomanianKWSNet,
    models_dir: Path = WEB_MODELS_DIR,
    fixtures_dir: Path = WEB_FIXTURES_DIR,
) -> dict:
    """Export folded single-file ONNX model, `mel_filterbank.json`, and `parity_fixture.json`."""
    models_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    cpu_model = RomanianKWSNet(
        n_mels=model.n_mels,
        width=model.width,
        num_classes=model.num_classes,
        dropout=0.0,
    )
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.eval()

    onnx_path = models_dir / ONNX_FILENAME
    dummy_input = torch.zeros(1, N_MELS, NUM_FRAMES, dtype=torch.float32)

    # Use legacy TorchScript-based ONNX exporter (`dynamo=False`) so Conv+BatchNorm
    # constant-folds cleanly into a single self-contained ~380 KB `.onnx` file without `.onnx.data`.
    torch.onnx.export(
        cpu_model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["log_mel"],
        output_names=["logits"],
        dynamic_axes={"log_mel": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    # Remove any external data sidecar if produced and inline all weights
    onnx_proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.checker.check_model(onnx_proto)
    onnx.save_model(onnx_proto, str(onnx_path), save_as_external_data=False)
    sidecar = Path(f"{onnx_path}.data")
    if sidecar.exists():
        sidecar.unlink()

    # Export float32-exact Hann window & Slaney Mel filterbank
    filterbank_path = models_dir / FILTERBANK_FILENAME
    export_filterbank_json(filterbank_path)

    # Verify Python NumPy <-> PyTorch <-> ONNX Runtime CPU parity across 4 diverse test signals
    rng = np.random.default_rng(20261204)
    t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / float(SAMPLE_RATE)
    test_cases = [
        (
            "chirp_sibilant_command",
            (
                0.45 * np.sin(2.0 * np.pi * (160.0 * t + 180.0 * t * t))
                + 0.20 * np.sin(2.0 * np.pi * 3400.0 * t)
                + 0.03 * rng.standard_normal(WINDOW_SAMPLES)
            ).astype(np.float32),
        ),
        (
            "near_silence_floor",
            (1e-4 * rng.standard_normal(WINDOW_SAMPLES)).astype(np.float32),
        ),
        (
            "outdoor_wind_and_voice",
            (
                0.18 * np.sin(2.0 * np.pi * 85.0 * t)
                + 0.35 * np.sin(2.0 * np.pi * 520.0 * t) * (t > 0.32).astype(np.float32)
                + 0.08 * rng.standard_normal(WINDOW_SAMPLES)
            ).astype(np.float32),
        ),
        (
            "pure_digital_zeros",
            np.zeros(WINDOW_SAMPLES, dtype=np.float32),
        ),
    ]

    torch_dsp = LogMelExtractorTorch().eval()
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    fixture_cases = []
    max_dsp_diff = 0.0
    max_logit_diff = 0.0

    with torch.no_grad():
        for name, wav in test_cases:
            # Quantize input waveform to float32 explicitly so JSON round-trip is exact
            wav_f32 = wav.astype(np.float32)
            mel_np = extract_log_mel_np(wav_f32)
            mel_torch = torch_dsp(torch.from_numpy(wav_f32)).squeeze(0).numpy()
            dsp_diff = float(np.max(np.abs(mel_np - mel_torch)))
            max_dsp_diff = max(max_dsp_diff, dsp_diff)

            pt_logits = cpu_model(torch.from_numpy(mel_np).unsqueeze(0)).squeeze(0).numpy()
            ort_logits = ort_sess.run(["logits"], {"log_mel": mel_np[np.newaxis, :, :]})[0][0]
            logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
            max_logit_diff = max(max_logit_diff, logit_diff)

            probs = np.exp(ort_logits - np.max(ort_logits))
            probs = probs / np.sum(probs)

            fixture_cases.append(
                {
                    "name": name,
                    "waveform": [float(x) for x in wav_f32.tolist()],
                    "expected_log_mel": [[float(v) for v in row] for row in mel_np.tolist()],
                    "expected_pytorch_logits": [float(v) for v in pt_logits.tolist()],
                    "expected_onnx_logits": [float(v) for v in ort_logits.tolist()],
                    "expected_probs": [float(v) for v in probs.tolist()],
                }
            )

    if max_logit_diff >= 1e-4:
        raise AssertionError(f"PyTorch vs ONNX Runtime logit parity failed: {max_logit_diff:.3e} >= 1e-4")

    parity_path = fixtures_dir / PARITY_FIXTURE_FILENAME
    parity_payload = {
        "classes": list(CLASSES),
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "n_mels": N_MELS,
        "num_frames": NUM_FRAMES,
        "max_python_dsp_diff": max_dsp_diff,
        "max_pytorch_onnx_logit_diff": max_logit_diff,
        "cases": fixture_cases,
    }
    parity_path.write_text(json.dumps(parity_payload, indent=2), encoding="utf-8")

    size_kb = onnx_path.stat().st_size / 1024.0
    return {
        "onnx_path": str(onnx_path),
        "onnx_size_kb": round(size_kb, 1),
        "filterbank_path": str(filterbank_path),
        "parity_fixture_path": str(parity_path),
        "max_python_dsp_diff": max_dsp_diff,
        "max_pytorch_onnx_logit_diff": max_logit_diff,
    }
