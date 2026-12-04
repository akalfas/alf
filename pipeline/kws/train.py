"""Train `RomanianKWSNet` on Apple Silicon (`mps` / `cuda` / `cpu`) and export ONNX.

Usage:
  # Phase 1 smoke test (no real recordings needed yet):
  .venv/bin/python -m pipeline.kws.train --smoke-test

  # Phase 3 full training (real iPhone ZIP + synthetic TTS):
  .venv/bin/python -m pipeline.kws.train --epochs 45 --width 96
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import (
    CHECKPOINTS_DIR,
    CLASS_TO_IDX,
    CLASSES,
    COMMAND_CLASSES,
    COMMAND_PROB_THRESHOLD,
    INFERENCE_STRIDE_SAMPLES,
    REAL_DATA_DIR,
    SYNTHETIC_DATA_DIR,
    UNKNOWN_MAX_PROB,
    WINDOW_SAMPLES,
)
from .dataset import (
    AudioClipRecord,
    RightAlignedKWSDataset,
    build_weighted_sampler,
    discover_audio_records,
    expand_long_noise_records,
    generate_smoke_test_samples,
    load_wav_16k,
    split_real_train_val,
    unpack_collector_zips,
)
from .dsp import extract_log_mel_np
from .export_and_verify import export_onnx_and_fixtures
from .model import RomanianKWSNet, count_parameters


def select_device(requested: str = "auto") -> torch.device:
    """Prefer Apple Silicon `mps`, then `cuda`, falling back to `cpu`."""
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> dict:
    """Compute loss, macro-F1, confusion matrix, and false-alarm rate on the real validation split."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    num_classes = len(CLASSES)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss = 0.0
    total_samples = 0
    false_command_triggers = 0
    non_command_samples = 0

    for x, y in val_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=-1)
        y_np = y.cpu().numpy()

        total_loss += float(loss.item()) * len(y_np)
        total_samples += len(y_np)

        for yt, yp, pr in zip(y_np, preds, probs):
            confusion[int(yt), int(yp)] += 1
            if int(yt) >= len(COMMAND_CLASSES):  # `unknown` or `noise`
                non_command_samples += 1
                best_cmd_prob = float(np.max(pr[: len(COMMAND_CLASSES)]))
                unk_prob = float(pr[CLASS_TO_IDX["unknown"]])
                if best_cmd_prob >= COMMAND_PROB_THRESHOLD and unk_prob < UNKNOWN_MAX_PROB:
                    false_command_triggers += 1

    acc = float(np.trace(confusion)) / max(1, total_samples)
    f1_per_class = []
    for c in range(num_classes):
        tp = float(confusion[c, c])
        fp = float(np.sum(confusion[:, c]) - tp)
        fn = float(np.sum(confusion[c, :]) - tp)
        denom = 2.0 * tp + fp + fn
        f1_per_class.append((2.0 * tp / denom) if denom > 0 else 0.0)

    far_rate = false_command_triggers / max(1, non_command_samples)
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": acc,
        "macro_f1": float(np.mean(f1_per_class)),
        "f1_per_class": dict(zip(CLASSES, [round(v, 4) for v in f1_per_class])),
        "confusion": confusion,
        "false_trigger_rate_on_negatives": far_rate,
        "non_command_samples": non_command_samples,
        "false_command_triggers": false_command_triggers,
    }


def format_confusion_matrix(confusion: np.ndarray) -> str:
    header = "true \\ pred | " + " ".join(f"{c:>8s}" for c in CLASSES)
    sep = "-" * len(header)
    rows = [header, sep]
    for idx, name in enumerate(CLASSES):
        counts = " ".join(f"{int(confusion[idx, j]):8d}" for j in range(len(CLASSES)))
        rows.append(f"{name:>11s} | {counts}")
    return "\n".join(rows)


@torch.no_grad()
def evaluate_streaming_utterances(
    model: nn.Module,
    val_raw_records: list[AudioClipRecord],
    device: torch.device,
) -> dict:
    """Simulate browser `kwsWorker.ts` (35 ms stride, 2-frame smoothing, p>=0.85) on raw iPhone WAVs."""
    model.eval()
    cmd_total = 0
    cmd_exact_hits = 0
    neg_total = 0
    neg_false_alarms = 0
    total_stream_seconds = 0.0

    for rec in val_raw_records:
        if not rec.source_path or rec.source_path.startswith("smoke://"):
            continue
        raw = load_wav_16k(Path(rec.source_path))
        if raw is None:
            continue

        total_stream_seconds += raw.size / 16000.0
        # Prepend 750 ms of low-level room floor so causal ring buffer starts warm like live mic
        padded = np.concatenate([np.zeros(WINDOW_SAMPLES, dtype=np.float32), raw, np.zeros(3200, dtype=np.float32)])
        prev_probs: np.ndarray | None = None
        detected_cmds: list[str] = []

        windows = []
        for end in range(WINDOW_SAMPLES, padded.size + 1, INFERENCE_STRIDE_SAMPLES):
            win = padded[end - WINDOW_SAMPLES : end]
            windows.append(extract_log_mel_np(win))

        if not windows:
            continue

        batch = torch.from_numpy(np.stack(windows, axis=0)).to(device)
        probs_seq = torch.softmax(model(batch), dim=-1).cpu().numpy()

        cooldown_frames = int(round(0.65 / 0.035))
        last_fire_step = -999

        unk_idx = CLASS_TO_IDX["unknown"]
        num_cmds = len(COMMAND_CLASSES)
        for step_idx, curr in enumerate(probs_seq):
            smoothed = curr if prev_probs is None else 0.5 * (prev_probs + curr)
            prev_probs = curr
            best_c = int(np.argmax(smoothed[:num_cmds]))
            if (
                smoothed[best_c] >= COMMAND_PROB_THRESHOLD
                and smoothed[unk_idx] < UNKNOWN_MAX_PROB
                and (step_idx - last_fire_step) >= cooldown_frames
            ):
                last_fire_step = step_idx
                detected_cmds.append(CLASSES[best_c])

        if rec.label in COMMAND_CLASSES:
            cmd_total += 1
            if detected_cmds and detected_cmds[0] == rec.label:
                cmd_exact_hits += 1
        else:
            neg_total += 1
            neg_false_alarms += len(detected_cmds)

    hours = max(total_stream_seconds / 3600.0, 1e-6)
    return {
        "cmd_utterances": cmd_total,
        "cmd_exact_streaming_hits": cmd_exact_hits,
        "cmd_streaming_recall": cmd_exact_hits / max(1, cmd_total),
        "neg_clips": neg_total,
        "neg_false_alarms": neg_false_alarms,
        "false_alarms_per_hour_est": round(neg_false_alarms / hours, 2),
        "stream_seconds_tested": round(total_stream_seconds, 1),
    }


def run_training(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = select_device(args.device)
    print(f"[Alf KWS] Device: {device} | Model width: {args.width}")

    if args.smoke_test:
        print("[Alf KWS] Running Phase 1 synthetic smoke test (archetype waveforms)...")
        train_records, val_records = generate_smoke_test_samples(samples_per_class=72, seed=args.seed)
        epochs = args.epochs or 6
    else:
        unpacked_dir = unpack_collector_zips(REAL_DATA_DIR)
        real_records, real_stats = discover_audio_records(unpacked_dir, is_real=True)
        extra_real, extra_stats = discover_audio_records(REAL_DATA_DIR, is_real=True)
        # Deduplicate in case loose wavs sit next to unpacked/
        seen_paths = {r.source_path for r in real_records}
        for r in extra_real:
            if r.source_path not in seen_paths:
                real_records.append(r)

        synth_records, synth_stats = discover_audio_records(SYNTHETIC_DATA_DIR, is_real=False)
        print(f"[Alf KWS] Real recordings loaded: {len(real_records)} (stats: {real_stats}, extra: {extra_stats})")
        print(f"[Alf KWS] Synthetic TTS clips loaded: {len(synth_records)} (stats: {synth_stats})")

        if not real_records:
            raise RuntimeError(
                f"No real human WAV recordings found in {REAL_DATA_DIR}. "
                "Drop `alf_kws_raw_*.zip` from collector.html before running Phase 3, "
                "or pass `--smoke-test` for Phase 1."
            )

        if args.full_real_fit:
            # Final production fit: include 100% of real recordings in training while still
            # tracking metrics on the canonical validation subset
            _, val_records_raw = split_real_train_val(real_records, val_fraction=0.22, seed=args.seed)
            real_train = expand_long_noise_records(real_records)
            val_records = expand_long_noise_records(val_records_raw)
        else:
            # Strict featurization ordering: split real data into train/val BEFORE expanding chunks or augmenting
            real_train_raw, val_records_raw = split_real_train_val(real_records, val_fraction=0.22, seed=args.seed)
            real_train = expand_long_noise_records(real_train_raw)
            val_records = expand_long_noise_records(val_records_raw)
        # Reserve 12 held-out synthetic clips for any command class missing real recordings (e.g. `stop`)
        real_labels_present = {r.label for r in val_records}
        synth_train: list[AudioClipRecord] = []
        heldout_counts: dict[str, int] = {}
        for srec in synth_records:
            if srec.label in COMMAND_CLASSES and srec.label not in real_labels_present and heldout_counts.get(srec.label, 0) < 12:
                val_records.append(srec)
                heldout_counts[srec.label] = heldout_counts.get(srec.label, 0) + 1
            else:
                synth_train.append(srec)

        train_records: list[AudioClipRecord] = real_train + synth_train
        epochs = args.epochs or 40
        print(f"[Alf KWS] Split -> Train: {len(train_records)} ({len(real_train)} real + {len(synth_train)} synth) | Val: {len(val_records)}")

    noise_pool_train = [r.waveform for r in train_records if r.label == "noise"]
    noise_pool_val = [r.waveform for r in val_records if r.label == "noise"]

    train_ds = RightAlignedKWSDataset(train_records, noise_pool=noise_pool_train, is_train=True, seed=args.seed)
    val_ds = RightAlignedKWSDataset(val_records, noise_pool=noise_pool_val, is_train=False, seed=args.seed + 99)

    sampler = build_weighted_sampler(train_records)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=len(train_ds) > args.batch_size
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = RomanianKWSNet(width=args.width, dropout=0.15).to(device)
    n_params = count_parameters(model)
    print(f"[Alf KWS] RomanianKWSNet initialized: {n_params:,} parameters (~{n_params * 4 / 1024:.0f} KB FP32)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=args.lr * 0.05)
    cw = [1.0] * len(CLASSES)
    cw[CLASS_TO_IDX["culcat"]] = 1.05
    cw[CLASS_TO_IDX["unknown"]] = 1.12
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CHECKPOINTS_DIR / ("smoke_best.pt" if args.smoke_test else "alf_kws_best.pt")
    best_score = -1.0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            seen += len(y)

        scheduler.step()
        val_metrics = evaluate_validation(model, val_loader, device)
        score = val_metrics["macro_f1"] - 0.35 * val_metrics["false_trigger_rate_on_negatives"]

        if score >= best_score:
            best_score = score
            torch.save({"model_state": model.state_dict(), "width": args.width, "val_metrics": val_metrics}, best_ckpt)

        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={running_loss / max(1, seen):.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"val_acc={val_metrics['accuracy'] * 100:.1f}% | "
                f"macro_f1={val_metrics['macro_f1']:.4f} | "
                f"neg_FAR={val_metrics['false_trigger_rate_on_negatives'] * 100:.2f}%"
            )

    elapsed = time.perf_counter() - t0
    saved = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state"])
    final_metrics = evaluate_validation(model, val_loader, device)

    print(f"\n[Alf KWS] Finished in {elapsed:.1f}s. Best real-val macro-F1: {final_metrics['macro_f1']:.4f}")
    print(f"[Alf KWS] Per-class F1: {final_metrics['f1_per_class']}")
    print(
        f"[Alf KWS] False command triggers on non-command clips (p>={COMMAND_PROB_THRESHOLD}): "
        f"{final_metrics['false_command_triggers']}/{final_metrics['non_command_samples']} "
        f"({final_metrics['false_trigger_rate_on_negatives'] * 100:.2f}%)"
    )
    print("\n" + format_confusion_matrix(final_metrics["confusion"]) + "\n")

    if not args.smoke_test:
        stream_eval = evaluate_streaming_utterances(model, val_records_raw, device)
        print(f"[Alf KWS] Streaming 35ms simulation on raw iPhone val WAVs: {stream_eval}")

    export_info = export_onnx_and_fixtures(model)
    print(
        f"[Alf KWS] Exported ONNX -> {export_info['onnx_path']} ({export_info['onnx_size_kb']} KB)\n"
        f"[Alf KWS] Filterbank JSON -> {export_info['filterbank_path']}\n"
        f"[Alf KWS] Parity fixture -> {export_info['parity_fixture_path']}\n"
        f"[Alf KWS] Max PyTorch <-> ONNX Runtime logit diff: {export_info['max_pytorch_onnx_logit_diff']:.3e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RomanianKWSNet and export ONNX + browser parity fixtures.")
    parser.add_argument("--smoke-test", action="store_true", help="Run Phase 1 synthetic smoke test & parity export")
    parser.add_argument("--epochs", type=int, default=0, help="Number of epochs (default: 6 smoke, 40 full)")
    parser.add_argument("--batch-size", type=int, default=48, help="Mini-batch size")
    parser.add_argument("--width", type=int, default=96, choices=[64, 96, 128], help="Channel width")
    parser.add_argument("--lr", type=float, default=2.5e-3, help="Peak AdamW learning rate")
    parser.add_argument("--device", type=str, default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--full-real-fit", action="store_true", help="Include 100% of real clips in final deployment fit")
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
