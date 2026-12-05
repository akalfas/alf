#!/usr/bin/env python3
"""
infer_pose.py — Offline 17-keypoint dog pose extractor (Faster R-CNN + ViTPose-B AP-10K).

Operating assumptions & limits:
- Expects a side-view clip of a single primary dog walking across a visible ground plane.
  When multiple dogs appear in frame, it picks the largest high-confidence `dog` box; heavy
  occlusions or steep front/top camera angles will degrade 2D limb projections.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

# Avoid intermittent CAS/Xet errors when downloading weights from Hugging Face Hub
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
import torch
import torchvision
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import (
    AutoProcessor,
    VitPoseBackboneConfig,
    VitPoseConfig,
    VitPoseForPoseEstimation,
)

from camera_motion import compute_ground_camera_shifts

# Official names of the 17 anatomical keypoints in the AP-10K dataset
AP10K_KEYPOINT_NAMES: list[str] = [
    "L_Eye",
    "R_Eye",
    "Nose",
    "Neck",
    "Root of tail",
    "L_Shoulder",
    "L_Elbow",
    "L_F_Paw",
    "R_Shoulder",
    "R_Elbow",
    "R_F_Paw",
    "L_Hip",
    "L_Knee",
    "L_B_Paw",
    "R_Hip",
    "R_Knee",
    "R_B_Paw",
]

AP10K_SKELETON_EDGES: list[tuple[str, str]] = [
    ("Nose", "L_Eye"),
    ("Nose", "R_Eye"),
    ("L_Eye", "Neck"),
    ("R_Eye", "Neck"),
    ("Neck", "Root of tail"),
    ("Neck", "L_Shoulder"),
    ("L_Shoulder", "L_Elbow"),
    ("L_Elbow", "L_F_Paw"),
    ("Neck", "R_Shoulder"),
    ("R_Shoulder", "R_Elbow"),
    ("R_Elbow", "R_F_Paw"),
    ("Root of tail", "L_Hip"),
    ("L_Hip", "L_Knee"),
    ("L_Knee", "L_B_Paw"),
    ("Root of tail", "R_Hip"),
    ("R_Hip", "R_Knee"),
    ("R_Knee", "R_B_Paw"),
]

COCO_DOG_CLASS_ID = 18


def select_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_ap10k_vitpose(device: str) -> tuple[AutoProcessor, VitPoseForPoseEstimation]:
    """Loads the ViTPose-Base architecture with native weights pretrained on AP-10K."""
    ckpt_path = hf_hub_download(
        repo_id="JunkyByte/easy_ViTPose",
        filename="torch/ap10k/vitpose-b-ap10k.pth",
    )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw

    mapped_sd: dict[str, torch.Tensor] = {
        "backbone.embeddings.position_embeddings": sd["backbone.pos_embed"],
        "backbone.embeddings.patch_embeddings.projection.weight": sd[
            "backbone.patch_embed.proj.weight"
        ],
        "backbone.embeddings.patch_embeddings.projection.bias": sd[
            "backbone.patch_embed.proj.bias"
        ],
        "backbone.layernorm.weight": sd["backbone.last_norm.weight"],
        "backbone.layernorm.bias": sd["backbone.last_norm.bias"],
        "head.deconv1.weight": sd["keypoint_head.deconv_layers.0.weight"],
        "head.batchnorm1.weight": sd["keypoint_head.deconv_layers.1.weight"],
        "head.batchnorm1.bias": sd["keypoint_head.deconv_layers.1.bias"],
        "head.batchnorm1.running_mean": sd["keypoint_head.deconv_layers.1.running_mean"],
        "head.batchnorm1.running_var": sd["keypoint_head.deconv_layers.1.running_var"],
        "head.batchnorm1.num_batches_tracked": sd[
            "keypoint_head.deconv_layers.1.num_batches_tracked"
        ],
        "head.deconv2.weight": sd["keypoint_head.deconv_layers.3.weight"],
        "head.batchnorm2.weight": sd["keypoint_head.deconv_layers.4.weight"],
        "head.batchnorm2.bias": sd["keypoint_head.deconv_layers.4.bias"],
        "head.batchnorm2.running_mean": sd["keypoint_head.deconv_layers.4.running_mean"],
        "head.batchnorm2.running_var": sd["keypoint_head.deconv_layers.4.running_var"],
        "head.batchnorm2.num_batches_tracked": sd[
            "keypoint_head.deconv_layers.4.num_batches_tracked"
        ],
        "head.conv.weight": sd["keypoint_head.final_layer.weight"],
        "head.conv.bias": sd["keypoint_head.final_layer.bias"],
    }

    for i in range(12):
        src = f"backbone.blocks.{i}"
        dst = f"backbone.encoder.layer.{i}"
        qw, kw, vw = sd[f"{src}.attn.qkv.weight"].chunk(3, dim=0)
        qb, kb, vb = sd[f"{src}.attn.qkv.bias"].chunk(3, dim=0)
        mapped_sd[f"{dst}.attention.attention.query.weight"] = qw
        mapped_sd[f"{dst}.attention.attention.query.bias"] = qb
        mapped_sd[f"{dst}.attention.attention.key.weight"] = kw
        mapped_sd[f"{dst}.attention.attention.key.bias"] = kb
        mapped_sd[f"{dst}.attention.attention.value.weight"] = vw
        mapped_sd[f"{dst}.attention.attention.value.bias"] = vb
        mapped_sd[f"{dst}.attention.output.dense.weight"] = sd[f"{src}.attn.proj.weight"]
        mapped_sd[f"{dst}.attention.output.dense.bias"] = sd[f"{src}.attn.proj.bias"]
        mapped_sd[f"{dst}.mlp.fc1.weight"] = sd[f"{src}.mlp.fc1.weight"]
        mapped_sd[f"{dst}.mlp.fc1.bias"] = sd[f"{src}.mlp.fc1.bias"]
        mapped_sd[f"{dst}.mlp.fc2.weight"] = sd[f"{src}.mlp.fc2.weight"]
        mapped_sd[f"{dst}.mlp.fc2.bias"] = sd[f"{src}.mlp.fc2.bias"]
        mapped_sd[f"{dst}.layernorm_before.weight"] = sd[f"{src}.norm1.weight"]
        mapped_sd[f"{dst}.layernorm_before.bias"] = sd[f"{src}.norm1.bias"]
        mapped_sd[f"{dst}.layernorm_after.weight"] = sd[f"{src}.norm2.weight"]
        mapped_sd[f"{dst}.layernorm_after.bias"] = sd[f"{src}.norm2.bias"]

    backbone_cfg = VitPoseBackboneConfig(
        image_size=[256, 192],
        patch_size=[16, 16],
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        qkv_bias=True,
        use_mask_token=False,
    )
    id2label = {i: name for i, name in enumerate(AP10K_KEYPOINT_NAMES)}
    label2id = {name: i for i, name in enumerate(AP10K_KEYPOINT_NAMES)}
    pose_cfg = VitPoseConfig(
        backbone_config=backbone_cfg,
        use_simple_decoder=False,
        id2label=id2label,
        label2id=label2id,
    )
    pose_model = VitPoseForPoseEstimation(pose_cfg)
    pose_model.load_state_dict(mapped_sd, strict=True)
    pose_model = pose_model.to(device).eval()

    processor = AutoProcessor.from_pretrained("usyd-community/vitpose-plus-base")
    return processor, pose_model


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def pick_primary_dog_box(
    boxes: np.ndarray,
    scores: np.ndarray,
    prev_box: np.ndarray | None,
) -> tuple[np.ndarray, float] | None:
    if len(boxes) == 0:
        return None
    if prev_box is None or len(boxes) == 1:
        idx = int(np.argmax(scores))
        return boxes[idx], float(scores[idx])
    # Maintain continuity on the same dog when multiple detections appear
    combined = np.array(
        [
            float(scores[i]) * (0.55 + 0.45 * box_iou(boxes[i], prev_box))
            for i in range(len(boxes))
        ]
    )
    idx = int(np.argmax(combined))
    return boxes[idx], float(scores[idx])


def run_inference(
    video_path: Path,
    output_json: Path,
    device_name: str | None = None,
    det_threshold: float = 0.35,
) -> dict[str, Any]:
    device = select_device(device_name)
    print(f"[infer_pose] Selected device: {device}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(
        f"[infer_pose] Video: {video_path.name} ({width}x{height} @ {fps:.2f} fps, ~{total_frames} frames)"
    )

    detector = (
        torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
        .to(device)
        .eval()
    )
    processor, pose_model = load_ap10k_vitpose(device)

    frames_out: list[dict[str, Any]] = []
    prev_box: np.ndarray | None = None
    missed_streak = 0
    t0 = time.time()

    frame_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        img_tensor = torchvision.transforms.functional.to_tensor(pil_img).to(device)

        with torch.no_grad():
            det_out = detector([img_tensor])[0]

        dog_mask = (det_out["labels"] == COCO_DOG_CLASS_ID) & (
            det_out["scores"] >= det_threshold
        )
        dog_boxes = det_out["boxes"][dog_mask].detach().cpu().numpy()
        dog_scores = det_out["scores"][dog_mask].detach().cpu().numpy()

        chosen = pick_primary_dog_box(dog_boxes, dog_scores, prev_box)
        used_fallback_box = False
        if chosen is not None:
            box_xyxy, det_score = chosen
            prev_box = box_xyxy.copy()
            missed_streak = 0
        elif prev_box is not None and missed_streak < 5:
            # If the detector misses the dog for 1-4 frames, reuse the last valid bounding box
            box_xyxy = prev_box.copy()
            det_score = 0.0
            missed_streak += 1
            used_fallback_box = True
        else:
            box_xyxy = None
            det_score = 0.0

        time_sec = round(frame_idx / fps, 6)
        frame_record: dict[str, Any] = {
            "frame_index": frame_idx,
            "time_sec": time_sec,
            "image_size": {"width": width, "height": height},
            "dog_bbox": None,
            "keypoints": {},
        }

        if box_xyxy is not None:
            x1, y1, x2, y2 = [float(v) for v in box_xyxy]
            # Add slight padding so paw extremities fit completely inside the top-down crop
            pad_x = 0.06 * (x2 - x1)
            pad_y = 0.06 * (y2 - y1)
            cx1 = max(0.0, x1 - pad_x)
            cy1 = max(0.0, y1 - pad_y)
            cx2 = min(float(width), x2 + pad_x)
            cy2 = min(float(height), y2 + pad_y)
            box_xywh = [[cx1, cy1, cx2 - cx1, cy2 - cy1]]

            inputs = processor(pil_img, boxes=[box_xywh], return_tensors="pt").to(device)
            with torch.no_grad():
                pose_outputs = pose_model(**inputs)

            pose_res = processor.post_process_pose_estimation(
                pose_outputs, boxes=[box_xywh], threshold=0.0
            )[0][0]
            kpts = pose_res["keypoints"].detach().cpu().numpy()
            kscores = pose_res["scores"].detach().cpu().numpy()

            frame_record["dog_bbox"] = {
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "score": round(det_score, 4),
                "fallback_from_prev": used_fallback_box,
            }
            frame_record["keypoints"] = {
                AP10K_KEYPOINT_NAMES[k]: {
                    "x": round(float(kpts[k, 0]), 2),
                    "y": round(float(kpts[k, 1]), 2),
                    "score": round(float(kscores[k]), 4),
                }
                for k in range(len(AP10K_KEYPOINT_NAMES))
            }

        frames_out.append(frame_record)
        frame_idx += 1
        if frame_idx % 25 == 0:
            elapsed = time.time() - t0
            print(
                f"[infer_pose] Processed {frame_idx}/{total_frames} frames ({frame_idx / max(elapsed, 1e-3):.1f} fps)"
            )

    cap.release()

    print("[infer_pose] Estimating ground-level camera motion (optical flow)...")
    cam_shifts = compute_ground_camera_shifts(video_path, frames_out)
    for fr, sh in zip(frames_out, cam_shifts):
        fr["camera_shift"] = sh

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "source_video": str(video_path),
        "image_size": {"width": width, "height": height},
        "fps": fps,
        "frame_count": len(frames_out),
        "duration_sec": round(len(frames_out) / fps, 4),
        "detector_model": "torchvision/fasterrcnn_resnet50_fpn_v2 (COCO class=18 dog)",
        "pose_model": "ViTPose-Base AP-10K (JunkyByte/easy_ViTPose torch/ap10k/vitpose-b-ap10k.pth)",
        "keypoint_names": AP10K_KEYPOINT_NAMES,
        "skeleton_edges": [list(edge) for edge in AP10K_SKELETON_EDGES],
        "frames": frames_out,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    total_dt = time.time() - t0
    print(
        f"[infer_pose] Done in {total_dt:.1f}s -> saved {len(frames_out)} frames to {output_json}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract AP-10K anatomical keypoints from a dog video and save them to JSON."
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to the input video (.mp4, .mov, .webm, etc.)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to the output JSON file for saving detections",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional PyTorch device (mps, cuda, cpu)",
    )
    parser.add_argument(
        "--det-threshold",
        type=float,
        default=0.35,
        help="Minimum confidence threshold for the dog bounding box (default: 0.35)",
    )
    args = parser.parse_args()
    run_inference(
        video_path=args.video,
        output_json=args.output,
        device_name=args.device,
        det_threshold=args.det_threshold,
    )


if __name__ == "__main__":
    main()
