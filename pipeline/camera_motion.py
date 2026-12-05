#!/usr/bin/env python3
"""
camera_motion.py — Estimates handheld camera panning from ground texture (Lucas-Kanade optical flow).

Why track only the ground band near paw level?
In a street walk video, the camera follows the dog: in raw pixel coordinates the dog stays near
the center of the frame as if walking on a treadmill. Tracking background trees or buildings
introduces depth parallax errors, whereas tracking asphalt texture at the vertical level of the
paws recovers the true ground-plane translation so planted paws do not slide.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def compute_ground_camera_shifts(
    video_path: Path,
    frames_meta: list[dict[str, Any]],
) -> list[dict[str, float]]:
    """
    Computes horizontal and vertical ground-texture displacement (dx, dy) between consecutive
    frames while excluding the dog region. Prioritizes the horizontal band around paw level
    to avoid parallax error from the distant background.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [
            {"dx": 0.0, "dy": 0.0, "cum_x": 0.0, "cum_y": 0.0}
            for _ in range(len(frames_meta))
        ]

    ok, prev_bgr = cap.read()
    if not ok:
        cap.release()
        return [
            {"dx": 0.0, "dy": 0.0, "cum_x": 0.0, "cum_y": 0.0}
            for _ in range(len(frames_meta))
        ]

    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    h, w = prev_gray.shape

    # Estimate the vertical ground band from the dog bounding boxes across the clip
    y2_vals = [
        float(fr["dog_bbox"]["y2"])
        for fr in frames_meta
        if fr.get("dog_bbox") is not None
    ]
    bh_vals = [
        float(fr["dog_bbox"]["y2"] - fr["dog_bbox"]["y1"])
        for fr in frames_meta
        if fr.get("dog_bbox") is not None
    ]
    med_y2 = float(np.median(y2_vals)) if y2_vals else 0.85 * h
    med_bh = float(np.median(bh_vals)) if bh_vals else 0.35 * h
    band_top = max(0, int(round(med_y2 - 0.35 * med_bh)))
    band_bot = min(h, int(round(med_y2 + 0.45 * med_bh)))

    shifts: list[dict[str, float]] = [
        {"dx": 0.0, "dy": 0.0, "cum_x": 0.0, "cum_y": 0.0}
    ]
    cum_x = 0.0
    cum_y = 0.0

    for i in range(1, len(frames_meta)):
        ok, bgr = cap.read()
        if not ok:
            shifts.append(
                {
                    "dx": 0.0,
                    "dy": 0.0,
                    "cum_x": round(cum_x, 2),
                    "cum_y": round(cum_y, 2),
                }
            )
            continue

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Global mask outside the dog (across both previous and current frames)
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        for idx_c in (i - 1, i):
            b = frames_meta[idx_c].get("dog_bbox")
            if b:
                pad = 40
                x1 = max(0, int(b["x1"] - pad))
                y1 = max(0, int(b["y1"] - pad))
                x2 = min(w, int(b["x2"] + pad))
                y2 = min(h, int(b["y2"] + pad))
                full_mask[y1:y2, x1:x2] = 0

        # Priority mask along the ground band (paw level)
        ground_mask = np.zeros((h, w), dtype=np.uint8)
        ground_mask[band_top:band_bot, :] = full_mask[band_top:band_bot, :]

        pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=260,
            qualityLevel=0.008,
            minDistance=10,
            mask=ground_mask,
        )
        if pts is None or len(pts) < 10:
            pts = cv2.goodFeaturesToTrack(
                prev_gray,
                maxCorners=320,
                qualityLevel=0.01,
                minDistance=12,
                mask=full_mask,
            )

        dx, dy = 0.0, 0.0
        if pts is not None and len(pts) >= 6:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                gray,
                pts,
                None,
                winSize=(21, 21),
                maxLevel=3,
            )
            if nxt is not None and st is not None:
                valid = st.ravel() == 1
                if int(np.sum(valid)) >= 5:
                    flow = (nxt[valid] - pts[valid]).reshape(-1, 2)
                    dx = float(np.median(flow[:, 0]))
                    dy = float(np.median(flow[:, 1]))
                    # Suppress sub-pixel compression noise on static-camera frames
                    if abs(dx) < 0.35:
                        dx = 0.0
                    if abs(dy) < 0.35:
                        dy = 0.0

        cum_x += dx
        cum_y += dy
        shifts.append(
            {
                "dx": round(dx, 3),
                "dy": round(dy, 3),
                "cum_x": round(cum_x, 2),
                "cum_y": round(cum_y, 2),
            }
        )
        prev_gray = gray

    cap.release()
    return shifts


def ensure_camera_motion_in_json(
    pose_data: dict[str, Any],
    video_path: Path | None = None,
    poses_json_path: Path | None = None,
) -> dict[str, Any]:
    """
    Checks whether the JSON already contains `camera_shift` on every frame; if not and the video
    is available, computes optical flow (~1s) and updates the JSON file on disk.
    """
    frames = pose_data.get("frames", [])
    if not frames:
        return pose_data
    if "camera_shift" in frames[0]:
        return pose_data
    if video_path is None or not video_path.exists():
        for fr in frames:
            fr["camera_shift"] = {"dx": 0.0, "dy": 0.0, "cum_x": 0.0, "cum_y": 0.0}
        return pose_data

    shifts = compute_ground_camera_shifts(video_path, frames)
    for fr, sh in zip(frames, shifts):
        fr["camera_shift"] = sh

    if poses_json_path is not None:
        with open(poses_json_path, "w", encoding="utf-8") as f:
            json.dump(pose_data, f, indent=2, ensure_ascii=False)

    return pose_data
