#!/usr/bin/env python3
"""
kinematics.py — Cleans raw per-frame 2D dog keypoints into an anatomically consistent walk cycle.

Why raw ViTPose keypoints cannot drive a 2D rig directly:
- In a side-view walk, left and right legs cross twice per stride, causing frame-by-frame
  detector models to randomly swap `L_*` and `R_*` labels; `_unswap_limb_pair_viterbi` enforces
  smooth trajectories across crossings.
- Perspective foreshortening makes limb lengths fluctuate across frames; 2D inverse kinematics
  locks bone ratios to Alf's Norwegian Elkhound proportions and clamps planted stance paws to
  the ground line.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass
class CharacterProportions:
    """Fixed anatomical ratios (relative to L_trunk) calibrated directly on footage of Alf."""

    trunk: float = 1.00
    # Compact Nordic spitz forelimbs (calibrated on IMG_3333.mov):
    # Neck -> Shoulder (anatomical elbow) -> Elbow (carpus) -> F_Paw (front paw)
    front_upper: float = 0.445
    front_mid: float = 0.240
    front_paw: float = 0.178
    # Hindlimbs: Root of tail -> Hip (stifle) -> Knee (hock) -> B_Paw
    hind_thigh: float = 0.415
    hind_crus: float = 0.272
    hind_paw: float = 0.222
    # Head and neck: Neck -> Cranium/Eye -> Nose
    neck_to_eye: float = 0.305
    eye_to_nose: float = 0.188


@dataclass
class SolvedFramePose:
    frame_index: int
    time_sec: float
    valid: bool
    facing: float  # +1.0 facing right, -1.0 facing left
    scale_trunk: float
    ground_y: float
    cam_cum_x: float
    cam_dx: float
    neck: np.ndarray
    spine_mid: np.ndarray  # Bezier control point for lumbar arch when sitting
    pelvis: np.ndarray
    sit_flexion: float  # 0.0 walking/standing -> 1.0 full sit
    eye_anchor: np.ndarray
    nose_tip: np.ndarray
    head_angle: float
    front_near: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    front_far: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    hind_near: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    hind_far: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    gated_keypoints: list[str]
    swapped_limbs: list[str]
    stance_paws: list[str]


PAW_KEYS = {"L_F_Paw", "R_F_Paw", "L_B_Paw", "R_B_Paw"}
DISTAL_KEYS = PAW_KEYS | {"L_Elbow", "R_Elbow", "L_Knee", "R_Knee"}
HEAD_KEYS = {"Nose", "L_Eye", "R_Eye"}


def _unswap_limb_pair_viterbi(
    raw_xy: np.ndarray,
    raw_sc: np.ndarray,
    anchor_xy: np.ndarray,
    valid_frame: np.ndarray,
    left_indices: tuple[int, int, int],
    right_indices: tuple[int, int, int],
    l_trunk: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    2-state Viterbi dynamic programming (0=keep L/R, 1=swap L/R) in body-anchor-relative
    coordinates. Eliminates 1-4 frame L/R flips when limbs cross in side view without
    getting stuck in the swapped state.
    """
    n_frames = len(raw_xy)
    xy_out = raw_xy.copy()
    sc_out = raw_sc.copy()
    swapped_mask = np.zeros(n_frames, dtype=bool)

    weights = np.array([0.25, 0.55, 1.00], dtype=np.float64)  # upper, mid, paw
    swap_prior_penalty = 0.16 * l_trunk

    dp = np.zeros((n_frames, 2), dtype=np.float64)
    backptr = np.zeros((n_frames, 2), dtype=np.int32)
    dp[0, 1] = swap_prior_penalty

    def _get_pair(t: int, state: int) -> tuple[np.ndarray, np.ndarray]:
        l_rel = raw_xy[t, list(left_indices), :] - anchor_xy[t]
        r_rel = raw_xy[t, list(right_indices), :] - anchor_xy[t]
        return (l_rel, r_rel) if state == 0 else (r_rel, l_rel)

    for t in range(1, n_frames):
        if not valid_frame[t] or not valid_frame[t - 1]:
            dp[t, 0] = dp[t - 1, 0]
            dp[t, 1] = dp[t - 1, 0] + swap_prior_penalty
            backptr[t, :] = 0
            continue

        # If both paws are already close together (< 8% of trunk), swapping makes no sense
        paw_sep = float(
            np.linalg.norm(raw_xy[t, left_indices[2]] - raw_xy[t, right_indices[2]])
        )
        effective_penalty = (
            swap_prior_penalty if paw_sep > 0.08 * l_trunk else 2.0 * l_trunk
        )

        for s_curr in (0, 1):
            cur_a, cur_b = _get_pair(t, s_curr)
            emit = effective_penalty if s_curr == 1 else 0.0
            best_cost = float("inf")
            best_prev = 0
            for s_prev in (0, 1):
                prv_a, prv_b = _get_pair(t - 1, s_prev)
                da = np.linalg.norm(cur_a - prv_a, axis=1)
                db = np.linalg.norm(cur_b - prv_b, axis=1)
                step_cost = float(np.sum(weights * (da + db)))
                cand = dp[t - 1, s_prev] + step_cost + emit
                if cand < best_cost:
                    best_cost = cand
                    best_prev = s_prev
            dp[t, s_curr] = best_cost
            backptr[t, s_curr] = best_prev

    # Backtracking
    state = int(np.argmin(dp[n_frames - 1]))
    for t in range(n_frames - 1, -1, -1):
        if state == 1 and valid_frame[t]:
            swapped_mask[t] = True
            for il, ir in zip(left_indices, right_indices):
                xy_out[t, il], xy_out[t, ir] = (
                    raw_xy[t, ir].copy(),
                    raw_xy[t, il].copy(),
                )
                sc_out[t, il], sc_out[t, ir] = raw_sc[t, ir], raw_sc[t, il]
        state = int(backptr[t, state])

    return xy_out, sc_out, swapped_mask


def _apply_stance_foot_lock(
    paw_xy: np.ndarray,
    cum_bg_x: np.ndarray,
    ground_y: float,
    l_trunk: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detects ground stance phases in camera-motion-compensated coordinates
    (`x_world = x_img - cum_bg_x`) and stabilizes the ground contact point to eliminate
    foot sliding on both tripod and tracking shots.
    """
    n = len(paw_xy)
    out = paw_xy.copy()
    in_stance = np.zeros(n, dtype=bool)

    world_x = paw_xy[:, 0] - cum_bg_x
    y_vals = paw_xy[:, 1]

    # Physical thresholds relative to trunk length
    ground_band = 0.072 * l_trunk
    vel_enter = 0.036 * l_trunk
    max_drift = 0.070 * l_trunk

    locked = False
    anchor_wx = 0.0
    anchor_y = ground_y

    for i in range(n):
        near_ground = y_vals[i] >= (ground_y - ground_band)
        vx = abs(world_x[i] - world_x[i - 1]) if i > 0 else 0.0

        if not locked:
            if near_ground and vx <= vel_enter:
                locked = True
                anchor_wx = float(world_x[i])
                anchor_y = float(y_vals[i])
                in_stance[i] = True
        else:
            drift = abs(float(world_x[i]) - anchor_wx)
            lifted = y_vals[i] < (ground_y - 1.15 * ground_band)
            fast_break = vx > 1.75 * vel_enter
            if lifted or drift > max_drift or fast_break:
                locked = False
            else:
                in_stance[i] = True
                # Slow adaptation (removes 2-5px jitter while allowing genuine slow pivots)
                anchor_wx = 0.90 * anchor_wx + 0.10 * float(world_x[i])
                anchor_y = 0.85 * anchor_y + 0.15 * float(y_vals[i])

        if in_stance[i]:
            out[i, 0] = anchor_wx + cum_bg_x[i]
            out[i, 1] = anchor_y

    # Gentle smoothing at stance entry/exit for smooth paw lift-off
    out[:, 0] = gaussian_filter1d(out[:, 0], sigma=0.75, mode="nearest")
    out[:, 1] = gaussian_filter1d(out[:, 1], sigma=0.75, mode="nearest")
    return out, in_stance


def _solve_two_bone_ik(
    root: np.ndarray,
    target: np.ndarray,
    l1: float,
    l2: float,
    hint_joint: np.ndarray,
    preferred_cross_sign: float,
    anatomical_bias_weight: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    vec = target - root
    dist = float(np.linalg.norm(vec))
    max_reach = 0.992 * (l1 + l2)
    min_reach = abs(l1 - l2) + 1e-3

    if dist < 1e-5:
        direction = np.array([0.0, 1.0], dtype=np.float64)
        dist = min_reach
    else:
        direction = vec / dist

    clamped_dist = float(np.clip(dist, min_reach, max_reach))
    eff_target = root + direction * clamped_dist

    cos_a = (l1 * l1 + clamped_dist * clamped_dist - l2 * l2) / (
        2.0 * l1 * clamped_dist
    )
    cos_a = float(np.clip(cos_a, -1.0, 1.0))
    sin_a = float(math.sqrt(max(0.0, 1.0 - cos_a * cos_a)))

    perp = np.array([-direction[1], direction[0]], dtype=np.float64)
    cand_pos = root + direction * (l1 * cos_a) + perp * (l1 * sin_a)
    cand_neg = root + direction * (l1 * cos_a) - perp * (l1 * sin_a)

    d_pos = float(np.linalg.norm(cand_pos - hint_joint))
    d_neg = float(np.linalg.norm(cand_neg - hint_joint))

    scale = l1 + l2
    if preferred_cross_sign > 0:
        d_neg += anatomical_bias_weight * scale
    elif preferred_cross_sign < 0:
        d_pos += anatomical_bias_weight * scale

    joint = cand_pos if d_pos <= d_neg else cand_neg
    return joint, eff_target


def _solve_three_segment_limb(
    root: np.ndarray,
    obs_j1: np.ndarray,
    obs_j2: np.ndarray,
    obs_paw: np.ndarray,
    l1: float,
    l2: float,
    l3: float,
    preferred_cross_sign: float,
    ground_y: float,
    facing: float,
    is_hind: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paw = obs_paw.copy()
    paw[1] = min(float(paw[1]), ground_y + 3.0)

    distal_vec = obs_j2 - paw
    distal_norm = float(np.linalg.norm(distal_vec))
    if distal_norm < 1e-4:
        distal_dir = np.array([-0.25 * facing if is_hind else -0.1 * facing, -1.0])
        distal_dir /= np.linalg.norm(distal_dir)
    else:
        distal_dir = distal_vec / distal_norm

    max_dy = 0.03 if is_hind else -0.25
    if distal_dir[1] > max_dy:
        distal_dir[1] = max_dy
        distal_dir[0] = -facing * max(abs(distal_dir[0]), 0.35)
        distal_dir /= np.linalg.norm(distal_dir)

    j2_target = paw + distal_dir * l3
    j2_target[1] = min(float(j2_target[1]), ground_y + 2.0)

    reach_j2 = float(np.linalg.norm(j2_target - root))
    max_j12 = 0.99 * (l1 + l2)
    if reach_j2 > max_j12:
        dir_root_j2 = (j2_target - root) / max(reach_j2, 1e-5)
        j2_target = root + dir_root_j2 * max_j12
        paw = j2_target - distal_dir * l3
        paw[1] = min(float(paw[1]), ground_y + 3.0)

    j1_solved, j2_solved = _solve_two_bone_ik(
        root=root,
        target=j2_target,
        l1=l1,
        l2=l2,
        hint_joint=obs_j1,
        preferred_cross_sign=preferred_cross_sign,
        anatomical_bias_weight=0.45 if is_hind else 0.25,
    )

    paw_vec = paw - j2_solved
    paw_dist = float(np.linalg.norm(paw_vec))
    if paw_dist < 1e-4:
        paw_solved = j2_solved - distal_dir * l3
    else:
        paw_solved = j2_solved + (paw_vec / paw_dist) * l3

    return root.copy(), j1_solved, j2_solved, paw_solved


def filter_and_solve_sequence(
    pose_data: dict[str, Any],
    proportions: CharacterProportions | None = None,
    smooth_sigma: float = 1.0,
) -> list[SolvedFramePose]:
    props = proportions or CharacterProportions()
    names: list[str] = pose_data["keypoint_names"]
    k_idx = {name: i for i, name in enumerate(names)}
    frames = pose_data["frames"]
    n_frames = len(frames)
    n_kpts = len(names)
    img_w = float(pose_data["image_size"]["width"])
    img_h = float(pose_data["image_size"]["height"])

    raw_xy = np.full((n_frames, n_kpts, 2), np.nan, dtype=np.float64)
    raw_sc = np.zeros((n_frames, n_kpts), dtype=np.float64)
    bbox_arr = np.full((n_frames, 4), np.nan, dtype=np.float64)
    valid_frame = np.zeros(n_frames, dtype=bool)
    cam_cum_x = np.zeros(n_frames, dtype=np.float64)
    cam_dx = np.zeros(n_frames, dtype=np.float64)

    for i, fr in enumerate(frames):
        cs = fr.get("camera_shift") or {}
        cam_cum_x[i] = float(cs.get("cum_x", 0.0))
        cam_dx[i] = float(cs.get("dx", 0.0))
        if fr.get("dog_bbox") and fr.get("keypoints"):
            valid_frame[i] = True
            b = fr["dog_bbox"]
            bbox_arr[i] = [b["x1"], b["y1"], b["x2"], b["y2"]]
            for nm, k in k_idx.items():
                kp = fr["keypoints"][nm]
                raw_xy[i, k, 0] = kp["x"]
                raw_xy[i, k, 1] = kp["y"]
                raw_sc[i, k] = kp["score"]

    if not np.any(valid_frame):
        raise ValueError("No frame in JSON contains valid dog detections.")

    # Step 1: Central landmarks (Neck and Root of tail) + global scale L_trunk
    idx_neck = k_idx["Neck"]
    idx_tail = k_idx["Root of tail"]

    anchor_xy = raw_xy[:, [idx_neck, idx_tail], :].copy()
    for c in range(2):
        for dim in range(2):
            series = anchor_xy[:, c, dim]
            good = np.isfinite(series)
            if not np.all(good):
                series = np.interp(np.arange(n_frames), np.flatnonzero(good), series[good])
            anchor_xy[:, c, dim] = gaussian_filter1d(series, sigma=smooth_sigma, mode="nearest")

    neck_ref = anchor_xy[:, 0, :]
    tail_ref = anchor_xy[:, 1, :]

    margin = 14.0
    inside_mask = (
        valid_frame
        & (bbox_arr[:, 0] > margin)
        & (bbox_arr[:, 2] < img_w - margin)
        & (raw_sc[:, idx_neck] > 0.65)
        & (raw_sc[:, idx_tail] > 0.65)
    )
    if np.sum(inside_mask) < 5:
        inside_mask = valid_frame

    trunk_dists = np.linalg.norm(
        raw_xy[inside_mask, idx_neck] - raw_xy[inside_mask, idx_tail], axis=1
    )
    L_trunk = float(np.median(trunk_dists))

    # Step 2: Viterbi left/right unswapping on forelimbs and hindlimbs
    raw_xy, raw_sc, front_swapped = _unswap_limb_pair_viterbi(
        raw_xy=raw_xy,
        raw_sc=raw_sc,
        anchor_xy=neck_ref,
        valid_frame=valid_frame,
        left_indices=(k_idx["L_Shoulder"], k_idx["L_Elbow"], k_idx["L_F_Paw"]),
        right_indices=(k_idx["R_Shoulder"], k_idx["R_Elbow"], k_idx["R_F_Paw"]),
        l_trunk=L_trunk,
    )
    raw_xy, raw_sc, hind_swapped = _unswap_limb_pair_viterbi(
        raw_xy=raw_xy,
        raw_sc=raw_sc,
        anchor_xy=tail_ref,
        valid_frame=valid_frame,
        left_indices=(k_idx["L_Hip"], k_idx["L_Knee"], k_idx["L_B_Paw"]),
        right_indices=(k_idx["R_Hip"], k_idx["R_Knee"], k_idx["R_B_Paw"]),
        l_trunk=L_trunk,
    )

    # Step 3: Anti-jump filtering (camera-motion-compensated in ground coordinates)
    idx_nose = k_idx["Nose"]
    nose_good = inside_mask & (raw_sc[:, idx_nose] > 0.72)
    med_head_reach = (
        float(
            np.median(
                np.linalg.norm(raw_xy[nose_good, idx_nose] - neck_ref[nose_good], axis=1)
            )
        )
        if np.sum(nose_good) >= 5
        else 0.45 * L_trunk
    )

    gated_flags: list[list[str]] = [[] for _ in range(n_frames)]
    clean_xy = raw_xy.copy()

    for nm, k in k_idx.items():
        if nm in ("Neck", "Root of tail"):
            clean_xy[:, k, :] = neck_ref if nm == "Neck" else tail_ref
            continue

        is_hind_kpt = nm in {"L_Hip", "L_Knee", "L_B_Paw", "R_Hip", "R_Knee", "R_B_Paw"}
        body_anchor = tail_ref if is_hind_kpt else neck_ref
        rel = raw_xy[:, k, :] - body_anchor

        # Ground-space coordinates (subtracting camera translation)
        ground_space_xy = raw_xy[:, k, :].copy()
        ground_space_xy[:, 0] -= cam_cum_x

        conf_floor = 0.42 if nm in PAW_KEYS else (0.45 if nm in HEAD_KEYS else 0.38)
        soft_conf = 0.72 if nm in PAW_KEYS else (0.70 if nm in DISTAL_KEYS else 0.66)
        base_ground_step = 0.115 * L_trunk

        trusted = np.zeros(n_frames, dtype=bool)
        last_good_ground: np.ndarray | None = None
        last_good_idx: int = 0

        for i in range(n_frames):
            if not valid_frame[i] or not np.all(np.isfinite(rel[i])):
                continue
            sc_val = float(raw_sc[i, k])
            is_bad = sc_val < conf_floor

            if nm in HEAD_KEYS:
                dist_neck = float(np.linalg.norm(raw_xy[i, k] - neck_ref[i]))
                if dist_neck > 1.32 * med_head_reach:
                    is_bad = True

            if not is_bad and last_good_ground is not None and sc_val < soft_conf:
                dt_frames = max(1, i - last_good_idx)
                allowed_step = base_ground_step + 0.025 * L_trunk * min(dt_frames - 1, 8)
                step_g = float(np.linalg.norm(ground_space_xy[i] - last_good_ground))
                if step_g > allowed_step:
                    is_bad = True

            if is_bad:
                gated_flags[i].append(nm)
            else:
                trusted[i] = True
                last_good_ground = ground_space_xy[i].copy()
                last_good_idx = i

        if np.sum(trusted) < 3:
            trusted = valid_frame & (raw_sc[:, k] >= np.nanpercentile(raw_sc[:, k], 35))

        good_idx = np.flatnonzero(trusted)
        rel_interp = np.zeros_like(rel)
        for dim in range(2):
            rel_interp[:, dim] = np.interp(np.arange(n_frames), good_idx, rel[good_idx, dim])

        world_track = body_anchor + rel_interp
        for dim in range(2):
            clean_xy[:, k, dim] = gaussian_filter1d(
                world_track[:, dim], sigma=smooth_sigma, mode="nearest"
            )

    # Step 4: Ground-line calibration and stance foot-lock
    paw_ys: list[float] = []
    for paw_nm in ("L_F_Paw", "R_F_Paw", "L_B_Paw", "R_B_Paw"):
        pk = k_idx[paw_nm]
        mask_p = inside_mask & (raw_sc[:, pk] > 0.72)
        if np.any(mask_p):
            paw_ys.extend(clean_xy[mask_p, pk, 1].tolist())
    ground_y = float(np.percentile(paw_ys, 78)) if paw_ys else float(0.88 * img_h)

    stance_map: dict[str, np.ndarray] = {}
    for paw_nm in ("L_F_Paw", "R_F_Paw", "L_B_Paw", "R_B_Paw"):
        pk = k_idx[paw_nm]
        locked_track, st_mask = _apply_stance_foot_lock(
            paw_xy=clean_xy[:, pk, :],
            cum_bg_x=cam_cum_x,
            ground_y=ground_y,
            l_trunk=L_trunk,
        )
        clean_xy[:, pk, :] = locked_track
        stance_map[paw_nm] = st_mask

    # Step 5: Height adaptation to compact Elkhound proportions (so Alf's paws firmly reach
    # the ground even when the source video features a longer-legged dog)
    l_trunk = props.trunk * L_trunk
    l_f1 = props.front_upper * L_trunk
    l_f2 = props.front_mid * L_trunk
    l_f3 = props.front_paw * L_trunk
    l_h1 = props.hind_thigh * L_trunk
    l_h2 = props.hind_crus * L_trunk
    l_h3 = props.hind_paw * L_trunk
    l_neck_eye = props.neck_to_eye * L_trunk
    l_eye_nose = props.eye_to_nose * L_trunk

    alf_standing_neck_h = 0.94 * (l_f1 + l_f2 + l_f3)
    standing_mask = inside_mask & (
        np.abs(neck_ref[:, 1] - tail_ref[:, 1]) < 0.16 * L_trunk
    )
    if np.sum(standing_mask) >= 5:
        obs_neck_h = float(np.median(ground_y - neck_ref[standing_mask, 1]))
        height_ratio = float(
            np.clip(alf_standing_neck_h / max(obs_neck_h, 1.0), 0.80, 1.08)
        )
    else:
        height_ratio = 1.0

    dx_med = float(np.median(clean_xy[:, idx_neck, 0] - clean_xy[:, idx_tail, 0]))
    default_facing = 1.0 if dx_med >= 0.0 else -1.0

    solved_frames: list[SolvedFramePose] = []
    for i in range(n_frames):
        t_sec = float(frames[i]["time_sec"])
        swapped_here: list[str] = []
        if front_swapped[i]:
            swapped_here.append("front_L/R")
        if hind_swapped[i]:
            swapped_here.append("hind_L/R")
        stance_here = [nm for nm, m in stance_map.items() if bool(m[i])]

        if not valid_frame[i]:
            solved_frames.append(
                SolvedFramePose(
                    frame_index=i,
                    time_sec=t_sec,
                    valid=False,
                    facing=default_facing,
                    scale_trunk=l_trunk,
                    ground_y=ground_y,
                    cam_cum_x=float(cam_cum_x[i]),
                    cam_dx=float(cam_dx[i]),
                    neck=np.zeros(2),
                    spine_mid=np.zeros(2),
                    pelvis=np.zeros(2),
                    sit_flexion=0.0,
                    eye_anchor=np.zeros(2),
                    nose_tip=np.zeros(2),
                    head_angle=0.0,
                    front_near=(np.zeros(2),) * 4,
                    front_far=(np.zeros(2),) * 4,
                    hind_near=(np.zeros(2),) * 4,
                    hind_far=(np.zeros(2),) * 4,
                    gated_keypoints=gated_flags[i],
                    swapped_limbs=swapped_here,
                    stance_paws=stance_here,
                )
            )
            continue

        # Scale height above ground by height_ratio to match Alf's exact proportions
        obs_neck = clean_xy[i, idx_neck].copy()
        obs_tail = clean_xy[i, idx_tail].copy()
        obs_neck[1] = ground_y - height_ratio * (ground_y - obs_neck[1])
        obs_tail[1] = ground_y - height_ratio * (ground_y - obs_tail[1])

        dx = float(obs_neck[0] - obs_tail[0])
        facing = (
            1.0
            if (abs(dx) > 15.0 and dx > 0)
            else (-1.0 if abs(dx) > 15.0 else default_facing)
        )

        spine_vec = obs_tail - obs_neck
        spine_len = float(np.linalg.norm(spine_vec))
        spine_dir = (
            spine_vec / spine_len
            if spine_len >= 1e-4
            else np.array([-facing, 0.0], dtype=np.float64)
        )

        b_x1, _, b_x2, _ = bbox_arr[i]
        near_left_border = b_x1 <= margin
        near_right_border = b_x2 >= img_w - margin

        if (facing > 0 and near_left_border) or (facing < 0 and near_right_border):
            p_neck = obs_neck.copy()
            p_pelvis = p_neck + spine_dir * l_trunk
        elif (facing > 0 and near_right_border) or (facing < 0 and near_left_border):
            p_pelvis = obs_tail.copy()
            p_neck = p_pelvis - spine_dir * l_trunk
        else:
            center = 0.55 * obs_neck + 0.45 * obs_tail
            p_neck = center - 0.45 * l_trunk * spine_dir
            p_pelvis = center + 0.55 * l_trunk * spine_dir

        pelvis_shift = p_pelvis - clean_xy[i, idx_tail]
        neck_shift = p_neck - clean_xy[i, idx_neck]

        if facing > 0:
            f_near_keys = ("R_Shoulder", "R_Elbow", "R_F_Paw")
            f_far_keys = ("L_Shoulder", "L_Elbow", "L_F_Paw")
            h_near_keys = ("R_Hip", "R_Knee", "R_B_Paw")
            h_far_keys = ("L_Hip", "L_Knee", "L_B_Paw")
        else:
            f_near_keys = ("L_Shoulder", "L_Elbow", "L_F_Paw")
            f_far_keys = ("R_Shoulder", "R_Elbow", "R_F_Paw")
            h_near_keys = ("L_Hip", "L_Knee", "L_B_Paw")
            h_far_keys = ("R_Hip", "R_Knee", "R_B_Paw")

        hind_cross_sign = -facing
        front_cross_sign = +facing

        def _adj_mid(pt: np.ndarray, sh_x: float) -> np.ndarray:
            out_pt = pt.copy()
            out_pt[0] += sh_x
            out_pt[1] = ground_y - height_ratio * (ground_y - out_pt[1])
            return out_pt

        def _adj_paw(pt: np.ndarray, sh_x: float, border_shift: bool) -> np.ndarray:
            out_pt = pt.copy()
            if border_shift:
                out_pt[0] += sh_x
            out_pt[1] = ground_y - height_ratio * (ground_y - out_pt[1])
            return out_pt

        b_shift_neck = abs(float(neck_shift[0])) > 18.0
        b_shift_pelvis = abs(float(pelvis_shift[0])) > 22.0

        front_near = _solve_three_segment_limb(
            root=p_neck,
            obs_j1=_adj_mid(clean_xy[i, k_idx[f_near_keys[0]]], float(neck_shift[0])),
            obs_j2=_adj_mid(clean_xy[i, k_idx[f_near_keys[1]]], float(neck_shift[0])),
            obs_paw=_adj_paw(clean_xy[i, k_idx[f_near_keys[2]]], float(neck_shift[0]), b_shift_neck),
            l1=l_f1,
            l2=l_f2,
            l3=l_f3,
            preferred_cross_sign=front_cross_sign,
            ground_y=ground_y,
            facing=facing,
            is_hind=False,
        )
        front_far = _solve_three_segment_limb(
            root=p_neck,
            obs_j1=_adj_mid(clean_xy[i, k_idx[f_far_keys[0]]], float(neck_shift[0])),
            obs_j2=_adj_mid(clean_xy[i, k_idx[f_far_keys[1]]], float(neck_shift[0])),
            obs_paw=_adj_paw(clean_xy[i, k_idx[f_far_keys[2]]], float(neck_shift[0]), b_shift_neck),
            l1=l_f1,
            l2=l_f2,
            l3=l_f3,
            preferred_cross_sign=front_cross_sign,
            ground_y=ground_y,
            facing=facing,
            is_hind=False,
        )
        hind_near = _solve_three_segment_limb(
            root=p_pelvis,
            obs_j1=_adj_mid(clean_xy[i, k_idx[h_near_keys[0]]], float(pelvis_shift[0])),
            obs_j2=_adj_mid(clean_xy[i, k_idx[h_near_keys[1]]], float(pelvis_shift[0])),
            obs_paw=_adj_paw(clean_xy[i, k_idx[h_near_keys[2]]], float(pelvis_shift[0]), b_shift_pelvis),
            l1=l_h1,
            l2=l_h2,
            l3=l_h3,
            preferred_cross_sign=hind_cross_sign,
            ground_y=ground_y,
            facing=facing,
            is_hind=True,
        )
        hind_far = _solve_three_segment_limb(
            root=p_pelvis,
            obs_j1=_adj_mid(clean_xy[i, k_idx[h_far_keys[0]]], float(pelvis_shift[0])),
            obs_j2=_adj_mid(clean_xy[i, k_idx[h_far_keys[1]]], float(pelvis_shift[0])),
            obs_paw=_adj_paw(clean_xy[i, k_idx[h_far_keys[2]]], float(pelvis_shift[0]), b_shift_pelvis),
            l1=l_h1,
            l2=l_h2,
            l3=l_h3,
            preferred_cross_sign=hind_cross_sign,
            ground_y=ground_y,
            facing=facing,
            is_hind=True,
        )

        # Compute sit flexion (0..1) and Bezier control point for lumbar arch
        spine_tilt_deg = math.degrees(
            math.atan2(
                float(p_pelvis[1] - p_neck[1]),
                max(10.0, abs(float(p_neck[0] - p_pelvis[0]))),
            )
        )
        sit_flexion = float(np.clip((spine_tilt_deg - 9.0) / 28.0, 0.0, 1.0))

        u_spine = (p_pelvis - p_neck) / max(float(np.linalg.norm(p_pelvis - p_neck)), 1e-4)
        d_up = np.array([-facing * u_spine[1], facing * u_spine[0]], dtype=np.float64)
        # Straight back when walking/standing; natural convex lumbar arch when sitting
        arch_amp = (0.088 * sit_flexion - 0.006 * (1.0 - sit_flexion)) * l_trunk
        spine_mid = 0.44 * p_neck + 0.56 * p_pelvis + d_up * arch_amp

        # Head and muzzle
        obs_eye = 0.5 * (clean_xy[i, k_idx["L_Eye"]] + clean_xy[i, k_idx["R_Eye"]]) + neck_shift
        obs_nose = clean_xy[i, k_idx["Nose"]] + neck_shift

        neck_eye_vec = obs_eye - p_neck
        if np.linalg.norm(neck_eye_vec) < 1e-3:
            neck_eye_dir = np.array([0.55 * facing, -0.83], dtype=np.float64)
        else:
            neck_eye_dir = neck_eye_vec / np.linalg.norm(neck_eye_vec)
        neck_eye_dir[0] = facing * max(0.18, abs(neck_eye_dir[0]))
        neck_eye_dir[1] = min(-0.35, neck_eye_dir[1])
        neck_eye_dir /= np.linalg.norm(neck_eye_dir)
        eye_anchor = p_neck + neck_eye_dir * l_neck_eye

        muzzle_vec = obs_nose - obs_eye
        if np.linalg.norm(muzzle_vec) < 1e-3:
            muzzle_dir = np.array([0.92 * facing, 0.25], dtype=np.float64)
        else:
            muzzle_dir = muzzle_vec / np.linalg.norm(muzzle_vec)
        raw_pitch = float(math.atan2(muzzle_dir[1], abs(muzzle_dir[0]) + 1e-5))
        clamped_pitch = float(np.clip(raw_pitch, math.radians(-35.0), math.radians(48.0)))
        muzzle_dir_fixed = np.array(
            [facing * math.cos(clamped_pitch), math.sin(clamped_pitch)], dtype=np.float64
        )
        nose_tip = eye_anchor + muzzle_dir_fixed * l_eye_nose

        solved_frames.append(
            SolvedFramePose(
                frame_index=i,
                time_sec=t_sec,
                valid=True,
                facing=facing,
                scale_trunk=l_trunk,
                ground_y=ground_y,
                cam_cum_x=float(cam_cum_x[i]),
                cam_dx=float(cam_dx[i]),
                neck=p_neck,
                spine_mid=spine_mid,
                pelvis=p_pelvis,
                sit_flexion=sit_flexion,
                eye_anchor=eye_anchor,
                nose_tip=nose_tip,
                head_angle=clamped_pitch,
                front_near=front_near,
                front_far=front_far,
                hind_near=hind_near,
                hind_far=hind_far,
                gated_keypoints=gated_flags[i],
                swapped_limbs=swapped_here,
                stance_paws=stance_here,
            )
        )

    return solved_frames
