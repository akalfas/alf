#!/usr/bin/env python3
"""
kinematics.py — Temporal left/right limb unswapping and ground stance foot-locking.

Why raw ViTPose keypoints cannot drive a 2D rig directly:
- In a side-view walk, left and right legs cross twice per stride, causing frame-by-frame
  detectors to randomly swap `L_*` and `R_*` labels; `_unswap_limb_pair_viterbi` enforces
  smooth trajectories across crossings.
- Handheld tracking shots introduce small frame-to-frame camera jitter even after background
  flow compensation; `_apply_stance_foot_lock` anchors planted paws in ground coordinates
  so feet do not skate during stance.

Real-world limits:
- `_unswap_limb_pair_viterbi` assumes the dog stays in a mostly lateral view; sharp 180-degree
  turns in the source clip would violate its constant swap penalty.
- `_apply_stance_foot_lock` expects a reasonably flat ground curve (`ground_y`); steep slopes
  or camera pitch differences between front and hind paws require per-paw ground estimates.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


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
