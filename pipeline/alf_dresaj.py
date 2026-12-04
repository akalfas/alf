#!/usr/bin/env python3
"""
alf_dresaj.py — Generates obedience training session videos with Alf from a text prompt
(or an LLM-generated JSON scenario).

Two-layer architecture:
1. Director / Trainer (LLM or stochastic canine obedience grammar): translates the prompt
   into a realistic command timeline (`la_pas`, `stop`, `sezi`, `culcat`, `pe_loc`) spanning
   the requested duration (default 120.0 seconds = 3,600 frames @ 30 fps).
2. Motion-Graph Synthesizer + Secondary Physics + Handheld Camera:
   - Seamlessly blends Alf's real walk cycle (`IMG_3333`) with canonical postures
     (`stop/stand`, `sit`, `sphinx down`), anchoring paws to the ground without foot sliding;
   - Adds canine auditory latency (0.18s ear perk before execution), lifelike thoracic
     breathing during `pe_loc`, spring physics (tail, ears, chest ruff), and a virtual
     handheld camera operator.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import skia

from skinned_alf import (
    DEFAULT_SKIN_SVG,
    SampledContour,
    SkinnedAlfRig,
    _hex_to_skia,
    _rot_vec,
    _simulate_spring_angles,
    build_skinned_alf_rig,
    deform_contour,
    solve_skinned_sequence,
)

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
POSES_DIR = PIPELINE_DIR / "poses"


# ---------------------------------------------------------------------------
# 1. Training scenario (Director / Trainer)
# ---------------------------------------------------------------------------


@dataclass
class TrainingStep:
    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    command: str          # "la_pas" | "stop" | "sezi" | "culcat" | "pe_loc"
    label_ro: str         # e.g. "LA PAS", "STOP", "ȘEZI", "CULCAT", "PE LOC"
    posture_before: str   # "walk" | "stand" | "sit" | "down"
    posture_after: str    # "walk" | "stand" | "sit" | "down"
    speed: float          # heel walk speed factor (0.88..1.16)
    look_up: float        # 0..1 how attentively the dog looks up at the trainer
    note: str


CMD_LABELS = {
    "la_pas": "LA PAS",
    "stop": "STOP",
    "sezi": "SEZI",
    "culcat": "CULCAT",
    "pe_loc": "PE LOC",
}

CMD_DISPLAY_DIACRITICS = {
    "la_pas": "LA PAS",
    "stop": "STOP",
    "sezi": "ȘEZI",
    "culcat": "CULCAT",
    "pe_loc": "PE LOC",
}


def parse_duration_from_prompt(prompt: str, default_sec: float = 120.0) -> float:
    p = prompt.lower()
    m_min = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:minute|minut|min\b)", p)
    if m_min:
        return float(m_min.group(1).replace(",", ".")) * 60.0
    m_sec = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:secunde|secunda|sec\b|s\b)", p)
    if m_sec:
        return float(m_sec.group(1).replace(",", "."))
    return default_sec


def _try_generate_via_gemini_api(prompt: str, total_sec: float) -> list[dict[str, Any]] | None:
    """Optional: if `--use-llm-api` is requested and `GEMINI_API_KEY` is set, query Gemini."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None
    import requests

    sys_inst = (
        "Ești un dresor profesionist de obediență canină. Generează DOAR un array JSON valid de pași "
        f"care însumează exact {total_sec:.1f} secunde. Fiecare element are cheile: "
        '{"command": "la_pas"|"stop"|"sezi"|"culcat"|"pe_loc", "duration_sec": float, "speed": float, "look_up": float, "note": str}. '
        "Reguli: `stop` urmează doar după `la_pas`; `pe_loc` durează 3.5-7.0s și păstrează postura curentă (`sezi`, `culcat` sau `stop`); "
        "`la_pas` durează 3.2-6.8s; nu repeta identic aceeași comandă una după alta."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": f"{sys_inst}\n\nPrompt utilizator: {prompt}"}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7},
    }
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(txt)


def generate_training_scenario(
    prompt: str,
    total_sec: float | None = None,
    seed: int = 42,
    use_llm_api: bool = False,
) -> list[TrainingStep]:
    """
    Generates a realistic canine obedience session in which commands (`culcat`, `sezi`,
    `pe_loc`, `la_pas`, `stop`) appear in varied order while remaining faithful to how
    a real trainer works with a dog.
    """
    target_sec = total_sec if total_sec is not None else parse_duration_from_prompt(prompt, 120.0)
    rng = random.Random(seed)

    if use_llm_api:
        raw_llm = _try_generate_via_gemini_api(prompt, target_sec)
        if raw_llm:
            return _normalize_raw_steps(raw_llm, target_sec)

    raw_steps: list[dict[str, Any]] = []

    # Natural training opening: Alf waits attentively in a sit, then heels forward
    raw_steps.append(
        {"command": "sezi", "duration_sec": 2.4, "speed": 1.0, "look_up": 0.80, "note": "Poziția de bază la începutul filmării"}
    )
    raw_steps.append(
        {"command": "la_pas", "duration_sec": 4.6, "speed": 1.00, "look_up": 0.45, "note": "Pornire la pas lângă dresor"}
    )
    raw_steps.append(
        {"command": "stop", "duration_sec": 1.6, "speed": 1.0, "look_up": 0.75, "note": "Oprire curată la comandă"}
    )

    cur_posture = "stand"
    last_cmd = "stop"
    elapsed = sum(s["duration_sec"] for s in raw_steps)

    # Authentic repertoire of obedience transitions (with natural training weights)
    while elapsed < target_sec - 9.5:
        if cur_posture == "walk":
            # From a walk, the trainer usually calls STOP, or occasionally sit-in-motion or down-in-motion
            r = rng.random()
            if r < 0.68:
                cmd = "stop"
                dur = round(rng.uniform(1.3, 2.2), 2)
                look = round(rng.uniform(0.65, 0.88), 2)
                note = "Oprire la pas în așteptarea comenzii următoare"
                next_p = "stand"
            elif r < 0.88:
                cmd = "sezi"
                dur = round(rng.uniform(2.0, 2.8), 2)
                look = round(rng.uniform(0.75, 0.92), 2)
                note = "Șezi rapid direct din deplasare"
                next_p = "sit"
            else:
                cmd = "culcat"
                dur = round(rng.uniform(2.3, 3.1), 2)
                look = round(rng.uniform(0.60, 0.80), 2)
                note = "Culcat din mers (exercițiu de control)"
                next_p = "down"
            spd = 1.0

        elif cur_posture == "stand":
            choices = [
                ("sezi", 0.40, (1.8, 2.6), (0.72, 0.92), "sit", "Așezare la picior după oprire"),
                ("culcat", 0.28, (2.2, 3.0), (0.55, 0.78), "down", "Culcat direct din stând"),
                ("pe_loc", 0.16, (3.4, 4.8), (0.80, 0.95), "stand", "Fixare pe loc în picioare"),
                ("la_pas", 0.16, (3.8, 6.2), (0.35, 0.58), "walk", "Reluare deplasare la pas"),
            ]
            if last_cmd == "pe_loc":
                choices = [c for c in choices if c[0] != "pe_loc"]
            cmd, dur, look, next_p, note = _pick_weighted(rng, choices)
            spd = round(rng.uniform(0.92, 1.14), 2) if cmd == "la_pas" else 1.0

        elif cur_posture == "sit":
            choices = [
                ("culcat", 0.42, (2.0, 2.9), (0.55, 0.78), "down", "Trecere din șezi în culcat"),
                ("pe_loc", 0.30, (3.8, 6.2), (0.82, 0.96), "sit", "Rămânere pe loc în șezi cu contact vizual"),
                ("la_pas", 0.28, (3.8, 6.4), (0.38, 0.58), "walk", "Plecare energică la pas din șezi"),
            ]
            if last_cmd == "pe_loc":
                choices = [c for c in choices if c[0] != "pe_loc"]
            cmd, dur, look, next_p, note = _pick_weighted(rng, choices)
            spd = round(rng.uniform(0.92, 1.14), 2) if cmd == "la_pas" else 1.0

        else:  # cur_posture == "down"
            choices = [
                ("sezi", 0.42, (1.9, 2.7), (0.75, 0.92), "sit", "Ridicare curată din culcat în șezi"),
                ("pe_loc", 0.38, (4.2, 7.0), (0.70, 0.90), "down", "Așteptare calmă pe loc în culcat"),
                ("la_pas", 0.20, (4.0, 6.2), (0.40, 0.58), "walk", "Ridicare directă la pas din culcat"),
            ]
            if last_cmd == "pe_loc":
                choices = [c for c in choices if c[0] != "pe_loc"]
            cmd, dur, look, next_p, note = _pick_weighted(rng, choices)
            spd = round(rng.uniform(0.92, 1.12), 2) if cmd == "la_pas" else 1.0

        raw_steps.append(
            {"command": cmd, "duration_sec": dur, "speed": spd, "look_up": look, "note": note}
        )
        elapsed += dur
        cur_posture = next_p
        last_cmd = cmd

    # Natural training finale over the last ~9.5 seconds:
    # final heel (`la_pas`) -> `stop` -> `sezi` -> calm `pe_loc` hold through 120.0s
    rem = max(3.5, target_sec - elapsed)
    if cur_posture != "walk" and rem >= 7.5:
        d_walk = round(min(4.0, rem - 5.2), 2)
        raw_steps.append(
            {"command": "la_pas", "duration_sec": d_walk, "speed": 1.0, "look_up": 0.48, "note": "Ultima deplasare la pas"}
        )
        rem -= d_walk
        cur_posture = "walk"

    if cur_posture == "walk" and rem >= 3.5:
        d_stop = round(min(1.5, rem * 0.28), 2)
        raw_steps.append(
            {"command": "stop", "duration_sec": d_stop, "speed": 1.0, "look_up": 0.78, "note": "Oprire finală la semn"}
        )
        rem -= d_stop
        cur_posture = "stand"

    if cur_posture != "sit" and rem >= 2.8:
        d_sit = round(min(2.0, rem * 0.45), 2)
        raw_steps.append(
            {"command": "sezi", "duration_sec": d_sit, "speed": 1.0, "look_up": 0.85, "note": "Așezare de final"}
        )
        rem -= d_sit

    raw_steps.append(
        {"command": "pe_loc", "duration_sec": round(max(1.0, rem), 3), "speed": 1.0, "look_up": 0.90, "note": "Pe loc liniștit la finalul sesiunii"}
    )

    return _normalize_raw_steps(raw_steps, target_sec)


def _pick_weighted(rng: random.Random, items: list[tuple[Any, ...]]) -> tuple[str, float, float, str, str]:
    total_w = sum(it[1] for it in items)
    r = rng.uniform(0.0, total_w)
    acc = 0.0
    chosen = items[-1]
    for it in items:
        acc += it[1]
        if r <= acc:
            chosen = it
            break
    cmd, _, dur_rng, look_rng, next_p, note = chosen
    return (
        cmd,
        round(rng.uniform(*dur_rng), 2),
        round(rng.uniform(*look_rng), 2),
        next_p,
        note,
    )


def _normalize_raw_steps(raw_steps: list[dict[str, Any]], target_sec: float) -> list[TrainingStep]:
    raw_sum = sum(max(0.8, float(s.get("duration_sec", 2.0))) for s in raw_steps)
    scale = target_sec / max(raw_sum, 1e-4)

    out: list[TrainingStep] = []
    t_cur = 0.0
    p_cur = "sit"
    for idx, s in enumerate(raw_steps):
        cmd = str(s["command"]).lower().strip()
        if cmd not in CMD_LABELS:
            cmd = "pe_loc"
        dur = float(s.get("duration_sec", 2.0)) * scale
        t_next = target_sec if idx == len(raw_steps) - 1 else round(t_cur + dur, 4)
        dur_exact = round(t_next - t_cur, 4)

        if cmd == "la_pas":
            p_after = "walk"
        elif cmd == "stop":
            p_after = "stand"
        elif cmd == "sezi":
            p_after = "sit"
        elif cmd == "culcat":
            p_after = "down"
        else:  # pe_loc maintains the current static posture
            p_after = "stand" if p_cur == "walk" else p_cur

        out.append(
            TrainingStep(
                index=idx,
                start_sec=round(t_cur, 4),
                end_sec=round(t_next, 4),
                duration_sec=dur_exact,
                command=cmd,
                label_ro=CMD_DISPLAY_DIACRITICS[cmd],
                posture_before=p_cur,
                posture_after=p_after,
                speed=float(s.get("speed", 1.0)),
                look_up=float(s.get("look_up", 0.65)),
                note=str(s.get("note", "")),
            )
        )
        t_cur = t_next
        p_cur = p_after
    return out


# ---------------------------------------------------------------------------
# 2. Canonical posture library and Alf's real walk cycle
# ---------------------------------------------------------------------------


@dataclass
class MotionLibrary:
    rig: SkinnedAlfRig
    walk_loop_bones: list[list[tuple[np.ndarray, np.ndarray]]]  # 88 frames (4 real strides @ 30fps, C1 closed)
    walk_loop_lifts: np.ndarray  # (88, 4) paw sole lift heights [ff, hf, fn, hn]
    walk_stride_speed_svg: float  # ground speed in SVG units / frame at speed=1.0
    stand_bones: list[tuple[np.ndarray, np.ndarray]]
    sit_bones: list[tuple[np.ndarray, np.ndarray]]
    down_bones: list[tuple[np.ndarray, np.ndarray]]


def _clone_bones(bones: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(a.copy(), b.copy()) for a, b in bones]


def build_motion_library(svg_path: Path = DEFAULT_SKIN_SVG) -> MotionLibrary:
    rig = build_skinned_alf_rig(svg_path)

    # A. Extract the 4-stride real walk loop (88 frames @ 30 fps) from Alf's walk (`IMG_3333`)
    pose_alf = json.loads((POSES_DIR / "alf_IMG_3333_pose.json").read_text(encoding="utf-8"))
    st_alf = solve_skinned_sequence(pose_alf, rig, smooth_sigma=1.0)

    f_start, n_loop = 41, 88  # 4 complete walk cycles (4 x 22 frames)
    raw_loop_bones: list[list[tuple[np.ndarray, np.ndarray]]] = []
    raw_lifts = np.zeros((n_loop, 4), dtype=np.float64)

    fn_spec = rig.limb_specs["fore_near"]
    ff_spec = rig.limb_specs["fore_far"]

    # In IMG_3333 the front paws had a small perspective offset (~26 SVG units) relative to the rear;
    # zero it out during stance so all 4 paws plant directly on the ground line
    fn_min_lift = min(st_alf[f_start + k].paw_shadows[2][2] for k in range(n_loop))
    ff_min_lift = min(st_alf[f_start + k].paw_shadows[0][2] for k in range(n_loop))

    for k in range(n_loop):
        st = st_alf[f_start + k]
        b = _clone_bones(st.live_bones)

        # Gently lower front-limb ankle and elbow by the constant perspective offset
        for b_ids, dy_fix in [((8, 9, 10, 11), fn_min_lift * 0.92), ((12, 13, 14, 15), ff_min_lift * 0.92)]:
            b[b_ids[0]] = (b[b_ids[0]][0], b[b_ids[0]][1] + np.array([0.0, 0.25 * dy_fix]))
            b[b_ids[1]] = (b[b_ids[0]][1].copy(), b[b_ids[1]][1] + np.array([0.0, 0.65 * dy_fix]))
            b[b_ids[2]] = (b[b_ids[1]][1].copy(), b[b_ids[2]][1] + np.array([0.0, dy_fix]))
            b[b_ids[3]] = (b[b_ids[2]][1].copy(), b[b_ids[3]][1] + np.array([0.0, dy_fix]))

        raw_loop_bones.append(b)
        raw_lifts[k, 0] = max(0.0, st.paw_shadows[0][2] - ff_min_lift * 0.92)
        raw_lifts[k, 1] = max(0.0, st.paw_shadows[1][2])
        raw_lifts[k, 2] = max(0.0, st.paw_shadows[2][2] - fn_min_lift * 0.92)
        raw_lifts[k, 3] = max(0.0, st.paw_shadows[3][2])

    # Circular Hermite closure across the last 8 frames for a 100% seamless infinite loop
    blend_w = 8
    loop_bones = [_clone_bones(b) for b in raw_loop_bones]
    loop_lifts = raw_lifts.copy()
    st_seam = st_alf[f_start + n_loop : f_start + n_loop + blend_w]
    for j in range(blend_w):
        idx_tail_f = n_loop - blend_w + j
        alpha = (j + 1) / (blend_w + 1)
        alpha_s = alpha * alpha * (3.0 - 2.0 * alpha)
        # Smoothly blend back into frame 0 of the loop
        loop_bones[idx_tail_f] = blend_bones_polar(raw_loop_bones[idx_tail_f], raw_loop_bones[0], alpha_s * 0.85)
        loop_lifts[idx_tail_f] = (1.0 - alpha_s * 0.85) * raw_lifts[idx_tail_f] + (alpha_s * 0.85) * raw_lifts[0]

    # Real ground speed during stance (SVG units / frame)
    hn_xs = np.array([loop_bones[k][18][1][0] for k in range(n_loop)])
    hn_dxs = -(hn_xs[1:] - hn_xs[:-1])
    stance_mask = (loop_lifts[:-1, 3] < 16.0) & (loop_lifts[1:, 3] < 16.0) & (hn_dxs > 2.0)
    walk_spd = float(np.median(hn_dxs[stance_mask])) if np.any(stance_mask) else 22.0

    # B. Real SIT posture (`sit_bones`, with hock and rear paw flat on the ground, eliminating
    # the S-hook artifact from video perspective) and base STAND posture (`stand_bones`)
    pose_sit = json.loads((POSES_DIR / "sample_dog_side_pose.json").read_text(encoding="utf-8"))
    st_sit = solve_skinned_sequence(pose_sit, rig, smooth_sigma=1.0)
    sit_bones = _make_clean_sit_bones(rig, st_sit[165].live_bones)

    # Build a balanced obedience STOP / STAND posture (limbs cleanly aligned beneath shoulders and hips)
    stand_bones = _make_square_stand_bones(rig, st_sit[55].live_bones)

    # C. Canonical SPHINX DOWN posture (`down_bones`)
    down_bones = _make_sphinx_down_bones(rig)

    return MotionLibrary(
        rig=rig,
        walk_loop_bones=loop_bones,
        walk_loop_lifts=loop_lifts,
        walk_stride_speed_svg=walk_spd,
        stand_bones=stand_bones,
        sit_bones=sit_bones,
        down_bones=down_bones,
    )


def _make_clean_sit_bones(
    rig: SkinnedAlfRig, ref_sit: list[tuple[np.ndarray, np.ndarray]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Plants the hock, metatarsus, and hind paw firmly on the ground in the SIT posture
    (removing the perspective S-curve from `sample_dog_side`).
    """
    b = _clone_bones(ref_sit)
    g_n, g_f = rig.ground_near_y, rig.ground_far_y
    fn_s = rig.limb_specs["fore_near"]
    ff_s = rig.limb_specs["fore_far"]
    hn_s = rig.limb_specs["hind_near"]
    hf_s = rig.limb_specs["hind_far"]

    def _toe(ank: np.ndarray, spec: Any) -> np.ndarray:
        r = math.radians(spec.rest_toe_deg)
        return ank + np.array([math.cos(r), math.sin(r)], dtype=np.float64) * spec.paw_toe_len

    # Forelimbs planted straight and clean in SIT (no carpal buckling)
    fn_sh = np.array([566.0, 342.0])
    fn_el = np.array([582.0, 482.0])
    fn_ca = np.array([632.0, 616.0])
    fn_an = np.array([650.0, g_n - fn_s.sole_drop])
    b[8], b[9], b[10], b[11] = (fn_sh, fn_el), (fn_el, fn_ca), (fn_ca, fn_an), (fn_an, _toe(fn_an, fn_s))

    ff_sh = np.array([624.0, 320.0])
    ff_el = np.array([648.0, 452.0])
    ff_ca = np.array([694.0, 580.0])
    ff_an = np.array([710.0, g_f - ff_s.sole_drop])
    b[12], b[13], b[14], b[15] = (ff_sh, ff_el), (ff_el, ff_ca), (ff_ca, ff_an), (ff_an, _toe(ff_an, ff_s))

    hn_hp = np.array([348.0, 548.0])
    hn_st = np.array([444.0, 584.0])
    hn_hk = np.array([378.0, g_n - 0.80 * hn_s.sole_drop])
    hn_an = np.array([476.0, g_n - hn_s.sole_drop])
    b[16], b[17], b[18], b[19] = (hn_hp, hn_st), (hn_st, hn_hk), (hn_hk, hn_an), (hn_an, _toe(hn_an, hn_s))

    hf_hp = np.array([372.0, 522.0])
    hf_st = np.array([476.0, 566.0])
    hf_hk = np.array([414.0, g_f - 0.80 * hf_s.sole_drop])
    hf_an = np.array([508.0, g_f - hf_s.sole_drop])
    b[20], b[21], b[22], b[23] = (hf_hp, hf_st), (hf_st, hf_hk), (hf_hk, hf_an), (hf_an, _toe(hf_an, hf_s))
    return b


def _make_square_stand_bones(
    rig: SkinnedAlfRig, ref_stand: list[tuple[np.ndarray, np.ndarray]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    b = _clone_bones(ref_stand)
    g_n, g_f = rig.ground_near_y, rig.ground_far_y
    fn_s = rig.limb_specs["fore_near"]
    ff_s = rig.limb_specs["fore_far"]
    hn_s = rig.limb_specs["hind_near"]
    hf_s = rig.limb_specs["hind_far"]

    def _toe_from(ank: np.ndarray, spec: Any) -> np.ndarray:
        r = math.radians(spec.rest_toe_deg)
        return ank + np.array([math.cos(r), math.sin(r)], dtype=np.float64) * spec.paw_toe_len

    # Forelimbs straight and squarely aligned during an obedience halt
    fn_sh = np.array([538.0, 304.0])
    fn_el = np.array([504.0, 462.0])
    fn_ca = np.array([520.0, 624.0])
    fn_an = np.array([530.0, g_n - fn_s.sole_drop])
    b[8], b[9], b[10], b[11] = (fn_sh, fn_el), (fn_el, fn_ca), (fn_ca, fn_an), (fn_an, _toe_from(fn_an, fn_s))

    ff_sh = np.array([598.0, 298.0])
    ff_el = np.array([568.0, 446.0])
    ff_ca = np.array([584.0, 598.0])
    ff_an = np.array([596.0, g_f - ff_s.sole_drop])
    b[12], b[13], b[14], b[15] = (ff_sh, ff_el), (ff_el, ff_ca), (ff_ca, ff_an), (ff_an, _toe_from(ff_an, ff_s))

    # Hindlimbs in clean athletic stance
    hn_hp = np.array([202.0, 358.0])
    hn_st = np.array([232.0, 482.0])
    hn_hk = np.array([170.0, 556.0])
    hn_an = np.array([196.0, g_n - hn_s.sole_drop])
    b[16], b[17], b[18], b[19] = (hn_hp, hn_st), (hn_st, hn_hk), (hn_hk, hn_an), (hn_an, _toe_from(hn_an, hn_s))

    hf_hp = np.array([242.0, 346.0])
    hf_st = np.array([278.0, 464.0])
    hf_hk = np.array([222.0, 536.0])
    hf_an = np.array([248.0, g_f - hf_s.sole_drop])
    b[20], b[21], b[22], b[23] = (hf_hp, hf_st), (hf_st, hf_hk), (hf_hk, hf_an), (hf_an, _toe_from(hf_an, hf_s))

    return b


def _make_sphinx_down_bones(rig: SkinnedAlfRig) -> list[tuple[np.ndarray, np.ndarray]]:
    g_n = rig.ground_near_y
    g_f = rig.ground_far_y

    rest_ruff_vec = rig.rest_bones[2][1] - rig.rest_bones[2][0]
    rest_tail_vec = rig.rest_bones[7][1] - rig.rest_bones[7][0]
    rest_ear_f_offset = rig.rest_bones[5][0] - rig.rest_bones[4][0]
    rest_ear_f_vec = rig.rest_bones[5][1] - rig.rest_bones[5][0]
    rest_ear_n_offset = rig.rest_bones[6][0] - rig.rest_bones[4][0]
    rest_ear_n_vec = rig.rest_bones[6][1] - rig.rest_bones[6][0]
    rest_head_vec = rig.rest_bones[4][1] - rig.rest_bones[4][0]

    live_tail = np.array([190.0, g_n - 184.0])
    live_neck = np.array([568.0, g_n - 196.0])
    live_spine_mid = np.array([379.0, g_n - 196.0])
    live_brisket = live_neck + _rot_vec(rest_ruff_vec, -18.0)

    neck_dir = np.array([math.cos(math.radians(-41.0)), math.sin(math.radians(-41.0))])
    live_head_piv = live_neck + neck_dir * rig.rest_lengths[3]
    head_rot_delta = -3.0
    live_nose = live_head_piv + _rot_vec(rest_head_vec, head_rot_delta)

    ear_f_base = live_head_piv + _rot_vec(rest_ear_f_offset, head_rot_delta)
    ear_f_tip = ear_f_base + _rot_vec(rest_ear_f_vec, 0.45 * head_rot_delta)
    ear_n_base = live_head_piv + _rot_vec(rest_ear_n_offset, head_rot_delta)
    ear_n_tip = ear_n_base + _rot_vec(rest_ear_n_vec, 0.45 * head_rot_delta)
    live_tail_top = live_tail + _rot_vec(rest_tail_vec, 4.0)

    fn_s = rig.limb_specs["fore_near"]
    ff_s = rig.limb_specs["fore_far"]
    hn_s = rig.limb_specs["hind_near"]
    hf_s = rig.limb_specs["hind_far"]

    def _toe(ank: np.ndarray, spec: Any) -> np.ndarray:
        r = math.radians(spec.rest_toe_deg)
        return ank + np.array([math.cos(r), math.sin(r)], dtype=np.float64) * spec.paw_toe_len

    # Forearms extended horizontally on the ground ahead (obedience sphinx down)
    fn_sh = np.array([540.0, g_n - 178.0])
    fn_el = np.array([496.0, g_n - fn_s.sole_drop - 2.0])
    fn_ca = np.array([668.0, g_n - fn_s.sole_drop])
    fn_an = np.array([704.0, g_n - fn_s.sole_drop])

    ff_sh = np.array([606.0, g_f - 165.0])
    ff_el = np.array([574.0, g_f - ff_s.sole_drop - 2.0])
    ff_ca = np.array([726.0, g_f - ff_s.sole_drop])
    ff_an = np.array([758.0, g_f - ff_s.sole_drop])

    # Hindlimbs tucked compactly beneath the croup
    hn_hp = np.array([258.0, g_n - 142.0])
    hn_st = np.array([352.0, g_n - 98.0])
    hn_hk = np.array([278.0, g_n - 0.65 * hn_s.sole_drop])
    hn_an = np.array([366.0, g_n - hn_s.sole_drop])

    hf_hp = np.array([288.0, g_f - 135.0])
    hf_st = np.array([386.0, g_f - 88.0])
    hf_hk = np.array([318.0, g_f - 0.65 * hf_s.sole_drop])
    hf_an = np.array([398.0, g_f - hf_s.sole_drop])

    return [
        (live_tail, live_spine_mid),
        (live_spine_mid, live_neck),
        (live_neck, live_brisket),
        (live_neck, live_head_piv),
        (live_head_piv, live_nose),
        (ear_f_base, ear_f_tip),
        (ear_n_base, ear_n_tip),
        (live_tail, live_tail_top),
        (fn_sh, fn_el), (fn_el, fn_ca), (fn_ca, fn_an), (fn_an, _toe(fn_an, fn_s)),
        (ff_sh, ff_el), (ff_el, ff_ca), (ff_ca, ff_an), (ff_an, _toe(ff_an, ff_s)),
        (hn_hp, hn_st), (hn_st, hn_hk), (hn_hk, hn_an), (hn_an, _toe(hn_an, hn_s)),
        (hf_hp, hf_st), (hf_st, hf_hk), (hf_hk, hf_an), (hf_an, _toe(hf_an, hf_s)),
    ]


# ---------------------------------------------------------------------------
# 3. Polar bone-chain interpolation + Motion-Graph & Physics synthesis
# ---------------------------------------------------------------------------

_CHAIN_PARENT = {
    1: 0, 3: 1, 4: 3,
    9: 8, 10: 9, 11: 10,
    13: 12, 14: 13, 15: 14,
    17: 16, 18: 17, 19: 18,
    21: 20, 22: 21, 23: 22,
}


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-5), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def blend_bones_polar(
    bA: list[tuple[np.ndarray, np.ndarray]],
    bB: list[tuple[np.ndarray, np.ndarray]],
    t_body: float,
    t_fore: float | None = None,
    t_hind: float | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Interpolates angles and lengths of each bone (preserving segment volume across large rotations)
    and supports anatomical phase offsets between torso, forelimbs, and hindlimbs.
    """
    tf = t_body if t_fore is None else t_fore
    th_limb = t_body if t_hind is None else t_hind
    out: list[tuple[np.ndarray, np.ndarray]] = []

    for k in range(len(bA)):
        if 8 <= k <= 15:
            tk = tf
        elif 16 <= k <= 23:
            tk = th_limb
        else:
            tk = t_body

        a0, b0 = bA[k]
        a1, b1 = bB[k]
        v0, v1 = b0 - a0, b1 - a1
        L0, L1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
        ang0, ang1 = math.atan2(float(v0[1]), float(v0[0])), math.atan2(float(v1[1]), float(v1[0]))
        dang = (ang1 - ang0 + math.pi) % (2.0 * math.pi) - math.pi
        ang = ang0 + tk * dang
        L = (1.0 - tk) * L0 + tk * L1
        vec = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64) * L

        if k in _CHAIN_PARENT:
            start = out[_CHAIN_PARENT[k]][1].copy()
        elif k == 2:
            start = out[1][1].copy()
        elif k == 7:
            start = out[0][0].copy()
        else:
            start = (1.0 - tk) * a0 + tk * a1
        out.append((start, start + vec))

    return out


def _sample_walk_loop(
    lib: MotionLibrary, phase_frames: float
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    n = len(lib.walk_loop_bones)
    f_mod = phase_frames % n
    i0 = int(math.floor(f_mod)) % n
    i1 = (i0 + 1) % n
    frac = f_mod - math.floor(f_mod)
    if frac < 1e-4:
        return _clone_bones(lib.walk_loop_bones[i0]), lib.walk_loop_lifts[i0].copy()
    b = blend_bones_polar(lib.walk_loop_bones[i0], lib.walk_loop_bones[i1], frac)
    lifts = (1.0 - frac) * lib.walk_loop_lifts[i0] + frac * lib.walk_loop_lifts[i1]
    return b, lifts


@dataclass
class DresajFrame:
    frame_idx: int
    time_sec: float
    step_idx: int
    command: str
    label_ro: str
    posture: str
    is_new_cmd_flash: bool
    dog_world_x: float
    cam_world_x: float
    cam_sway_x: float
    cam_sway_y: float
    cam_zoom: float
    live_bones: list[tuple[np.ndarray, np.ndarray]]
    paw_lifts: np.ndarray  # (4,) [ff, hf, fn, hn]


def synthesize_training_frames(
    scenario: list[TrainingStep],
    lib: MotionLibrary,
    fps: float = 30.0,
) -> list[DresajFrame]:
    total_sec = scenario[-1].end_sec
    n_frames = int(round(total_sec * fps))
    rig = lib.rig

    pose_map = {
        "stand": lib.stand_bones,
        "sit": lib.sit_bones,
        "down": lib.down_bones,
    }

    rest_ear_f_offset = rig.rest_bones[5][0] - rig.rest_bones[4][0]
    rest_ear_f_vec = rig.rest_bones[5][1] - rig.rest_bones[5][0]
    rest_ear_n_offset = rig.rest_bones[6][0] - rig.rest_bones[4][0]
    rest_ear_n_vec = rig.rest_bones[6][1] - rig.rest_bones[6][0]
    rest_head_vec = rig.rest_bones[4][1] - rig.rest_bones[4][0]
    rest_head_deg = math.degrees(math.atan2(float(rest_head_vec[1]), float(rest_head_vec[0])))

    raw_bones_seq: list[list[tuple[np.ndarray, np.ndarray]]] = []
    lifts_seq = np.zeros((n_frames, 4), dtype=np.float64)
    world_x_seq = np.zeros(n_frames, dtype=np.float64)
    step_for_frame: list[TrainingStep] = []

    walk_phase = 0.0
    dog_world_x = 0.0
    last_transition_snapshot: list[tuple[np.ndarray, np.ndarray]] = _clone_bones(lib.sit_bones)
    active_step_idx = -1

    # Natural canine auditory latency (0.18s between trainer's verbal cue and movement initiation)
    reaction_delay = 0.18

    s_ptr = 0
    for i in range(n_frames):
        t = i / fps
        while s_ptr + 1 < len(scenario) and t >= scenario[s_ptr].end_sec - 1e-6:
            s_ptr += 1
        step = scenario[s_ptr]
        step_for_frame.append(step)

        if step.index != active_step_idx:
            if i > 0:
                last_transition_snapshot = _clone_bones(raw_bones_seq[-1])
            active_step_idx = step.index

        local_t = t - step.start_sec
        eff_t = max(0.0, local_t - (reaction_delay if step.index > 0 else 0.0))

        # 1. Compute base bones + lifted paws + ground anchoring (no foot sliding)
        if step.posture_after == "walk":
            blend_in_dur = 0.38
            w_walk = _smoothstep(0.0, blend_in_dur, eff_t)
            cur_spd = step.speed * w_walk
            walk_phase += cur_spd
            w_bones, w_lifts = _sample_walk_loop(lib, walk_phase)
            if w_walk < 0.999:
                bones = blend_bones_polar(last_transition_snapshot, w_bones, w_walk)
                lifts = w_lifts * w_walk
                # Slight step-off lift during transition
                lifts[2] += 14.0 * math.sin(math.pi * w_walk)
            else:
                bones = w_bones
                lifts = w_lifts
            dog_world_x += lib.walk_stride_speed_svg * cur_spd

        elif step.posture_before == "walk" and step.posture_after != "walk":
            # Halt from walk (into stand, sit, or down) with smooth physical deceleration
            trans_dur = 0.38 if step.posture_after == "stand" else (0.58 if step.posture_after == "sit" else 0.72)
            u = _smoothstep(0.0, trans_dur, eff_t)
            rem_spd = step.speed * (1.0 - u)
            walk_phase += rem_spd * 0.65
            w_bones, w_lifts = _sample_walk_loop(lib, walk_phase)
            target_b = pose_map[step.posture_after]
            bones = blend_bones_polar(w_bones, target_b, u)
            lifts = w_lifts * (1.0 - u)
            dog_world_x += lib.walk_stride_speed_svg * rem_spd * 0.65

        elif step.posture_before != step.posture_after:
            # Transitions between static postures (stand <-> sit <-> down) with authentic biomechanical phase offsets
            p0, p1 = step.posture_before, step.posture_after
            target_b = pose_map[p1]

            if (p0, p1) == ("sit", "down"):
                trans_dur = 0.68
                u_fore = _smoothstep(0.0, trans_dur * 0.88, eff_t)
                u_body = _smoothstep(trans_dur * 0.08, trans_dur, eff_t)
                u_hind = _smoothstep(0.0, trans_dur * 0.92, eff_t)
                bones = blend_bones_polar(last_transition_snapshot, target_b, u_body, u_fore, u_hind)
                lifts = np.array([10.0 * math.sin(math.pi * u_fore), 0.0, 14.0 * math.sin(math.pi * u_fore), 0.0])
                anchor_kind = "hind"
            elif (p0, p1) == ("down", "sit"):
                trans_dur = 0.64
                u_body = _smoothstep(0.0, trans_dur * 0.90, eff_t)
                u_fore = _smoothstep(trans_dur * 0.08, trans_dur, eff_t)
                u_hind = _smoothstep(0.0, trans_dur * 0.90, eff_t)
                bones = blend_bones_polar(last_transition_snapshot, target_b, u_body, u_fore, u_hind)
                lifts = np.array([10.0 * math.sin(math.pi * u_fore), 0.0, 14.0 * math.sin(math.pi * u_fore), 0.0])
                anchor_kind = "hind"
            elif (p0, p1) in (("stand", "sit"), ("sit", "stand")):
                trans_dur = 0.56
                u = _smoothstep(0.0, trans_dur, eff_t)
                bones = blend_bones_polar(last_transition_snapshot, target_b, u)
                lifts = np.array([0.0, 10.0 * math.sin(math.pi * u), 0.0, 14.0 * math.sin(math.pi * u)])
                anchor_kind = "fore"  # obedience tuck-sit: front paws stay pinned in place
            else:  # stand <-> down
                trans_dur = 0.72
                u_body = _smoothstep(0.0, trans_dur, eff_t)
                u_fore = _smoothstep(0.05 * trans_dur, trans_dur, eff_t)
                bones = blend_bones_polar(last_transition_snapshot, target_b, u_body, u_fore, u_body)
                lifts = np.array([8.0 * math.sin(math.pi * u_fore), 0.0, 10.0 * math.sin(math.pi * u_fore), 0.0])
                anchor_kind = "hind"

            if i > 0:
                prev_b = raw_bones_seq[-1]
                if anchor_kind == "hind":
                    dx_anc = float(bones[18][1][0] - prev_b[18][1][0])
                else:
                    dx_anc = float(bones[10][1][0] - prev_b[10][1][0])
                dog_world_x -= dx_anc
        else:
            # Held posture (`pe_loc` or wait): maintain posture without freezing
            bones = _clone_bones(pose_map[step.posture_after])
            lifts = np.zeros(4, dtype=np.float64)

        # 2. Organic micro-life: thoracic breathing + attentive gaze toward trainer + ear perk on cue
        is_stationary = step.posture_after != "walk"
        breath = math.sin(2.0 * math.pi * 0.38 * t) * (2.6 if is_stationary else 1.0)
        # Subtle chest and mid-spine expansion during inhalation
        bones[0] = (bones[0][0], bones[0][1] + np.array([0.0, -0.55 * breath]))
        bones[1] = (bones[0][1].copy(), bones[1][1] + np.array([0.0, -0.35 * breath]))
        bones[2] = (bones[1][1].copy(), bones[2][1] + np.array([0.35 * breath, 0.85 * breath]))

        # Attentive upward gaze toward the trainer (`look_up`) + ear twitch on hearing the cue
        cmd_cue_pulse = math.exp(-max(0.0, local_t - 0.03) / 0.22) if local_t >= 0.02 else 0.0
        gaze_up_deg = -(step.look_up * 9.5 + 3.5 * cmd_cue_pulse + 1.8 * math.sin(2.0 * math.pi * 0.21 * t + 0.7))

        neck_start = bones[1][1].copy()
        neck_vec = _rot_vec(bones[3][1] - bones[3][0], 0.42 * gaze_up_deg)
        head_piv = neck_start + neck_vec
        bones[3] = (neck_start, head_piv)

        cur_h_vec = bones[4][1] - bones[4][0]
        new_h_vec = _rot_vec(cur_h_vec, 0.65 * gaze_up_deg)
        bones[4] = (head_piv, head_piv + new_h_vec)

        head_deg_now = math.degrees(math.atan2(float(new_h_vec[1]), float(new_h_vec[0]))) - rest_head_deg
        ear_alert_deg = -6.0 * cmd_cue_pulse - 2.2 * max(0.0, math.sin(2.0 * math.pi * 0.31 * t))
        ef_b = head_piv + _rot_vec(rest_ear_f_offset, head_deg_now)
        ef_t = ef_b + _rot_vec(rest_ear_f_vec, 0.45 * head_deg_now + 0.8 * ear_alert_deg)
        en_b = head_piv + _rot_vec(rest_ear_n_offset, head_deg_now)
        en_t = en_b + _rot_vec(rest_ear_n_vec, 0.45 * head_deg_now + ear_alert_deg)
        bones[5] = (ef_b, ef_t)
        bones[6] = (en_b, en_t)

        raw_bones_seq.append(bones)
        lifts_seq[i] = lifts
        world_x_seq[i] = dog_world_x

    # 3. Global secondary physics (spring-damper across all 3,600 frames)
    neck_y = np.array([rig.ground_near_y - b[1][1][1] for b in raw_bones_seq])
    tail_y = np.array([rig.ground_near_y - b[0][0][1] for b in raw_bones_seq])
    acc_neck_y = np.gradient(np.gradient(neck_y)) * (fps * fps) / rig.rest_spine_len
    acc_tail_y = np.gradient(np.gradient(tail_y)) * (fps * fps) / rig.rest_spine_len
    acc_fwd_x = np.gradient(np.gradient(world_x_seq)) * (fps * fps) / rig.rest_spine_len

    tail_sp = _simulate_spring_angles(acc_tail_y + 0.55 * acc_fwd_x, fps, omega_n=13.5, zeta=0.30, gain_deg=0.48, max_deg=10.0)
    ruff_sp = _simulate_spring_angles(acc_neck_y + 0.45 * acc_fwd_x, fps, omega_n=16.5, zeta=0.36, gain_deg=0.38, max_deg=7.0)
    ear_sp = _simulate_spring_angles(acc_neck_y - 0.40 * acc_fwd_x, fps, omega_n=18.5, zeta=0.32, gain_deg=0.42, max_deg=8.0)

    # 4. Human camera operator with velocity feedforward (zero lag during heel walk)
    cam_world_x = np.zeros(n_frames, dtype=np.float64)
    dog_vel_world = np.gradient(world_x_seq) * fps
    cam_pos = float(world_x_seq[0]) + 18.0
    cam_vel = 0.0
    smooth_target_vel = 0.0
    dt = 1.0 / fps
    omega_cam = 7.5
    zeta_cam = 0.95
    for i in range(n_frames):
        alpha_v = 1.0 - math.exp(-dt / 0.12)
        smooth_target_vel += alpha_v * (float(dog_vel_world[i]) - smooth_target_vel)
        look_ahead = 65.0 if step_for_frame[i].posture_after == "walk" else 18.0
        target_cx = float(world_x_seq[i]) + look_ahead
        acc_c = (omega_cam**2) * (target_cx - cam_pos) + 2.0 * zeta_cam * omega_cam * (smooth_target_vel - cam_vel)
        cam_vel += acc_c * dt
        cam_pos += cam_vel * dt
        cam_world_x[i] = cam_pos

    out_frames: list[DresajFrame] = []
    for i in range(n_frames):
        t = i / fps
        st = step_for_frame[i]
        b = raw_bones_seq[i]

        # Apply spring angles to tail, chest ruff, and ears
        b[7] = (b[0][0].copy(), b[0][0] + _rot_vec(b[7][1] - b[7][0], float(tail_sp[i])))
        b[2] = (b[1][1].copy(), b[1][1] + _rot_vec(b[2][1] - b[2][0], float(ruff_sp[i])))
        b[5] = (b[5][0], b[5][0] + _rot_vec(b[5][1] - b[5][0], float(ear_sp[i]) * 0.85))
        b[6] = (b[6][0], b[6][0] + _rot_vec(b[6][1] - b[6][0], float(ear_sp[i])))

        # Subtle handheld sway (composed of incommensurate harmonics so it never feels mechanical)
        sway_x = 4.2 * math.sin(2.0 * math.pi * 0.23 * t) + 2.1 * math.sin(2.0 * math.pi * 0.51 * t + 1.3)
        sway_y = 2.6 * math.sin(2.0 * math.pi * 0.29 * t + 0.4) + 1.4 * math.sin(2.0 * math.pi * 0.63 * t + 2.1)
        zoom = 1.0 + 0.012 * math.sin(2.0 * math.pi * 0.11 * t + 0.8)

        out_frames.append(
            DresajFrame(
                frame_idx=i,
                time_sec=t,
                step_idx=st.index,
                command=st.command,
                label_ro=st.label_ro,
                posture=st.posture_after,
                is_new_cmd_flash=(t - st.start_sec) < 0.65,
                dog_world_x=float(world_x_seq[i]),
                cam_world_x=float(cam_world_x[i]),
                cam_sway_x=sway_x,
                cam_sway_y=sway_y,
                cam_zoom=zoom,
                live_bones=b,
                paw_lifts=lifts_seq[i],
            )
        )

    return out_frames


# ---------------------------------------------------------------------------
# 4. Fast Skia rendering (training ground + camera viewfinder + Skinned Alf)
# ---------------------------------------------------------------------------


def _deform_contour_fast(
    contour: SampledContour,
    a1_arr: np.ndarray,
    u1_arr: np.ndarray,
    n1_arr: np.ndarray,
    L1_arr: np.ndarray,
    s_perp_arr: np.ndarray,
) -> np.ndarray:
    """Vectorized NumPy implementation of LBS deformation + anti-pinch DQS rotation phasor."""
    inv_gamma = np.ones((len(contour.points), 1), dtype=np.float64)
    if contour.rest_bone_u is not None:
        u0_arr = contour.rest_bone_u
        cos_dt = np.sum(u0_arr * u1_arr, axis=1)
        sin_dt = u0_arr[:, 0] * u1_arr[:, 1] - u0_arr[:, 1] * u1_arr[:, 0]
        gamma = np.hypot(contour.weights @ cos_dt, contour.weights @ sin_dt)
        inv_gamma = np.clip(1.0 / np.maximum(gamma, 0.70), 1.0, 1.42)[:, None]

    pos_b = (
        a1_arr[None, :, :]
        + (contour.local_alpha * L1_arr[None, :])[:, :, None] * u1_arr[None, :, :]
        + (contour.local_beta * s_perp_arr[None, :] * inv_gamma)[:, :, None] * n1_arr[None, :, :]
    )
    out = np.sum(contour.weights[:, :, None] * pos_b, axis=1)
    if contour.ground_y_limit is not None:
        cushion = 9.0
        y_max = contour.ground_y_limit
        excess = out[:, 1] - (y_max - cushion)
        mask = excess > 0.0
        if np.any(mask):
            out[mask, 1] = (y_max - cushion) + (cushion + 1.5) * (1.0 - np.exp(-excess[mask] / (cushion + 1.5)))
    return out


class DresajVideoRenderer:
    def __init__(self, rig: SkinnedAlfRig, width: int = 1280, height: int = 720) -> None:
        self.rig = rig
        self.W = width - (width % 2)
        self.H = height - (height % 2)
        self.base_scale = (0.68 * self.H) / max(rig.char_height_svg, 400.0)
        self.typeface_bold = skia.Typeface.MakeFromName("Helvetica Neue", skia.FontStyle.Bold())
        self.typeface_reg = skia.Typeface.MakeFromName("Helvetica Neue", skia.FontStyle.Normal())

    def render_frame(self, fr: DresajFrame, total_sec: float) -> np.ndarray:
        W, H = self.W, self.H
        info = skia.ImageInfo.Make(
            W, H, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType
        )
        surface = skia.Surface.MakeRaster(info)
        canvas = surface.getCanvas()

        sc = self.base_scale * fr.cam_zoom
        g_near_svg = self.rig.ground_near_y
        g_far_svg = self.rig.ground_far_y

        panel_ground_near_y = 0.865 * H + fr.cam_sway_y
        panel_ground_far_y = panel_ground_near_y - (g_near_svg - g_far_svg) * sc
        horizon_y = panel_ground_far_y - 26.0 * sc

        # 1. Warm training-ground backdrop
        canvas.drawRect(
            skia.Rect.MakeWH(W, H),
            skia.Paint(
                Shader=skia.GradientShader.MakeLinear(
                    points=[(0, 0), (0, horizon_y)],
                    colors=[skia.Color(247, 244, 235), skia.Color(238, 232, 218)],
                )
            ),
        )
        canvas.drawRect(
            skia.Rect.MakeLTRB(0, horizon_y, W, H),
            skia.Paint(
                Shader=skia.GradientShader.MakeLinear(
                    points=[(0, horizon_y), (0, H)],
                    colors=[
                        skia.Color(228, 221, 206),
                        skia.Color(218, 209, 192),
                        skia.Color(206, 196, 178),
                    ],
                    positions=[0.0, 0.48, 1.0],
                )
            ),
        )
        canvas.drawLine(
            0, horizon_y, W, horizon_y,
            skia.Paint(AntiAlias=True, StrokeWidth=1.5, Color=skia.Color(186, 177, 160)),
        )

        # On-screen camera displacement in pixels
        cam_px_shift = -fr.cam_world_x * sc + fr.cam_sway_x
        dog_cx_px = 0.50 * W + (fr.dog_world_x - fr.cam_world_x) * sc + fr.cam_sway_x

        # Perspective markers along the training lane + subtle orange cones every 2 meters
        tile_svg = 210.0
        step_px = tile_svg * sc
        k0 = int(math.floor((-step_px - cam_px_shift) / step_px)) - 1
        k1 = int(math.ceil((W + step_px - cam_px_shift) / step_px)) + 1
        font_m = skia.Font(self.typeface_reg, max(10.0, 11.5 * (H / 720.0)))

        for k in range(k0, k1 + 1):
            tx_near = k * step_px + cam_px_shift
            tx_far = tx_near + 16.0
            if -60 <= tx_near <= W + 60:
                is_major = (k % 2 == 0)
                canvas.drawLine(
                    tx_far, horizon_y + 2.0, tx_near, H,
                    skia.Paint(
                        AntiAlias=True,
                        StrokeWidth=2.0 if is_major else 1.1,
                        Color=skia.Color(192, 183, 166, 170 if is_major else 115),
                    ),
                )
                # Training cone every ~2 meters (4 tiles)
                if k % 4 == 0:
                    cx_cone = tx_far
                    cy_cone = horizon_y + 5.0
                    cone_h = 22.0 * (H / 720.0)
                    cone_w = 9.0 * (H / 720.0)
                    # Cone base
                    canvas.drawRoundRect(
                        skia.Rect.MakeLTRB(cx_cone - cone_w * 1.25, cy_cone - 2, cx_cone + cone_w * 1.25, cy_cone + 2.5),
                        2, 2, skia.Paint(AntiAlias=True, Color=skia.Color(210, 102, 52, 215)),
                    )
                    cone_p = skia.Path()
                    cone_p.moveTo(cx_cone - cone_w, cy_cone)
                    cone_p.lineTo(cx_cone - cone_w * 0.24, cy_cone - cone_h)
                    cone_p.lineTo(cx_cone + cone_w * 0.24, cy_cone - cone_h)
                    cone_p.lineTo(cx_cone + cone_w, cy_cone)
                    cone_p.close()
                    canvas.drawPath(cone_p, skia.Paint(AntiAlias=True, Color=skia.Color(226, 116, 60, 215)))
                    # White reflective stripe on the cone
                    canvas.drawLine(
                        cx_cone - cone_w * 0.55, cy_cone - cone_h * 0.48,
                        cx_cone + cone_w * 0.55, cy_cone - cone_h * 0.48,
                        skia.Paint(AntiAlias=True, StrokeWidth=2.6, Color=skia.Color(250, 246, 238, 220)),
                    )
                    m_lbl = f"{(k // 4) * 2}m"
                    canvas.drawString(
                        m_lbl, cx_cone + cone_w * 1.4, cy_cone - 2.0, font_m,
                        skia.Paint(AntiAlias=True, Color=skia.Color(140, 132, 118, 190)),
                    )

        # 2. Precompute matrices for all 24 bones for vectorized LBS deformation
        nb = len(fr.live_bones)
        a1_arr = np.empty((nb, 2), dtype=np.float64)
        u1_arr = np.empty((nb, 2), dtype=np.float64)
        n1_arr = np.empty((nb, 2), dtype=np.float64)
        L1_arr = np.empty(nb, dtype=np.float64)
        for bi, (pa, pb) in enumerate(fr.live_bones):
            a1_arr[bi] = pa
            v = pb - pa
            L1 = max(float(np.linalg.norm(v)), 1e-4)
            L1_arr[bi] = L1
            u = v / L1
            u1_arr[bi] = u
            n1_arr[bi] = (-u[1], u[0])
        stretch_arr = np.clip(L1_arr / np.maximum(self.rig.rest_lengths, 1e-4), 0.86, 1.0)
        s_perp_arr = 1.0 / np.sqrt(stretch_arr)

        cx_svg = 485.0

        def _to_panel_pts(pts_svg: np.ndarray) -> np.ndarray:
            out = np.empty_like(pts_svg)
            out[:, 0] = dog_cx_px + (pts_svg[:, 0] - cx_svg) * sc
            out[:, 1] = panel_ground_near_y + (pts_svg[:, 1] - g_near_svg) * sc
            return out

        # Contact shadows beneath all 4 paws (plus soft chest shadow when lying down)
        b = fr.live_bones
        paw_specs = [
            (0.5 * (b[14][1][0] + b[15][1][0]), g_far_svg, float(fr.paw_lifts[0])),
            (0.5 * (b[22][1][0] + b[23][1][0]), g_far_svg, float(fr.paw_lifts[1])),
            (0.5 * (b[10][1][0] + b[11][1][0]), g_near_svg, float(fr.paw_lifts[2])),
            (0.5 * (b[18][1][0] + b[19][1][0]), g_near_svg, float(fr.paw_lifts[3])),
        ]
        for sole_x, g_y, lift_s in paw_specs:
            p_sh = _to_panel_pts(np.array([[sole_x, g_y]], dtype=np.float64))[0]
            ck = float(np.clip(1.0 - lift_s / (0.28 * self.rig.rest_spine_len), 0.25, 1.0))
            rx = (0.072 * self.rig.rest_spine_len * ck) * sc
            ry = (0.019 * self.rig.rest_spine_len * ck) * sc
            canvas.drawOval(
                skia.Rect.MakeLTRB(p_sh[0] - rx, p_sh[1] - ry, p_sh[0] + rx, p_sh[1] + ry),
                skia.Paint(
                    AntiAlias=True,
                    Color=skia.Color(135, 126, 110, int(round(122 * (ck**1.4)))),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.5, 4.0 * sc)),
                ),
            )

        # Additional soft under-torso shadow when Alf lowers into sit or down
        body_low = float(np.clip((b[1][1][1] - 320.0) / 175.0, 0.0, 1.0))
        if body_low > 0.05:
            p_bs = _to_panel_pts(np.array([[0.5 * (b[0][0][0] + b[1][1][0]) + 35.0, g_near_svg]], dtype=np.float64))[0]
            rx_b = 215.0 * sc * (0.55 + 0.45 * body_low)
            ry_b = 11.0 * sc
            canvas.drawOval(
                skia.Rect.MakeLTRB(p_bs[0] - rx_b, p_bs[1] - ry_b, p_bs[0] + rx_b, p_bs[1] + ry_b),
                skia.Paint(
                    AntiAlias=True,
                    Color=skia.Color(130, 120, 104, int(round(88 * body_low))),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.5, 7.0 * sc)),
                ),
            )

        base_sw = max(2.0, 4.4 * sc)
        corner_fx = skia.CornerPathEffect.Make(max(2.0, 5.2 * sc))

        def _draw_contours(contours: list[SampledContour]) -> None:
            for c in contours:
                def_svg = _deform_contour_fast(c, a1_arr, u1_arr, n1_arr, L1_arr, s_perp_arr)
                pts_p = _to_panel_pts(def_svg)

                full_path = skia.Path()
                full_path.moveTo(float(pts_p[0, 0]), float(pts_p[0, 1]))
                for idx_p in range(1, len(pts_p)):
                    full_path.lineTo(float(pts_p[idx_p, 0]), float(pts_p[idx_p, 1]))
                if c.closed:
                    full_path.close()

                if c.fill_hex is not None:
                    canvas.drawPath(
                        full_path,
                        skia.Paint(
                            AntiAlias=True,
                            Style=skia.Paint.kFill_Style,
                            Color=_hex_to_skia(c.fill_hex),
                            PathEffect=corner_fx,
                        ),
                    )

                if c.stroke_width_mul <= 0.01:
                    continue

                stroke_paint = skia.Paint(
                    AntiAlias=True,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=base_sw * c.stroke_width_mul,
                    StrokeCap=skia.Paint.kRound_Cap,
                    StrokeJoin=skia.Paint.kRound_Join,
                    Color=_hex_to_skia(c.stroke_hex),
                    PathEffect=corner_fx,
                )

                if c.open_seam_mask is None:
                    canvas.drawPath(full_path, stroke_paint)
                else:
                    mask = c.open_seam_mask
                    m_len = len(pts_p)
                    sub = skia.Path()
                    in_seg = False
                    for k_i in range(m_len + (1 if c.closed else 0)):
                        idx_mod = k_i % m_len
                        if mask[idx_mod]:
                            if not in_seg:
                                sub.moveTo(float(pts_p[idx_mod, 0]), float(pts_p[idx_mod, 1]))
                                in_seg = True
                            else:
                                sub.lineTo(float(pts_p[idx_mod, 0]), float(pts_p[idx_mod, 1]))
                        else:
                            in_seg = False
                    canvas.drawPath(sub, stroke_paint)

        _draw_contours(self.rig.far_hind_contours)
        _draw_contours(self.rig.far_fore_contours)
        _draw_contours(self.rig.body_head_tail_contours)
        _draw_contours(self.rig.body_detail_contours)
        _draw_contours(self.rig.near_hind_contours)
        _draw_contours(self.rig.near_fore_contours)

        # 3. Subtle camcorder viewfinder HUD ("filmed during obedience training")
        self._draw_camera_hud(canvas, fr, total_sec)

        return cv2.cvtColor(surface.toarray(), cv2.COLOR_RGBA2BGR)

    def _draw_camera_hud(self, canvas: skia.Canvas, fr: DresajFrame, total_sec: float) -> None:
        W, H = self.W, self.H
        u = H / 720.0

        # Thin camera viewfinder corner brackets
        m = 20.0 * u
        cl = 22.0 * u
        vp = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=1.6 * u, Color=skia.Color(65, 62, 56, 95))
        for cx0, cy0, sx, sy in [(m, m, 1, 1), (W - m, m, -1, 1), (m, H - m, 1, -1), (W - m, H - m, -1, -1)]:
            canvas.drawLine(cx0, cy0, cx0 + sx * cl, cy0, vp)
            canvas.drawLine(cx0, cy0, cx0, cy0 + sy * cl, vp)

        # Top-left pill: REC indicator + timer
        pill_l = skia.Rect.MakeLTRB(34 * u, 30 * u, 286 * u, 74 * u)
        canvas.drawRoundRect(pill_l, 10 * u, 10 * u, skia.Paint(AntiAlias=True, Color=skia.Color(28, 30, 34, 195)))

        blink_on = (int(fr.time_sec * 2.0) % 2) == 0
        dot_col = skia.Color(232, 62, 52, 255 if blink_on else 110)
        canvas.drawCircle(54 * u, 52 * u, 6.0 * u, skia.Paint(AntiAlias=True, Color=dot_col))

        mm, ss = divmod(fr.time_sec, 60.0)
        tmm, tss = divmod(total_sec, 60.0)
        rec_txt = f"REC  {int(mm):02d}:{ss:04.1f} / {int(tmm):02d}:{tss:04.1f}"
        font_rec = skia.Font(self.typeface_bold, 15.0 * u)
        canvas.drawString(rec_txt, 69 * u, 57.5 * u, font_rec, skia.Paint(AntiAlias=True, Color=skia.Color(246, 244, 238)))

        # Top-right badge: active trainer command (warm highlight when spoken)
        bg_col = (
            skia.Color(214, 98, 44, 232) if fr.is_new_cmd_flash else skia.Color(34, 38, 42, 195)
        )
        pill_r = skia.Rect.MakeLTRB(W - 318 * u, 30 * u, W - 34 * u, 76 * u)
        canvas.drawRoundRect(pill_r, 10 * u, 10 * u, skia.Paint(AntiAlias=True, Color=bg_col))

        font_sub = skia.Font(self.typeface_reg, 11.5 * u)
        font_cmd = skia.Font(self.typeface_bold, 17.5 * u)
        canvas.drawString(
            "Comanda dresorului:", W - 302 * u, 47.5 * u, font_sub,
            skia.Paint(AntiAlias=True, Color=skia.Color(235, 230, 220, 220)),
        )
        canvas.drawString(
            f"„{fr.label_ro}!”" if fr.command != "pe_loc" else "„PE LOC...”",
            W - 302 * u, 67.5 * u, font_cmd,
            skia.Paint(AntiAlias=True, Color=skia.Color(255, 252, 245)),
        )


def render_training_session(
    prompt: str,
    output_mp4: Path,
    scenario_json_out: Path,
    svg_path: Path = DEFAULT_SKIN_SVG,
    duration_override: float | None = None,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
    seed: int = 42,
    use_llm_api: bool = False,
) -> list[TrainingStep]:
    t0 = time.time()
    scenario = generate_training_scenario(
        prompt=prompt, total_sec=duration_override, seed=seed, use_llm_api=use_llm_api
    )
    total_sec = scenario[-1].end_sec

    scenario_json_out.parent.mkdir(parents=True, exist_ok=True)
    scenario_payload = {
        "prompt": prompt,
        "total_duration_sec": total_sec,
        "fps": fps,
        "seed": seed,
        "num_commands": len(scenario),
        "steps": [asdict(s) for s in scenario],
    }
    scenario_json_out.write_text(json.dumps(scenario_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[alf_dresaj] Scenario generated ({len(scenario)} commands, {total_sec:.1f}s) -> {scenario_json_out}")

    lib = build_motion_library(svg_path)
    frames = synthesize_training_frames(scenario, lib, fps=fps)
    renderer = DresajVideoRenderer(lib.rig, width=width, height=height)

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{renderer.W}x{renderer.H}", "-r", f"{fps:.6f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(
        ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    assert proc.stdin is not None

    for i, fr in enumerate(frames):
        bgr = renderer.render_frame(fr, total_sec=total_sec)
        proc.stdin.write(bgr.tobytes())
        if (i + 1) % 600 == 0 or i + 1 == len(frames):
            el = time.time() - t0
            print(f"[alf_dresaj] Rendered {i + 1}/{len(frames)} frames ({(i + 1) / fps:.1f}s / {total_sec:.1f}s) in {el:.1f}s...")

    proc.stdin.close()
    stderr_b = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}):\n{stderr_b.decode('utf-8', errors='replace')}")

    print(f"[alf_dresaj] DONE in {time.time() - t0:.1f}s -> {output_mp4}")
    return scenario


DEFAULT_PROMPT = (
    "alf e la dresaj si stie sa faca urmatoarele exercitii - culcat sezi culcat pe loc la pas stop - "
    "in timp ce face aceste exercitii el este filmat - exercitiile sunt in ordine aleatoare dar totusi "
    "cumva ca si cum un dresor ar cere acest lucru - iar durata exercitiului este de 2 minute"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an obedience training video with Alf from a text prompt."
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Training session prompt")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/alf_dresaj_2min.mp4")
    parser.add_argument("--scenario-out", type=Path, default=REPO_ROOT / "outputs/alf_dresaj_scenariu.json")
    parser.add_argument("--svg", type=Path, default=DEFAULT_SKIN_SVG)
    parser.add_argument("--duration", type=float, default=None, help="Override duration in seconds")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-llm-api", action="store_true", help="Use GEMINI_API_KEY if set")
    args = parser.parse_args()

    render_training_session(
        prompt=args.prompt,
        output_mp4=args.output,
        scenario_json_out=args.scenario_out,
        svg_path=args.svg,
        duration_override=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height,
        seed=args.seed,
        use_llm_api=args.use_llm_api,
    )


if __name__ == "__main__":
    main()
