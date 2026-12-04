#!/usr/bin/env python3
"""
skinned_alf.py — Continuous 2D deformation (Linear Blend Skinning over unified curves + secondary
spring-damper physics) built from Alf's contour drawings (`alf-mers-1-contur.svg` or `alf-contur.svg`),
driven directly by live detected skeleton vectors (no rigid cut-out segments at joints and no
`arccos` trigonometric distortions).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import skia
from scipy.ndimage import gaussian_filter1d

from kinematics import _apply_stance_foot_lock, _unswap_limb_pair_viterbi

SVG_NS = "{http://www.w3.org/2000/svg}"
PIPELINE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PIPELINE_DIR / "assets"
DEFAULT_SKIN_SVG = (
    ASSETS_DIR / "alf-clean-contur.svg"
    if (ASSETS_DIR / "alf-clean-contur.svg").exists()
    else ASSETS_DIR / "alf-mers-1-contur.svg"
)


# ---------------------------------------------------------------------------
# 1. SVG path -> skia.Path parser and dense sampling for smooth deformation
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[MmLlQqCcZz]|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def svg_d_to_skia_path(d: str) -> skia.Path:
    tokens = _TOKEN_RE.findall(d)
    path = skia.Path()
    i = 0
    n = len(tokens)
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0

    while i < n:
        tok = tokens[i]
        if tok[0].isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                path.close()
                cx, cy = sx, sy
                continue

        if cmd == "M":
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            sx, sy = cx, cy
            path.moveTo(cx, cy)
            i += 2
            cmd = "L"
        elif cmd == "m":
            cx += float(tokens[i])
            cy += float(tokens[i + 1])
            sx, sy = cx, cy
            path.moveTo(cx, cy)
            i += 2
            cmd = "l"
        elif cmd == "L":
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            path.lineTo(cx, cy)
            i += 2
        elif cmd == "l":
            cx += float(tokens[i])
            cy += float(tokens[i + 1])
            path.lineTo(cx, cy)
            i += 2
        elif cmd == "Q":
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            cx, cy = float(tokens[i + 2]), float(tokens[i + 3])
            path.quadTo(x1, y1, cx, cy)
            i += 4
        elif cmd == "q":
            x1, y1 = cx + float(tokens[i]), cy + float(tokens[i + 1])
            cx, cy = cx + float(tokens[i + 2]), cy + float(tokens[i + 3])
            path.quadTo(x1, y1, cx, cy)
            i += 4
        elif cmd == "C":
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
            cx, cy = float(tokens[i + 4]), float(tokens[i + 5])
            path.cubicTo(x1, y1, x2, y2, cx, cy)
            i += 6
        elif cmd == "c":
            x1, y1 = cx + float(tokens[i]), cy + float(tokens[i + 1])
            x2, y2 = cx + float(tokens[i + 2]), cy + float(tokens[i + 3])
            cx, cy = cx + float(tokens[i + 4]), cy + float(tokens[i + 5])
            path.cubicTo(x1, y1, x2, y2, cx, cy)
            i += 6
        else:
            i += 1
    return path


def union_skia_paths(paths: list[skia.Path]) -> skia.Path:
    acc = paths[0]
    for p in paths[1:]:
        res = skia.Op(acc, p, skia.PathOp.kUnion_PathOp)
        if res is not None and not res.isEmpty():
            acc = res
    return acc


@dataclass
class SampledContour:
    points: np.ndarray  # (M, 2) in rest SVG coordinates
    closed: bool
    weights: np.ndarray  # (M, B) LBS weights across the 24 bones
    local_alpha: np.ndarray  # (M, B) axial projection onto each rest bone
    local_beta: np.ndarray  # (M, B) perpendicular distance from each rest bone
    rest_bone_u: np.ndarray | None = None  # (B, 2) unit rest bone directions (for anti-pinch DQS)
    ground_y_limit: float | None = None  # soft ground-contact ceiling (prevents sinking when sitting)
    stroke_width_mul: float = 1.0
    stroke_hex: str = "#262320"
    fill_hex: str | None = None
    open_seam_mask: np.ndarray | None = None  # True on vertices where the stroke is drawn


def sample_skia_path(path: skia.Path, step_svg: float = 3.8) -> list[tuple[np.ndarray, bool]]:
    """Samples each sub-contour of a `skia.Path` at a uniform `step_svg` interval."""
    meas = skia.PathMeasure(path, False)
    contours: list[tuple[np.ndarray, bool]] = []
    while True:
        length = float(meas.getLength())
        closed = bool(meas.isClosed())
        if length > 1.0:
            n_pts = max(8, int(math.ceil(length / step_svg)))
            s_vals = np.linspace(0.0, length, n_pts, endpoint=not closed)
            pts = np.array(
                [[p.x(), p.y()] for p in (meas.getPosTan(float(s))[0] for s in s_vals)],
                dtype=np.float64,
            )
            contours.append((pts, closed))
        if not meas.nextContour():
            break
    return contours


# ---------------------------------------------------------------------------
# 2. Bone geometry and smooth weight computation (Linear Blend Skinning)
# ---------------------------------------------------------------------------


def _point_to_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    l2 = float(np.dot(ab, ab))
    if l2 < 1e-6:
        return np.linalg.norm(pts - a[None, :], axis=1)
    t = np.clip(((pts - a[None, :]) @ ab) / l2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def bind_contour_to_bones(
    pts: np.ndarray,
    rest_bones: list[tuple[np.ndarray, np.ndarray]],
    falloff_sigma: float = 24.0,
    power: float = 1.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes local coordinates (axial alpha, perpendicular beta) and smooth LBS weights
    for each contour point relative to the bones allowed for that layer.
    """
    m = len(pts)
    nb = len(rest_bones)
    weights = np.zeros((m, nb), dtype=np.float64)
    alphas = np.zeros((m, nb), dtype=np.float64)
    betas = np.zeros((m, nb), dtype=np.float64)

    for b_idx, (a0, b0) in enumerate(rest_bones):
        v = b0 - a0
        L = max(float(np.linalg.norm(v)), 1e-4)
        u = v / L
        n = np.array([-u[1], u[0]], dtype=np.float64)
        rel = pts - a0[None, :]
        alphas[:, b_idx] = (rel @ u) / L
        betas[:, b_idx] = rel @ n

        d = _point_to_segment_dist(pts, a0, b0)
        weights[:, b_idx] = 1.0 / np.power(d * d + falloff_sigma * falloff_sigma, power * 0.5)

    # Keep only the top-3 closest bones per vertex for clean curvature
    if nb > 3:
        part = np.argsort(weights, axis=1)[:, :-3]
        np.put_along_axis(weights, part, 0.0, axis=1)

    w_sum = np.sum(weights, axis=1, keepdims=True)
    weights /= np.maximum(w_sum, 1e-8)
    return weights, alphas, betas


def _soft_ground_clamp(y: np.ndarray, y_max: float, cushion: float = 10.0) -> np.ndarray:
    """
    Softly cushions fur/paw contact against the `y_max` ground plane so that when sitting,
    the thigh fur and seat rest naturally on the floor without dipping below the line.
    """
    excess = y - (y_max - cushion)
    out = y.copy()
    mask = excess > 0.0
    if np.any(mask):
        # Smooth C1 transition asymptotic to y_max + 1.5
        out[mask] = (y_max - cushion) + (cushion + 1.5) * (1.0 - np.exp(-excess[mask] / (cushion + 1.5)))
    return out


def deform_contour(
    contour: SampledContour,
    live_bones: list[tuple[np.ndarray, np.ndarray]],
    rest_lengths: np.ndarray,
) -> np.ndarray:
    """
    Deforms all contour points with 2D Dual-Quaternion compensation (anti-pinch on the
    rotation phasor `gamma`), preserving full limb thickness even under 145° bends in sit/down.
    """
    m = len(contour.points)
    nb = len(live_bones)
    u1_all = np.zeros((nb, 2), dtype=np.float64)
    a1_all = np.zeros((nb, 2), dtype=np.float64)
    L1_all = np.zeros(nb, dtype=np.float64)

    for b_idx, (a1, b1) in enumerate(live_bones):
        a1_all[b_idx] = a1
        v = b1 - a1
        L1 = max(float(np.linalg.norm(v)), 1e-4)
        L1_all[b_idx] = L1
        u1_all[b_idx] = v / L1

    # Rotation phasor (cos dtheta, sin dtheta) relative to rest bones -> detects LBS joint collapse
    inv_gamma = np.ones(m, dtype=np.float64)
    if contour.rest_bone_u is not None:
        u0_all = contour.rest_bone_u
        cos_dt = np.sum(u0_all * u1_all, axis=1)
        sin_dt = u0_all[:, 0] * u1_all[:, 1] - u0_all[:, 1] * u1_all[:, 0]
        zx = contour.weights @ cos_dt
        zy = contour.weights @ sin_dt
        gamma = np.hypot(zx, zy)
        inv_gamma = np.clip(1.0 / np.maximum(gamma, 0.70), 1.0, 1.42)

    out = np.zeros((m, 2), dtype=np.float64)
    for b_idx in range(nb):
        w = contour.weights[:, b_idx]
        if np.max(w) < 1e-4:
            continue
        u1 = u1_all[b_idx]
        n1 = np.array([-u1[1], u1[0]], dtype=np.float64)
        L1 = L1_all[b_idx]

        # Never thin out limbs when a segment stretches (`s_perp >= 1.0`)
        stretch = L1 / max(float(rest_lengths[b_idx]), 1e-4)
        s_perp = max(1.0, 1.0 / math.sqrt(float(np.clip(stretch, 0.86, 1.0))))

        pos_b = (
            a1_all[b_idx][None, :]
            + (contour.local_alpha[:, b_idx] * L1)[:, None] * u1[None, :]
            + (contour.local_beta[:, b_idx] * s_perp * inv_gamma)[:, None] * n1[None, :]
        )
        out += w[:, None] * pos_b

    if contour.ground_y_limit is not None:
        out[:, 1] = _soft_ground_clamp(out[:, 1], contour.ground_y_limit, cushion=9.0)

    return out


# ---------------------------------------------------------------------------
# 3. Skinned character construction from Alf's contour SVG (24 bones)
# ---------------------------------------------------------------------------

# The 24 bones of the Skinned rig (including independent phalanges/paws for flat ground contact):
#  0: spine_rear (tail -> spine_mid)
#  1: spine_front (spine_mid -> neck)
#  2: chest_ruff (neck -> brisket_tip — with spring physics)
#  3: neck (neck -> head)
#  4: head (head -> nose)
#  5: ear_far (ear_far_base -> ear_far_tip — with spring physics)
#  6: ear_near (ear_near_base -> ear_near_tip — with spring physics)
#  7: tail (tail_base -> tail_curl_top — with spring physics)
#  8,  9, 10, 11: fore_near (shoulder->elbow, elbow->carpus, carpus->paw_ankle, paw_ankle->paw_toe)
# 12, 13, 14, 15: fore_far  (shoulder->elbow, elbow->carpus, carpus->paw_ankle, paw_ankle->paw_toe)
# 16, 17, 18, 19: hind_near (hip->stifle, stifle->hock, hock->paw_ankle, paw_ankle->paw_toe)
# 20, 21, 22, 23: hind_far  (hip->stifle, stifle->hock, hock->paw_ankle, paw_ankle->paw_toe)


@dataclass
class LimbRestSpec:
    bone_ids: tuple[int, int, int, int]
    target_seg_lengths: tuple[float, float, float]  # target standing lengths for (upper, mid, lower)
    sole_drop: float  # vertical distance from paw_ankle to the paw sole
    paw_toe_len: float  # length of the paw bone (paw_ankle -> paw_toe)
    rest_toe_deg: float  # resting toe angle on the ground when standing (degrees, ~18..26°)


@dataclass
class SkinnedAlfRig:
    svg_path: Path
    rest_bones: list[tuple[np.ndarray, np.ndarray]]
    rest_lengths: np.ndarray
    rest_spine_len: float
    char_height_svg: float
    ground_near_y: float
    ground_far_y: float
    body_center_x: float
    limb_specs: dict[str, LimbRestSpec]
    far_hind_contours: list[SampledContour]
    far_fore_contours: list[SampledContour]
    body_head_tail_contours: list[SampledContour]
    body_detail_contours: list[SampledContour]
    near_hind_contours: list[SampledContour]
    near_fore_contours: list[SampledContour]


def build_skinned_alf_rig(svg_path: Path = DEFAULT_SKIN_SVG) -> SkinnedAlfRig:
    raw_xml = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(raw_xml)
    meta = json.loads(root.find(f"{SVG_NS}metadata").text)
    kps = {k: np.array(v["pivot"], dtype=np.float64) for k, v in meta["keypoints"].items()}

    def _collect_group_paths(gid: str, closed_only: bool = True) -> list[skia.Path]:
        g = root.find(f".//{SVG_NS}g[@id='{gid}']")
        assert g is not None
        res = []
        for p in g.iter(f"{SVG_NS}path"):
            d_str = p.attrib.get("d", "").strip()
            if closed_only and not d_str.endswith(("Z", "z")):
                continue
            res.append(svg_d_to_skia_path(d_str))
        return res

    def _direct_paths(el: ET.Element) -> list[tuple[skia.Path, dict[str, str]]]:
        out = []
        for ch in el:
            if ch.tag == f"{SVG_NS}path":
                out.append((svg_d_to_skia_path(ch.attrib["d"]), dict(ch.attrib)))
        return out

    is_clean_v2 = root.find(f".//{SVG_NS}g[@id='alf-clean-rig']") is not None

    if is_clean_v2:
        th_el = root.find(f".//{SVG_NS}path[@id='torso-head-silhouette']")
        assert th_el is not None
        th_path = svg_d_to_skia_path(th_el.attrib["d"])
        hb = th_path.computeTightBounds()
        nose_pt = np.array([float(hb.right()), 196.0], dtype=np.float64)

        ear_far_path = svg_d_to_skia_path(root.find(f".//{SVG_NS}path[@id='ear-far-silhouette']").attrib["d"])
        ear_f_b = ear_far_path.computeTightBounds()
        ear_f_tip = np.array([float(0.5 * (ear_f_b.left() + ear_f_b.right())), float(ear_f_b.top())])

        ear_near_path = svg_d_to_skia_path(root.find(f".//{SVG_NS}path[@id='ear-near-silhouette']").attrib["d"])
        ear_n_b = ear_near_path.computeTightBounds()
        ear_n_tip = np.array([float(0.5 * (ear_n_b.left() + ear_n_b.right())), float(ear_n_b.top())])

        tail_spiral_path = svg_d_to_skia_path(root.find(f".//{SVG_NS}path[@id='tail-spiral']").attrib["d"])
        tb = tail_spiral_path.computeTightBounds()
        tail_top = np.array([float(0.55 * tb.left() + 0.45 * tb.right()), float(tb.top() + 25.0)])
        brisket_tip = np.array([float(kps["neck"][0] + 15.0), 462.0])

        def _paw_geom_clean(path_id: str, piv: np.ndarray) -> tuple[np.ndarray, float, float, float]:
            sp = svg_d_to_skia_path(root.find(f".//{SVG_NS}path[@id='{path_id}']").attrib["d"])
            pts_all = sample_skia_path(sp, step_svg=3.0)[0][0]
            paw_pts = pts_all[pts_all[:, 1] >= piv[1] - 20.0]
            r_max = float(np.max(paw_pts[:, 0]))
            b_max = float(np.max(paw_pts[:, 1]))
            toe_pt = np.array([r_max - 3.0, b_max - 7.0], dtype=np.float64)
            if toe_pt[0] <= piv[0] + 8.0:
                toe_pt[0] = float(piv[0] + 24.0)
            sole_drop = max(16.0, b_max - float(piv[1]))
            v = toe_pt - piv
            toe_len = max(18.0, float(np.linalg.norm(v)))
            toe_deg = float(np.clip(math.degrees(math.atan2(float(v[1]), float(v[0]))), 14.0, 34.0))
            return toe_pt, sole_drop, toe_len, toe_deg

        fn_toe, fn_drop, fn_tlen, fn_tdeg = _paw_geom_clean("fore-near-silhouette", kps["fore-near-paw"])
        ff_toe, ff_drop, ff_tlen, ff_tdeg = _paw_geom_clean("fore-far-silhouette", kps["fore-far-paw"])
        hn_toe, hn_drop, hn_tlen, hn_tdeg = _paw_geom_clean("hind-near-silhouette", kps["hind-near-paw"])
        hf_toe, hf_drop, hf_tlen, hf_tdeg = _paw_geom_clean("hind-far-silhouette", kps["hind-far-paw"])
    else:
        head_g = root.find(f".//{SVG_NS}g[@id='head']")
        assert head_g is not None
        head_closed = [p for p, a in _direct_paths(head_g) if a["d"].strip().endswith(("Z", "z"))]
        hb = head_closed[0].computeTightBounds()
        nose_pt = np.array([float(hb.right()), float(0.50 * hb.top() + 0.50 * hb.bottom())])

        ear_f_b = _collect_group_paths("ear-far")[0].computeTightBounds()
        ear_f_tip = np.array([float(0.5 * (ear_f_b.left() + ear_f_b.right())), float(ear_f_b.top())])

        ear_n_b = _collect_group_paths("ear-near")[0].computeTightBounds()
        ear_n_tip = np.array([float(0.5 * (ear_n_b.left() + ear_n_b.right())), float(ear_n_b.top())])

        tail_paths_raw = [p for p, _ in _direct_paths(root.find(f".//{SVG_NS}g[@id='tail']"))]
        tb = tail_paths_raw[0].computeTightBounds()
        tail_top = np.array([float(0.55 * tb.left() + 0.45 * tb.right()), float(tb.top() + 25.0)])

        neck_g = root.find(f".//{SVG_NS}g[@id='neck']")
        nb_rect = _direct_paths(neck_g)[0][0].computeTightBounds()
        brisket_tip = np.array([float(kps["neck"][0] + 15.0), float(nb_rect.bottom())])

        def _paw_geom(gid: str, piv: np.ndarray) -> tuple[np.ndarray, float, float, float]:
            pb = _collect_group_paths(gid)[0].computeTightBounds()
            toe_pt = np.array([float(pb.right() - 3.0), float(pb.bottom() - 7.0)], dtype=np.float64)
            if toe_pt[0] <= piv[0] + 8.0:
                toe_pt[0] = float(piv[0] + 24.0)
            sole_drop = max(16.0, float(pb.bottom() - piv[1]))
            v = toe_pt - piv
            toe_len = max(18.0, float(np.linalg.norm(v)))
            toe_deg = float(np.clip(math.degrees(math.atan2(float(v[1]), float(v[0]))), 14.0, 34.0))
            return toe_pt, sole_drop, toe_len, toe_deg

        fn_toe, fn_drop, fn_tlen, fn_tdeg = _paw_geom("fore-near-paw", kps["fore-near-paw"])
        ff_toe, ff_drop, ff_tlen, ff_tdeg = _paw_geom("fore-far-paw", kps["fore-far-paw"])
        hn_toe, hn_drop, hn_tlen, hn_tdeg = _paw_geom("hind-near-paw", kps["hind-near-paw"])
        hf_toe, hf_drop, hf_tlen, hf_tdeg = _paw_geom("hind-far-paw", kps["hind-far-paw"])

    spine_mid = 0.50 * (kps["tail"] + kps["neck"])

    rest_bones: list[tuple[np.ndarray, np.ndarray]] = [
        (kps["tail"], spine_mid),                               # 0: spine_rear
        (spine_mid, kps["neck"]),                               # 1: spine_front
        (kps["neck"], brisket_tip),                             # 2: chest_ruff
        (kps["neck"], kps["head"]),                             # 3: neck
        (kps["head"], nose_pt),                                 # 4: head
        (kps["ear-far"], ear_f_tip),                            # 5: ear_far
        (kps["ear-near"], ear_n_tip),                           # 6: ear_near
        (kps["tail"], tail_top),                                # 7: tail
        # fore_near (8..11)
        (kps["fore-near-shoulder"], kps["fore-near-elbow"]),    # 8
        (kps["fore-near-elbow"], kps["fore-near-carpus"]),      # 9
        (kps["fore-near-carpus"], kps["fore-near-paw"]),        # 10
        (kps["fore-near-paw"], fn_toe),                         # 11
        # fore_far (12..15)
        (kps["fore-far-shoulder"], kps["fore-far-elbow"]),      # 12
        (kps["fore-far-elbow"], kps["fore-far-carpus"]),        # 13
        (kps["fore-far-carpus"], kps["fore-far-paw"]),          # 14
        (kps["fore-far-paw"], ff_toe),                          # 15
        # hind_near (16..19)
        (kps["hind-near-hip"], kps["hind-near-stifle"]),        # 16
        (kps["hind-near-stifle"], kps["hind-near-hock"]),       # 17
        (kps["hind-near-hock"], kps["hind-near-paw"]),          # 18
        (kps["hind-near-paw"], hn_toe),                         # 19
        # hind_far (20..23)
        (kps["hind-far-hip"], kps["hind-far-stifle"]),          # 20
        (kps["hind-far-stifle"], kps["hind-far-hock"]),         # 21
        (kps["hind-far-hock"], kps["hind-far-paw"]),            # 22
        (kps["hind-far-paw"], hf_toe),                          # 23
    ]
    rest_lengths = np.array(
        [max(float(np.linalg.norm(b - a)), 1e-4) for a, b in rest_bones], dtype=np.float64
    )

    # Near and far ground planes calibrated so all 4 paws plant firmly when standing,
    # preventing a raised limb in the source SVG from coming up short
    g_near_y = 0.5 * (float(kps["fore-near-paw"][1] + fn_drop) + float(kps["hind-near-paw"][1] + hn_drop))
    g_far_y = g_near_y - 34.0

    def _calibrated_3seg(root_y: float, g_y: float, drop: float, b_ids: tuple[int, int, int]) -> tuple[float, float, float]:
        raw = rest_lengths[list(b_ids)]
        raw_sum = float(np.sum(raw))
        # In a natural canine stand, the sum of the 3 angled segments is ~1.07x the vertical shoulder->ankle span
        needed_sum = max(120.0, (g_y - drop - root_y) * 1.07)
        scale = float(np.clip(needed_sum / max(raw_sum, 1.0), 0.90, 1.24))
        return (float(raw[0] * scale), float(raw[1] * scale), float(raw[2] * scale))

    limb_specs = {
        "fore_near": LimbRestSpec(
            (8, 9, 10, 11),
            _calibrated_3seg(float(kps["fore-near-shoulder"][1]), g_near_y, fn_drop, (8, 9, 10)),
            fn_drop,
            fn_tlen,
            fn_tdeg,
        ),
        "fore_far": LimbRestSpec(
            (12, 13, 14, 15),
            _calibrated_3seg(float(kps["fore-far-shoulder"][1]), g_far_y, ff_drop, (12, 13, 14)),
            ff_drop,
            ff_tlen,
            ff_tdeg,
        ),
        "hind_near": LimbRestSpec(
            (16, 17, 18, 19),
            _calibrated_3seg(float(kps["hind-near-hip"][1]), g_near_y, hn_drop, (16, 17, 18)),
            hn_drop,
            hn_tlen,
            hn_tdeg,
        ),
        "hind_far": LimbRestSpec(
            (20, 21, 22, 23),
            _calibrated_3seg(float(kps["hind-far-hip"][1]), g_far_y, hf_drop, (20, 21, 22)),
            hf_drop,
            hf_tlen,
            hf_tdeg,
        ),
    }

    rest_bone_u = np.array(
        [(b - a) / max(float(np.linalg.norm(b - a)), 1e-4) for a, b in rest_bones],
        dtype=np.float64,
    )

    def _make_skinned_layer(
        sk_path: skia.Path,
        bone_ids: list[int],
        sigma: float,
        fill_hex: str | None,
        ground_y_lim: float | None,
        stroke_hex: str = "#262320",
        sw_mul: float = 1.0,
        open_top_circle: tuple[np.ndarray, float] | None = None,
    ) -> list[SampledContour]:
        sub_bones = [rest_bones[idx] for idx in bone_ids]
        res_contours: list[SampledContour] = []
        for pts, closed in sample_skia_path(sk_path, step_svg=3.8):
            w_sub, a_sub, b_sub = bind_contour_to_bones(pts, sub_bones, falloff_sigma=sigma)
            M = len(pts)
            W_full = np.zeros((M, len(rest_bones)), dtype=np.float64)
            A_full = np.zeros((M, len(rest_bones)), dtype=np.float64)
            B_full = np.zeros((M, len(rest_bones)), dtype=np.float64)
            for local_j, global_j in enumerate(bone_ids):
                W_full[:, global_j] = w_sub[:, local_j]
                A_full[:, global_j] = a_sub[:, local_j]
                B_full[:, global_j] = b_sub[:, local_j]

            seam_mask = None
            if open_top_circle is not None:
                c_pt, c_rad = open_top_circle
                seam_mask = np.linalg.norm(pts - c_pt[None, :], axis=1) > c_rad

            res_contours.append(
                SampledContour(
                    points=pts,
                    closed=closed,
                    weights=W_full,
                    local_alpha=A_full,
                    local_beta=B_full,
                    rest_bone_u=rest_bone_u,
                    ground_y_limit=ground_y_lim,
                    stroke_width_mul=sw_mul,
                    stroke_hex=stroke_hex,
                    fill_hex=fill_hex,
                    open_seam_mask=seam_mask,
                )
            )
        return res_contours

    if is_clean_v2:
        def _path_by_id(pid: str) -> skia.Path:
            el = root.find(f".//{SVG_NS}path[@id='{pid}']")
            assert el is not None, f"Missing #{pid}"
            return svg_d_to_skia_path(el.attrib["d"])

        far_hind_c = _make_skinned_layer(
            _path_by_id("hind-far-silhouette"),
            [20, 21, 22, 23],
            sigma=20.0,
            fill_hex="#F9F6EE",
            ground_y_lim=g_far_y,
            stroke_hex="#262320",
            sw_mul=1.04,
        )
        far_fore_c = _make_skinned_layer(
            _path_by_id("fore-far-silhouette"),
            [12, 13, 14, 15],
            sigma=20.0,
            fill_hex="#F9F6EE",
            ground_y_lim=g_far_y,
            stroke_hex="#262320",
            sw_mul=1.04,
        )
        far_fore_c.extend(
            _make_skinned_layer(
                _path_by_id("ear-far-silhouette"),
                [5, 4],
                sigma=16.0,
                fill_hex="#F9F6EE",
                ground_y_lim=None,
                stroke_hex="#262320",
                sw_mul=1.0,
            )
        )

        # Torso-Head (open at the croup) -> then Tail (opaque mask over the backline + open spiral)
        body_head_tail_c: list[SampledContour] = []
        torso_c_list = _make_skinned_layer(
            _path_by_id("torso-head-silhouette"),
            [0, 1, 2, 3, 4],
            sigma=46.0,
            fill_hex="#F9F6EE",
            ground_y_lim=g_near_y - 2.0,
            stroke_hex="#262320",
            sw_mul=1.05,
        )
        for tc in torso_c_list:
            # Prevent the head bone (4) from pulling chest fur below y=272 (avoids throat creases)
            below_throat = np.clip((tc.points[:, 1] - 266.0) / 32.0, 0.0, 1.0)
            tc.weights[:, 4] *= 1.0 - below_throat
            w_s = np.sum(tc.weights, axis=1, keepdims=True)
            tc.weights /= np.maximum(w_s, 1e-8)

            hide_rear = (tc.points[:, 0] < 254.0) & (tc.points[:, 1] > 165.0)
            tc.open_seam_mask = ~hide_rear
        body_head_tail_c.extend(torso_c_list)

        body_head_tail_c.extend(
            _make_skinned_layer(
                _path_by_id("tail-fill"),
                [7, 0],
                sigma=26.0,
                fill_hex="#F9F6EE",
                ground_y_lim=None,
                stroke_hex="#262320",
                sw_mul=0.0,
            )
        )
        body_head_tail_c.extend(
            _make_skinned_layer(
                _path_by_id("tail-spiral"),
                [7, 0],
                sigma=24.0,
                fill_hex=None,
                ground_y_lim=None,
                stroke_hex="#262320",
                sw_mul=1.02,
            )
        )

        # Expressive facial details and near ear
        detail_contours = []
        detail_contours.extend(
            _make_skinned_layer(_path_by_id("nose-tip"), [4], sigma=18.0, fill_hex="#262320", ground_y_lim=None, stroke_hex="#262320", sw_mul=0.45)
        )
        if root.find(f".//{SVG_NS}path[@id='tongue-tip']") is not None:
            detail_contours.extend(
                _make_skinned_layer(_path_by_id("tongue-tip"), [4], sigma=18.0, fill_hex="#F9F6EE", ground_y_lim=None, stroke_hex="#262320", sw_mul=0.72)
            )
        if root.find(f".//{SVG_NS}path[@id='cheek-ruff']") is not None:
            detail_contours.extend(
                _make_skinned_layer(_path_by_id("cheek-ruff"), [3, 4], sigma=22.0, fill_hex=None, ground_y_lim=None, stroke_hex="#6E6A63", sw_mul=0.66)
            )
        if root.find(f".//{SVG_NS}path[@id='mouth-line']") is not None:
            detail_contours.extend(
                _make_skinned_layer(_path_by_id("mouth-line"), [4], sigma=18.0, fill_hex=None, ground_y_lim=None, stroke_hex="#262320", sw_mul=0.76)
            )
        detail_contours.extend(
            _make_skinned_layer(_path_by_id("eye-upper"), [4], sigma=18.0, fill_hex=None, ground_y_lim=None, stroke_hex="#262320", sw_mul=0.68)
        )
        detail_contours.extend(
            _make_skinned_layer(_path_by_id("eye-iris"), [4], sigma=18.0, fill_hex="#262320", ground_y_lim=None, stroke_hex="#262320", sw_mul=0.36)
        )
        if root.find(f".//{SVG_NS}path[@id='eye-glint']") is not None:
            detail_contours.extend(
                _make_skinned_layer(_path_by_id("eye-glint"), [4], sigma=18.0, fill_hex="#F9F6EE", ground_y_lim=None, stroke_hex="#F9F6EE", sw_mul=0.0)
            )
        detail_contours.extend(
            _make_skinned_layer(_path_by_id("ear-near-silhouette"), [6, 4], sigma=18.0, fill_hex="#F9F6EE", ground_y_lim=None, stroke_hex="#262320", sw_mul=0.98)
        )
        detail_contours.extend(
            _make_skinned_layer(_path_by_id("ear-near-inner"), [6, 4], sigma=18.0, fill_hex=None, ground_y_lim=None, stroke_hex="#6E6A63", sw_mul=0.62)
        )

        # Near hindlimb: smoothly anchored into the tail base at the top, with no internal line across the hip
        near_hind_c = _make_skinned_layer(
            _path_by_id("hind-near-silhouette"),
            [16, 17, 18, 19, 0],
            sigma=22.0,
            fill_hex="#F9F6EE",
            ground_y_lim=g_near_y,
            stroke_hex="#262320",
            sw_mul=1.05,
        )
        for hc in near_hind_c:
            # Firmly anchor the upper croup (`y < 310`) to the rear spine (`bone 0`)
            # so the back/tail line flows seamlessly into the thigh in every posture
            croup_w = np.clip((315.0 - hc.points[:, 1]) / 68.0, 0.0, 0.92)
            for bi in (16, 17, 18, 19):
                hc.weights[:, bi] *= 1.0 - croup_w
            hc.weights[:, 0] = 1.0 - np.sum(hc.weights[:, [16, 17, 18, 19]], axis=1)
            # Hide only the upper-front internal cap entering the abdomen, keeping the rear contour continuous
            hide_hip_cap = (hc.points[:, 0] > 164.0) & (hc.points[:, 1] < 402.0)
            hc.open_seam_mask = ~hide_hip_cap

        near_fore_c = _make_skinned_layer(
            _path_by_id("fore-near-silhouette"),
            [8, 9, 10, 11, 1],
            sigma=21.0,
            fill_hex="#F9F6EE",
            ground_y_lim=g_near_y,
            stroke_hex="#262320",
            sw_mul=1.05,
            open_top_circle=(kps["fore-near-shoulder"] + np.array([-4.0, -10.0]), 66.0),
        )
    else:
        # 1. Far limbs: fully unified (no internal ovals at joints)
        fh_union = union_skia_paths(_collect_group_paths("hind-far-hip"))
        far_hind_c = _make_skinned_layer(
            fh_union, [20, 21, 22, 23], sigma=20.0, fill_hex="#E8E1D0", ground_y_lim=g_far_y, stroke_hex="#6E6A63", sw_mul=0.92
        )

        ff_union = union_skia_paths(_collect_group_paths("fore-far-shoulder"))
        far_fore_c = _make_skinned_layer(
            ff_union, [12, 13, 14, 15], sigma=20.0, fill_hex="#E8E1D0", ground_y_lim=g_far_y, stroke_hex="#6E6A63", sw_mul=0.92
        )

        # 2. Unified central silhouette: torso + neck ruff + head + far ear + tail
        body_g = root.find(f".//{SVG_NS}g[@id='body']")
        trunk_path = _direct_paths(body_g)[0][0]
        neck_outer = _direct_paths(neck_g)[0][0]
        head_outer = head_closed[0]
        ear_far_outer = _collect_group_paths("ear-far")[0]
        tail_outer = tail_paths_raw[0]

        torso_union = union_skia_paths(
            [trunk_path, neck_outer, head_outer, ear_far_outer, tail_outer]
        )
        body_head_tail_c = _make_skinned_layer(
            torso_union,
            [0, 1, 2, 3, 4, 5, 7],
            sigma=34.0,
            fill_hex="#F9F6EE",
            ground_y_lim=g_near_y - 2.0,
            stroke_hex="#262320",
            sw_mul=1.05,
        )

        # Interior details (tail curl, eyes, mouth, tongue, nose, near ear)
        detail_contours = []
        for tp in tail_paths_raw[1:]:
            detail_contours.extend(
                _make_skinned_layer(tp, [7, 0], sigma=22.0, fill_hex=None, ground_y_lim=None, stroke_hex="#262320", sw_mul=0.82)
            )
        for np_path, _ in _direct_paths(neck_g)[1:]:
            detail_contours.extend(
                _make_skinned_layer(np_path, [2, 3, 1], sigma=26.0, fill_hex=None, ground_y_lim=g_near_y, stroke_hex="#5A554E", sw_mul=0.75)
            )
        for hp_path, _ in _direct_paths(head_g)[1:]:
            detail_contours.extend(
                _make_skinned_layer(hp_path, [4], sigma=20.0, fill_hex=None, ground_y_lim=None, stroke_hex="#262320", sw_mul=0.84)
            )
        ear_near_outer = _collect_group_paths("ear-near")[0]
        detail_contours.extend(
            _make_skinned_layer(
                ear_near_outer,
                [6, 4],
                sigma=18.0,
                fill_hex="#F9F6EE",
                ground_y_lim=None,
                stroke_hex="#262320",
                sw_mul=1.0,
                open_top_circle=(kps["ear-near"] + np.array([5.0, 12.0]), 22.0),
            )
        )

        # 3. Near limbs: each unified into a continuous fur envelope and open at the top
        hn_union = union_skia_paths(_collect_group_paths("hind-near-hip"))
        near_hind_c = _make_skinned_layer(
            hn_union,
            [16, 17, 18, 19, 0],
            sigma=22.0,
            fill_hex="#F9F6EE",
            ground_y_lim=g_near_y,
            stroke_hex="#262320",
            sw_mul=1.05,
            open_top_circle=(kps["hind-near-hip"] + np.array([10.0, -22.0]), 82.0),
        )

        fn_union = union_skia_paths(_collect_group_paths("fore-near-shoulder"))
        near_fore_c = _make_skinned_layer(
            fn_union,
            [8, 9, 10, 11, 1],
            sigma=21.0,
            fill_hex="#F9F6EE",
            ground_y_lim=g_near_y,
            stroke_hex="#262320",
            sw_mul=1.05,
            open_top_circle=(kps["fore-near-shoulder"] + np.array([-6.0, -14.0]), 66.0),
        )

    top_min_y = min(float(tb.top()), float(ear_f_b.top()), float(hb.top()))
    char_height_svg = g_near_y - top_min_y
    rest_spine_len = float(np.linalg.norm(kps["neck"] - kps["tail"])) * 1.10

    return SkinnedAlfRig(
        svg_path=svg_path,
        rest_bones=rest_bones,
        rest_lengths=rest_lengths,
        rest_spine_len=rest_spine_len,
        char_height_svg=char_height_svg,
        ground_near_y=g_near_y,
        ground_far_y=g_far_y,
        body_center_x=float(kps["body"][0]),
        limb_specs=limb_specs,
        far_hind_contours=far_hind_c,
        far_fore_contours=far_fore_c,
        body_head_tail_contours=body_head_tail_c,
        body_detail_contours=detail_contours,
        near_hind_contours=near_hind_c,
        near_fore_contours=near_fore_c,
    )


# ---------------------------------------------------------------------------
# 4. Direct live-skeleton solver (no arccos IK) + secondary spring physics
# ---------------------------------------------------------------------------


@dataclass
class SkinnedFrameState:
    frame_index: int
    time_sec: float
    valid: bool
    facing: float
    img_w: float
    img_h: float
    cam_cum_x: float
    panel_cx: float
    panel_scale: float
    live_bones: list[tuple[np.ndarray, np.ndarray]]
    paw_shadows: list[tuple[float, float, float]]  # (sole_svg_x, ground_svg_y, lift_svg)
    gated_keypoints: list[str]


def _sliding_percentile(arr: np.ndarray, q: float, half_win: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        out[i] = float(np.percentile(arr[lo:hi], q))
    return gaussian_filter1d(out, sigma=max(2.0, half_win * 0.35), mode="nearest")


def _simulate_spring_angles(
    driving_accel: np.ndarray,
    fps: float,
    omega_n: float = 15.5,
    zeta: float = 0.36,
    gain_deg: float = 0.40,
    max_deg: float = 9.0,
) -> np.ndarray:
    """Second-order damped harmonic oscillator for natural tail, ear, and fur bounce."""
    dt = 1.0 / max(fps, 10.0)
    n = len(driving_accel)
    theta = np.zeros(n, dtype=np.float64)
    vel = 0.0
    pos = 0.0
    for i in range(1, n):
        force = -float(driving_accel[i]) * gain_deg
        acc = force - (2.0 * zeta * omega_n) * vel - (omega_n * omega_n) * pos
        vel += acc * dt
        pos += vel * dt
        pos = float(np.clip(pos, -max_deg, max_deg))
        theta[i] = pos
    return theta


def _rot_vec(v: np.ndarray, deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], dtype=np.float64)


def solve_skinned_sequence(
    pose_data: dict[str, Any],
    rig: SkinnedAlfRig,
    smooth_sigma: float = 1.0,
) -> list[SkinnedFrameState]:
    names: list[str] = pose_data["keypoint_names"]
    k_idx = {n: i for i, n in enumerate(names)}
    frames = pose_data["frames"]
    n_frames = len(frames)
    n_kpts = len(names)
    img_w = float(pose_data["image_size"]["width"])
    img_h = float(pose_data["image_size"]["height"])
    fps = float(pose_data.get("fps") or 25.0)

    raw_xy = np.full((n_frames, n_kpts, 2), np.nan, dtype=np.float64)
    raw_sc = np.zeros((n_frames, n_kpts), dtype=np.float64)
    bbox_arr = np.full((n_frames, 4), np.nan, dtype=np.float64)
    valid_frame = np.zeros(n_frames, dtype=bool)
    cam_cum_x = np.zeros(n_frames, dtype=np.float64)

    for i, fr in enumerate(frames):
        cs = fr.get("camera_shift") or {}
        cam_cum_x[i] = float(cs.get("cum_x", 0.0))
        if fr.get("dog_bbox") and fr.get("keypoints"):
            valid_frame[i] = True
            b = fr["dog_bbox"]
            bbox_arr[i] = [b["x1"], b["y1"], b["x2"], b["y2"]]
            for nm, k in k_idx.items():
                kp = fr["keypoints"][nm]
                raw_xy[i, k, 0] = kp["x"]
                raw_xy[i, k, 1] = kp["y"]
                raw_sc[i, k] = kp["score"]

    idx_neck = k_idx["Neck"]
    idx_tail = k_idx["Root of tail"]

    anchor_xy = raw_xy[:, [idx_neck, idx_tail], :].copy()
    for c in range(2):
        for dim in range(2):
            s_arr = anchor_xy[:, c, dim]
            good = np.isfinite(s_arr)
            if not np.all(good):
                s_arr = np.interp(np.arange(n_frames), np.flatnonzero(good), s_arr[good])
            anchor_xy[:, c, dim] = gaussian_filter1d(s_arr, sigma=smooth_sigma, mode="nearest")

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

    L_trunk_med = float(
        np.median(np.linalg.norm(raw_xy[inside_mask, idx_neck] - raw_xy[inside_mask, idx_tail], axis=1))
    )

    raw_xy, raw_sc, _ = _unswap_limb_pair_viterbi(
        raw_xy,
        raw_sc,
        neck_ref,
        valid_frame,
        (k_idx["L_Shoulder"], k_idx["L_Elbow"], k_idx["L_F_Paw"]),
        (k_idx["R_Shoulder"], k_idx["R_Elbow"], k_idx["R_F_Paw"]),
        L_trunk_med,
    )
    raw_xy, raw_sc, _ = _unswap_limb_pair_viterbi(
        raw_xy,
        raw_sc,
        tail_ref,
        valid_frame,
        (k_idx["L_Hip"], k_idx["L_Knee"], k_idx["L_B_Paw"]),
        (k_idx["R_Hip"], k_idx["R_Knee"], k_idx["R_B_Paw"]),
        L_trunk_med,
    )

    idx_nose = k_idx["Nose"]
    nose_good = inside_mask & (raw_sc[:, idx_nose] > 0.72)
    med_head_reach = (
        float(np.median(np.linalg.norm(raw_xy[nose_good, idx_nose] - neck_ref[nose_good], axis=1)))
        if np.sum(nose_good) >= 5
        else 0.45 * L_trunk_med
    )

    paw_keys = {"L_F_Paw", "R_F_Paw", "L_B_Paw", "R_B_Paw"}
    head_keys = {"Nose", "L_Eye", "R_Eye"}
    distal_keys = paw_keys | {"L_Elbow", "R_Elbow", "L_Knee", "R_Knee"}

    gated_flags: list[list[str]] = [[] for _ in range(n_frames)]
    clean_xy = raw_xy.copy()

    for nm, k in k_idx.items():
        if nm in ("Neck", "Root of tail"):
            clean_xy[:, k, :] = neck_ref if nm == "Neck" else tail_ref
            continue
        is_hind_k = nm in {"L_Hip", "L_Knee", "L_B_Paw", "R_Hip", "R_Knee", "R_B_Paw"}
        body_anc = tail_ref if is_hind_k else neck_ref
        rel = raw_xy[:, k, :] - body_anc

        g_xy = raw_xy[:, k, :].copy()
        g_xy[:, 0] -= cam_cum_x

        c_floor = 0.42 if nm in paw_keys else (0.45 if nm in head_keys else 0.38)
        s_conf = 0.72 if nm in paw_keys else (0.70 if nm in distal_keys else 0.66)
        base_step = 0.115 * L_trunk_med

        trusted = np.zeros(n_frames, dtype=bool)
        last_g: np.ndarray | None = None
        last_i = 0

        for i in range(n_frames):
            if not valid_frame[i] or not np.all(np.isfinite(rel[i])):
                continue
            sc_v = float(raw_sc[i, k])
            bad = sc_v < c_floor
            if nm in head_keys and float(np.linalg.norm(raw_xy[i, k] - neck_ref[i])) > 1.32 * med_head_reach:
                bad = True
            if not bad and last_g is not None and sc_v < s_conf:
                dt_f = max(1, i - last_i)
                if float(np.linalg.norm(g_xy[i] - last_g)) > base_step + 0.025 * L_trunk_med * min(dt_f - 1, 8):
                    bad = True
            if bad:
                gated_flags[i].append(nm)
            else:
                trusted[i] = True
                last_g = g_xy[i].copy()
                last_i = i

        if np.sum(trusted) < 3:
            trusted = valid_frame & (raw_sc[:, k] >= np.nanpercentile(raw_sc[:, k], 35))
        g_idx = np.flatnonzero(trusted)
        rel_i = np.zeros_like(rel)
        for dim in range(2):
            rel_i[:, dim] = np.interp(np.arange(n_frames), g_idx, rel[g_idx, dim])
        w_trk = body_anc + rel_i
        for dim in range(2):
            clean_xy[:, k, dim] = gaussian_filter1d(w_trk[:, dim], sigma=smooth_sigma, mode="nearest")

    dx_med = float(np.median(clean_xy[:, idx_neck, 0] - clean_xy[:, idx_tail, 0]))
    default_facing = 1.0 if dx_med >= 0.0 else -1.0

    if default_facing > 0:
        near_f_k, near_b_k = k_idx["R_F_Paw"], k_idx["R_B_Paw"]
        far_f_k, far_b_k = k_idx["L_F_Paw"], k_idx["L_B_Paw"]
    else:
        near_f_k, near_b_k = k_idx["L_F_Paw"], k_idx["L_B_Paw"]
        far_f_k, far_b_k = k_idx["R_F_Paw"], k_idx["R_B_Paw"]

    half_w = max(8, int(round(0.65 * fps)))
    vid_ground_near = _sliding_percentile(
        np.maximum(clean_xy[:, near_f_k, 1], clean_xy[:, near_b_k, 1]), 86.0, half_w
    )
    vid_ground_far = _sliding_percentile(
        np.maximum(clean_xy[:, far_f_k, 1], clean_xy[:, far_b_k, 1]), 86.0, half_w
    )

    for pk, g_curve in [
        (near_f_k, vid_ground_near),
        (near_b_k, vid_ground_near),
        (far_f_k, vid_ground_far),
        (far_b_k, vid_ground_far),
    ]:
        g_med = float(np.median(g_curve))
        sh_p = clean_xy[:, pk, :].copy()
        sh_p[:, 1] = sh_p[:, 1] - g_curve + g_med
        lk_p, _ = _apply_stance_foot_lock(sh_p, cam_cum_x, g_med, L_trunk_med)
        lk_p[:, 1] = lk_p[:, 1] - g_med + g_curve
        clean_xy[:, pk, :] = lk_p

    obs_spine_len = np.linalg.norm(clean_xy[:, idx_neck] - clean_xy[:, idx_tail], axis=1)
    border_frames = (bbox_arr[:, 0] <= margin) | (bbox_arr[:, 2] >= img_w - margin)
    obs_spine_len[border_frames] = L_trunk_med
    smooth_vid_spine = gaussian_filter1d(obs_spine_len, sigma=max(4.0, 0.35 * fps), mode="nearest")
    smooth_vid_spine = np.clip(smooth_vid_spine, 0.72 * L_trunk_med, 1.45 * L_trunk_med)

    # Estimate sit flexion across the entire sequence to properly anchor the acetabulum (hip)
    dx_nt_all = np.maximum(25.0, np.abs(clean_xy[:, idx_neck, 0] - clean_xy[:, idx_tail, 0]))
    tilt_all = np.degrees(np.arctan2(clean_xy[:, idx_tail, 1] - clean_xy[:, idx_neck, 1], dx_nt_all))
    sit_flex_all = np.clip((tilt_all - 9.0) / 28.0, 0.0, 1.0)

    # Hip joint position in video (when sitting, the tail root drops to the floor while
    # the hip acetabulum stays slightly forward and upward on the tilted pelvis)
    hip_ref_all = clean_xy[:, idx_tail].copy()
    hip_ref_all[:, 0] += sit_flex_all * (0.08 * default_facing * smooth_vid_spine)
    hip_ref_all[:, 1] -= sit_flex_all * (0.22 * smooth_vid_spine)

    def _med_seg_ratio_pts(va_arr: np.ndarray, kb: str) -> float:
        va = va_arr[inside_mask]
        vb = clean_xy[inside_mask, k_idx[kb]]
        ratios = np.linalg.norm(vb - va, axis=1) / smooth_vid_spine[inside_mask]
        return max(0.08, float(np.median(ratios)))

    vid_ratios = {
        "R_f1": _med_seg_ratio_pts(clean_xy[:, idx_neck], "R_Shoulder"),
        "R_f2": _med_seg_ratio_pts(clean_xy[:, k_idx["R_Shoulder"]], "R_Elbow"),
        "R_f3": _med_seg_ratio_pts(clean_xy[:, k_idx["R_Elbow"]], "R_F_Paw"),
        "L_f1": _med_seg_ratio_pts(clean_xy[:, idx_neck], "L_Shoulder"),
        "L_f2": _med_seg_ratio_pts(clean_xy[:, k_idx["L_Shoulder"]], "L_Elbow"),
        "L_f3": _med_seg_ratio_pts(clean_xy[:, k_idx["L_Elbow"]], "L_F_Paw"),
        "R_h1": _med_seg_ratio_pts(hip_ref_all, "R_Hip"),
        "R_h2": _med_seg_ratio_pts(clean_xy[:, k_idx["R_Hip"]], "R_Knee"),
        "R_h3": _med_seg_ratio_pts(clean_xy[:, k_idx["R_Knee"]], "R_B_Paw"),
        "L_h1": _med_seg_ratio_pts(hip_ref_all, "L_Hip"),
        "L_h2": _med_seg_ratio_pts(clean_xy[:, k_idx["L_Hip"]], "L_Knee"),
        "L_h3": _med_seg_ratio_pts(clean_xy[:, k_idx["L_Knee"]], "L_B_Paw"),
    }

    # Secondary spring-damper physics for tail, chest ruff, and ears
    neck_rel_y = vid_ground_near - clean_xy[:, idx_neck, 1]
    tail_rel_y = vid_ground_near - clean_xy[:, idx_tail, 1]
    world_prog_x = (clean_xy[:, idx_neck, 0] - cam_cum_x) * default_facing

    acc_neck_y = np.gradient(np.gradient(neck_rel_y)) * (fps * fps) / max(L_trunk_med, 1.0)
    acc_tail_y = np.gradient(np.gradient(tail_rel_y)) * (fps * fps) / max(L_trunk_med, 1.0)
    acc_fwd_x = np.gradient(np.gradient(world_prog_x)) * (fps * fps) / max(L_trunk_med, 1.0)

    tail_spring_deg = _simulate_spring_angles(
        acc_tail_y + 0.55 * acc_fwd_x, fps, omega_n=14.0, zeta=0.32, gain_deg=0.45, max_deg=9.5
    )
    ruff_spring_deg = _simulate_spring_angles(
        acc_neck_y + 0.40 * acc_fwd_x, fps, omega_n=17.0, zeta=0.38, gain_deg=0.35, max_deg=6.5
    )
    ear_spring_deg = _simulate_spring_angles(
        acc_neck_y - 0.35 * acc_fwd_x, fps, omega_n=19.0, zeta=0.34, gain_deg=0.38, max_deg=7.5
    )

    # Comfortably frame Alf's full silhouette (including tail tip and ears) inside the panel
    raw_panel_scale = L_trunk_med / rig.rest_spine_len
    max_comfortable_scale = (0.75 * img_h) / max(rig.char_height_svg, 400.0)
    panel_scale = min(raw_panel_scale, max_comfortable_scale)

    is_tracking_camera = abs(float(cam_cum_x[-1] - cam_cum_x[0])) > 0.65 * img_w
    panel_cam_scroll = np.zeros(n_frames, dtype=np.float64)
    scale_ratio_vis = panel_scale / max(raw_panel_scale, 1e-5)
    for i in range(1, n_frames):
        dx_c = cam_cum_x[i] - cam_cum_x[i - 1]
        panel_cam_scroll[i] = panel_cam_scroll[i - 1] + dx_c * (L_trunk_med / smooth_vid_spine[i]) * scale_ratio_vis

    r_tail0, _ = rig.rest_bones[0]
    _, r_neck0 = rig.rest_bones[1]
    r_sp_vec = r_neck0 - r_tail0
    r_sp_len = float(np.linalg.norm(r_sp_vec))
    r_sp_u = r_sp_vec / r_sp_len
    r_sp_n = np.array([-r_sp_u[1], r_sp_u[0]], dtype=np.float64)

    def _encode_rel(pt: np.ndarray) -> tuple[float, float]:
        d = pt - r_tail0
        return float(np.dot(d, r_sp_u) / r_sp_len), float(np.dot(d, r_sp_n))

    rel_fn_sh = _encode_rel(rig.rest_bones[8][0])
    rel_ff_sh = _encode_rel(rig.rest_bones[12][0])
    rel_hn_hp = _encode_rel(rig.rest_bones[16][0])
    rel_hf_hp = _encode_rel(rig.rest_bones[20][0])

    rest_ruff_vec = rig.rest_bones[2][1] - rig.rest_bones[2][0]
    rest_tail_vec = rig.rest_bones[7][1] - rig.rest_bones[7][0]
    rest_ear_f_offset = rig.rest_bones[5][0] - rig.rest_bones[4][0]
    rest_ear_f_vec = rig.rest_bones[5][1] - rig.rest_bones[5][0]
    rest_ear_n_offset = rig.rest_bones[6][0] - rig.rest_bones[4][0]
    rest_ear_n_vec = rig.rest_bones[6][1] - rig.rest_bones[6][0]
    rest_head_vec = rig.rest_bones[4][1] - rig.rest_bones[4][0]
    rest_head_deg = math.degrees(math.atan2(float(rest_head_vec[1]), float(rest_head_vec[0])))

    states: list[SkinnedFrameState] = []

    for i in range(n_frames):
        t_sec = float(frames[i]["time_sec"])
        if not valid_frame[i]:
            states.append(
                SkinnedFrameState(
                    frame_index=i,
                    time_sec=t_sec,
                    valid=False,
                    facing=default_facing,
                    img_w=img_w,
                    img_h=img_h,
                    cam_cum_x=float(panel_cam_scroll[i]),
                    panel_cx=0.5 * img_w,
                    panel_scale=panel_scale,
                    live_bones=rig.rest_bones,
                    paw_shadows=[],
                    gated_keypoints=gated_flags[i],
                )
            )
            continue

        cur_vid_sp = float(smooth_vid_spine[i])
        neck_v = clean_xy[i, idx_neck].copy()
        tail_v = clean_xy[i, idx_tail].copy()

        if border_frames[i]:
            sp_d = tail_v - neck_v
            sp_n = float(np.linalg.norm(sp_d))
            sp_u = sp_d / sp_n if sp_n > 1e-3 else np.array([-default_facing, 0.0])
            tail_v = neck_v + sp_u * cur_vid_sp

        dx_nt = float(neck_v[0] - tail_v[0])
        facing = 1.0 if (abs(dx_nt) > 15.0 and dx_nt > 0) else (-1.0 if abs(dx_nt) > 15.0 else default_facing)

        obs_sp_vec_can = np.array(
            [(neck_v[0] - tail_v[0]) * facing, neck_v[1] - tail_v[1]], dtype=np.float64
        )
        obs_sp_norm = max(float(np.linalg.norm(obs_sp_vec_can)), 1e-3)
        sp_dir = obs_sp_vec_can / obs_sp_norm
        sp_stretch = float(np.clip(obs_sp_norm / cur_vid_sp, 0.86, 1.12))
        live_sp_len = r_sp_len * sp_stretch

        sit_flexion = float(sit_flex_all[i])

        s_to_svg = rig.rest_spine_len / cur_vid_sp
        vid_neck_h = (vid_ground_near[i] - neck_v[1]) * s_to_svg
        rest_svg_neck_h = rig.ground_near_y - float(r_neck0[1])
        live_neck_y = rig.ground_near_y - (
            (1.0 - sit_flexion) * (0.45 * rest_svg_neck_h + 0.55 * min(vid_neck_h, 1.10 * rest_svg_neck_h))
            + sit_flexion * (0.90 * rest_svg_neck_h)
        )
        live_neck = np.array([float(r_neck0[0]), float(live_neck_y)], dtype=np.float64)
        live_tail = live_neck - sp_dir * live_sp_len

        # When sitting, the dorsal tail base (`live_tail`) lowers until the seat fur (~185 units below it)
        # rests directly on `ground_near_y`
        max_tail_y = rig.ground_near_y - 185.0
        if live_tail[1] > max_tail_y:
            live_tail[1] = max_tail_y
            sp_re = live_neck - live_tail
            sp_dir = sp_re / max(float(np.linalg.norm(sp_re)), 1e-4)
            live_sp_len = float(np.linalg.norm(sp_re))

        live_sp_n = np.array([-sp_dir[1], sp_dir[0]], dtype=np.float64)
        arch_up = -live_sp_n * ((0.095 * sit_flexion - 0.010 * (1.0 - sit_flexion)) * r_sp_len)
        live_spine_mid = 0.50 * (live_tail + live_neck) + arch_up

        def _decode_rel(a_rel: float, b_rel: float) -> np.ndarray:
            base = (
                (1.0 - a_rel) ** 2 * live_tail
                + 2.0 * (1.0 - a_rel) * a_rel * live_spine_mid
                + (a_rel**2) * live_neck
            )
            return base + b_rel * live_sp_n

        def _map_live_limb(
            base_root_svg: np.ndarray,
            body_ref_vid: np.ndarray,
            k_up: str,
            k_mid: str,
            k_paw: str,
            ratio_keys: tuple[str, str, str],
            spec: LimbRestSpec,
            g_vid_y: float,
            g_svg_y: float,
            is_hind: bool,
        ) -> tuple[
            tuple[np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray],
            tuple[float, float, float],
        ]:
            p_up_v = clean_xy[i, k_idx[k_up]]
            p_mid_v = clean_xy[i, k_idx[k_mid]]
            p_paw_v = clean_xy[i, k_idx[k_paw]]

            def _seg_vec_svg(va: np.ndarray, vb: np.ndarray, r_key: str, target_len: float) -> np.ndarray:
                dv = np.array([(vb[0] - va[0]) * facing, vb[1] - va[1]], dtype=np.float64)
                dn = max(float(np.linalg.norm(dv)), 1e-4)
                u_dir = dv / dn
                obs_ratio = dn / cur_vid_sp
                stretch = float(np.clip(obs_ratio / vid_ratios[r_key], 0.78, 1.18))
                return u_dir * (target_len * stretch)

            v1 = _seg_vec_svg(body_ref_vid, p_up_v, ratio_keys[0], spec.target_seg_lengths[0])
            v2 = _seg_vec_svg(p_up_v, p_mid_v, ratio_keys[1], spec.target_seg_lengths[1])
            v3 = _seg_vec_svg(p_mid_v, p_paw_v, ratio_keys[2], spec.target_seg_lengths[2])

            # When sitting, the femur points forward and slightly downward (+18°..+45°), never upward
            if is_hind and sit_flexion > 0.25 and v1[1] < 0.16 * spec.target_seg_lengths[0]:
                v1[1] = 0.16 * spec.target_seg_lengths[0]
                v1[0] = max(v1[0], 0.72 * spec.target_seg_lengths[0])
                v1 = v1 / np.linalg.norm(v1) * spec.target_seg_lengths[0]

            # Organic shoulder/hip slide (scapula & pelvis slide)
            slide = np.array(
                [0.18 * v1[0], 0.08 * (v1[1] - spec.target_seg_lengths[0])], dtype=np.float64
            )
            slide = np.clip(slide, -0.075 * r_sp_len, 0.075 * r_sp_len)
            r0 = base_root_svg + slide

            j1 = r0 + v1
            j2 = j1 + v2
            j3 = j2 + v3

            lift_svg = float(np.clip((g_vid_y - p_paw_v[1]) * s_to_svg, 0.0, 0.38 * rig.rest_spine_len))
            desired_ankle_y = (g_svg_y - spec.sole_drop) - lift_svg

            dy_corr = desired_ankle_y - float(j3[1])
            j1[1] += 0.22 * dy_corr
            j2[1] += 0.62 * dy_corr
            j3[1] = desired_ankle_y

            j1[1] = min(float(j1[1]), g_svg_y - spec.sole_drop - 14.0)
            j2[1] = min(float(j2[1]), g_svg_y - 0.55 * spec.sole_drop)

            # Bone 4 (paw / toes): plants flat on the ground in stance/sit and relaxes naturally in swing
            stance_w = float(np.clip(1.0 - lift_svg / 42.0, 0.0, 1.0))
            lower_deg = math.degrees(math.atan2(float(j3[1] - j2[1]), float(j3[0] - j2[0])))
            swing_toe_deg = float(np.clip(0.55 * lower_deg + 16.0, 28.0, 62.0))
            live_toe_deg = stance_w * spec.rest_toe_deg + (1.0 - stance_w) * swing_toe_deg
            rad_t = math.radians(live_toe_deg)
            j4 = j3 + np.array([math.cos(rad_t), math.sin(rad_t)], dtype=np.float64) * spec.paw_toe_len

            sole_center_x = float(0.45 * j3[0] + 0.55 * j4[0])
            return (r0, j1), (j1, j2), (j2, j3), (j3, j4), (sole_center_x, g_svg_y, lift_svg)

        if facing > 0:
            fn_cfg = ("R_Shoulder", "R_Elbow", "R_F_Paw", ("R_f1", "R_f2", "R_f3"))
            ff_cfg = ("L_Shoulder", "L_Elbow", "L_F_Paw", ("L_f1", "L_f2", "L_f3"))
            hn_cfg = ("R_Hip", "R_Knee", "R_B_Paw", ("R_h1", "R_h2", "R_h3"))
            hf_cfg = ("L_Hip", "L_Knee", "L_B_Paw", ("L_h1", "L_h2", "L_h3"))
        else:
            fn_cfg = ("L_Shoulder", "L_Elbow", "R_F_Paw" if False else "L_F_Paw", ("L_f1", "L_f2", "L_f3"))
            ff_cfg = ("R_Shoulder", "R_Elbow", "R_F_Paw", ("R_f1", "R_f2", "R_f3"))
            hn_cfg = ("L_Hip", "L_Knee", "L_B_Paw", ("L_h1", "L_h2", "L_h3"))
            hf_cfg = ("R_Hip", "R_Knee", "R_B_Paw", ("R_h1", "R_h2", "R_h3"))

        hip_v_i = hip_ref_all[i]

        b8, b9, b10, b11, sh_fn = _map_live_limb(
            _decode_rel(*rel_fn_sh), neck_v, *fn_cfg[:3], fn_cfg[3], rig.limb_specs["fore_near"], vid_ground_near[i], rig.ground_near_y, False
        )
        b12, b13, b14, b15, sh_ff = _map_live_limb(
            _decode_rel(*rel_ff_sh), neck_v, *ff_cfg[:3], ff_cfg[3], rig.limb_specs["fore_far"], vid_ground_far[i], rig.ground_far_y, False
        )
        b16, b17, b18, b19, sh_hn = _map_live_limb(
            _decode_rel(*rel_hn_hp), hip_v_i, *hn_cfg[:3], hn_cfg[3], rig.limb_specs["hind_near"], vid_ground_near[i], rig.ground_near_y, True
        )
        b20, b21, b22, b23, sh_hf = _map_live_limb(
            _decode_rel(*rel_hf_hp), hip_v_i, *hf_cfg[:3], hf_cfg[3], rig.limb_specs["hind_far"], vid_ground_far[i], rig.ground_far_y, True
        )

        # 3. Neck, Head, and Secondary Spring-Inertia Bones (Tail, Chest Ruff, Ears)
        eye_v = 0.5 * (clean_xy[i, k_idx["L_Eye"]] + clean_xy[i, k_idx["R_Eye"]])
        nose_v = clean_xy[i, k_idx["Nose"]]

        nv_can = np.array([(eye_v[0] - neck_v[0]) * facing, eye_v[1] - neck_v[1]], dtype=np.float64)
        nv_can[0] = max(12.0, nv_can[0])
        nv_can[1] = min(-10.0, nv_can[1])
        nv_u = nv_can / np.linalg.norm(nv_can)
        rest_n_u = (rig.rest_bones[3][1] - rig.rest_bones[3][0]) / rig.rest_lengths[3]
        neck_u = 0.65 * nv_u + 0.35 * rest_n_u
        neck_u /= np.linalg.norm(neck_u)
        live_head_piv = live_neck + neck_u * rig.rest_lengths[3]

        mv_can = np.array([(nose_v[0] - eye_v[0]) * facing, nose_v[1] - eye_v[1]], dtype=np.float64)
        mv_deg = math.degrees(math.atan2(float(mv_can[1]), max(10.0, float(mv_can[0]))))
        # Maintain Alf's proud Nordic head carriage (preventing excessive muzzle droop)
        clamped_head_deg = float(np.clip(0.45 * mv_deg + 0.55 * rest_head_deg, -24.0, 18.0))
        head_rot_delta = clamped_head_deg - rest_head_deg
        live_nose = live_head_piv + _rot_vec(rest_head_vec, head_rot_delta)

        sp_deg_delta = math.degrees(math.atan2(float(sp_dir[1]), float(sp_dir[0]))) - math.degrees(
            math.atan2(float(r_sp_u[1]), float(r_sp_u[0]))
        )
        ruff_tilt = 0.28 * (1.0 - 0.65 * sit_flexion) * sp_deg_delta + float(ruff_spring_deg[i])
        live_brisket = live_neck + _rot_vec(rest_ruff_vec, ruff_tilt)

        rear_sp_vec = live_spine_mid - live_tail
        rear_sp_deg = math.degrees(math.atan2(float(rear_sp_vec[1]), float(rear_sp_vec[0]))) - math.degrees(
            math.atan2(float(r_sp_u[1]), float(r_sp_u[0]))
        )
        live_tail_top = live_tail + _rot_vec(
            rest_tail_vec, 0.70 * rear_sp_deg + 8.0 * sit_flexion + float(tail_spring_deg[i])
        )

        ear_f_base = live_head_piv + _rot_vec(rest_ear_f_offset, head_rot_delta)
        ear_f_tip_live = ear_f_base + _rot_vec(
            rest_ear_f_vec, 0.45 * head_rot_delta + float(ear_spring_deg[i]) * 0.85
        )
        ear_n_base = live_head_piv + _rot_vec(rest_ear_n_offset, head_rot_delta)
        ear_n_tip_live = ear_n_base + _rot_vec(
            rest_ear_n_vec, 0.45 * head_rot_delta + float(ear_spring_deg[i])
        )

        live_bones: list[tuple[np.ndarray, np.ndarray]] = [
            (live_tail, live_spine_mid),        # 0
            (live_spine_mid, live_neck),        # 1
            (live_neck, live_brisket),          # 2
            (live_neck, live_head_piv),         # 3
            (live_head_piv, live_nose),         # 4
            (ear_f_base, ear_f_tip_live),       # 5
            (ear_n_base, ear_n_tip_live),       # 6
            (live_tail, live_tail_top),         # 7
            b8, b9, b10, b11,                   # 8..11: fore_near
            b12, b13, b14, b15,                 # 12..15: fore_far
            b16, b17, b18, b19,                 # 16..19: hind_near
            b20, b21, b22, b23,                 # 20..23: hind_far
        ]

        if is_tracking_camera:
            p_cx = 0.48 * img_w + 0.16 * (0.5 * (neck_v[0] + tail_v[0]) - 0.5 * img_w)
        else:
            p_cx = float(0.53 * neck_v[0] + 0.47 * tail_v[0])

        states.append(
            SkinnedFrameState(
                frame_index=i,
                time_sec=t_sec,
                valid=True,
                facing=facing,
                img_w=img_w,
                img_h=img_h,
                cam_cum_x=float(panel_cam_scroll[i]),
                panel_cx=p_cx,
                panel_scale=panel_scale,
                live_bones=live_bones,
                paw_shadows=[sh_ff, sh_hf, sh_fn, sh_hn],
                gated_keypoints=gated_flags[i],
            )
        )

    return states


# ---------------------------------------------------------------------------
# 5. Resolution-independent Skia rendering of continuously deformed (LBS) silhouettes
# ---------------------------------------------------------------------------


def _hex_to_skia(h: str, alpha: int = 255) -> int:
    c = h.lstrip("#")
    return skia.Color(int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), alpha)


class SkinnedAlfRenderer:
    def __init__(self, svg_path: Path = DEFAULT_SKIN_SVG) -> None:
        self.rig = build_skinned_alf_rig(svg_path)

    def render_frame(self, state: SkinnedFrameState, width: int, height: int) -> np.ndarray:
        W, H = int(width), int(height)
        info = skia.ImageInfo.Make(
            W, H, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType
        )
        surface = skia.Surface.MakeRaster(info)
        canvas = surface.getCanvas()

        canvas.drawRect(
            skia.Rect.MakeWH(W, H),
            skia.Paint(
                Shader=skia.GradientShader.MakeLinear(
                    points=[(0, 0), (0, H)],
                    colors=[skia.Color(248, 245, 236), skia.Color(240, 234, 221)],
                )
            ),
        )

        res_mul = W / max(state.img_w, 1.0)
        sc = float(state.panel_scale) * res_mul
        panel_cx = float(state.panel_cx) * res_mul
        shift = float(state.cam_cum_x) * res_mul

        g_near_svg = self.rig.ground_near_y
        g_far_svg = self.rig.ground_far_y
        panel_ground_near_y = 0.875 * H
        panel_ground_far_y = panel_ground_near_y - (g_near_svg - g_far_svg) * sc
        horizon_y = panel_ground_far_y - 22.0 * sc

        canvas.drawRect(
            skia.Rect.MakeLTRB(0, horizon_y, W, H),
            skia.Paint(
                Shader=skia.GradientShader.MakeLinear(
                    points=[(0, horizon_y), (0, H)],
                    colors=[
                        skia.Color(232, 226, 212),
                        skia.Color(222, 214, 198),
                        skia.Color(212, 203, 186),
                    ],
                    positions=[0.0, 0.45, 1.0],
                )
            ),
        )
        canvas.drawLine(
            0,
            horizon_y,
            W,
            horizon_y,
            skia.Paint(AntiAlias=True, StrokeWidth=max(1.0, 1.5 * res_mul), Color=skia.Color(190, 181, 164)),
        )

        step_px = max(48.0, 95.0 * res_mul)
        k0 = int(math.floor((-step_px - shift) / step_px))
        k1 = int(math.ceil((W + step_px - shift) / step_px))
        for k in range(k0, k1 + 1):
            tx_near = k * step_px + shift
            tx_far = tx_near + 12.0 * res_mul
            if -40 <= tx_near <= W + 40:
                col_m = (
                    skia.Color(196, 188, 171, 165)
                    if (k % 2 == 0)
                    else skia.Color(208, 200, 184, 120)
                )
                canvas.drawLine(
                    tx_far,
                    horizon_y + 3.0 * res_mul,
                    tx_near,
                    H,
                    skia.Paint(
                        AntiAlias=True,
                        StrokeWidth=(2.0 if k % 2 == 0 else 1.1) * res_mul,
                        Color=col_m,
                    ),
                )

        if not state.valid:
            return cv2.cvtColor(surface.toarray(), cv2.COLOR_RGBA2BGR)

        flip_x = 1.0 if state.facing >= 0 else -1.0
        cx_svg = self.rig.body_center_x

        def _to_panel_pts(pts_svg: np.ndarray) -> np.ndarray:
            out = np.empty_like(pts_svg)
            out[:, 0] = panel_cx + flip_x * (pts_svg[:, 0] - cx_svg) * sc
            out[:, 1] = panel_ground_near_y + (pts_svg[:, 1] - g_near_svg) * sc
            return out

        for sole_x, g_y, lift_s in state.paw_shadows:
            p_sh = _to_panel_pts(np.array([[sole_x, g_y]], dtype=np.float64))[0]
            ck = float(np.clip(1.0 - lift_s / (0.28 * self.rig.rest_spine_len), 0.25, 1.0))
            rx = (0.072 * self.rig.rest_spine_len * ck) * sc
            ry = (0.019 * self.rig.rest_spine_len * ck) * sc
            canvas.drawOval(
                skia.Rect.MakeLTRB(p_sh[0] - rx, p_sh[1] - ry, p_sh[0] + rx, p_sh[1] + ry),
                skia.Paint(
                    AntiAlias=True,
                    Color=skia.Color(135, 126, 110, int(round(125 * (ck**1.4)))),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.2, 4.0 * sc)),
                ),
            )

        base_sw = max(1.8, 4.4 * sc)
        corner_fx = skia.CornerPathEffect.Make(max(1.8, 5.2 * sc))

        def _draw_contours(contours: list[SampledContour]) -> None:
            for c in contours:
                def_svg = deform_contour(c, state.live_bones, self.rig.rest_lengths)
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

        return cv2.cvtColor(surface.toarray(), cv2.COLOR_RGBA2BGR)
