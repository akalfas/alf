#!/usr/bin/env python3
"""
build_clean_alf_svg.py — Builds `alf-clean-contur.svg` from the proportions and pivots
of `alf-mers-1-contur.svg`, removing all vectorization/segmentation artifacts:
1. Shrinkage-free smoothing (Taubin lambda/mu filter) of joint steps and jaggies across
   all 4 legs and the back-nape-chest line while keeping paw toes crisp;
2. Retracts the hidden rear torso wall and anchors the thigh curve directly into the tail
   base, eliminating the double line at the rump/seat across walk, stand, sit, and down;
3. Cleanly redraws the head, muzzle, mouth, and expressive eye (without the jagged sub-jaw
   lobe or overlapping loops);
4. Separates the far ear into the background plane and replaces the floating mid-tail
   ellipse with a natural open Norwegian Elkhound spiral.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import skia

from skinned_alf import SVG_NS, sample_skia_path, svg_d_to_skia_path, union_skia_paths

PIPELINE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PIPELINE_DIR / "assets"


def taubin_smooth_closed(
    pts: np.ndarray,
    weights_mask: np.ndarray,
    iterations: int = 28,
    lam: float = 0.48,
    mu: float = -0.505,
) -> np.ndarray:
    """
    Taubin smoothing (without volume shrinkage) weighted by `weights_mask` in [0, 1]
    (0 = keep vertex intact, e.g. paw toes; 1 = fully smooth out steps).
    """
    out = pts.copy()
    w = weights_mask[:, None]
    for _ in range(iterations):
        for step_fac in (lam, mu):
            prev_p = np.roll(out, 1, axis=0)
            next_p = np.roll(out, -1, axis=0)
            lap = 0.5 * (prev_p + next_p) - out
            out = out + (step_fac * w) * lap
    return out


def pts_to_smooth_svg_d(pts: np.ndarray, closed: bool = True, stride: int = 2) -> str:
    """Converts a dense smoothed polygon into a compact SVG path string using quadratic `Q` splines."""
    sub = pts[::stride]
    m = len(sub)
    if m < 4:
        parts = [f"M{sub[0,0]:.1f} {sub[0,1]:.1f}"] + [f"L{p[0]:.1f} {p[1]:.1f}" for p in sub[1:]]
        if closed:
            parts.append("Z")
        return "".join(parts)

    if closed:
        mx0, my0 = 0.5 * (sub[-1] + sub[0])
        cmds = [f"M{mx0:.1f} {my0:.1f}"]
        for i in range(m):
            nxt = (i + 1) % m
            cx, cy = sub[i]
            mx, my = 0.5 * (sub[i] + sub[nxt])
            cmds.append(f"Q{cx:.1f} {cy:.1f} {mx:.1f} {my:.1f}")
        cmds.append("Z")
        return "".join(cmds)
    else:
        cmds = [f"M{sub[0,0]:.1f} {sub[0,1]:.1f}"]
        for i in range(1, m - 1):
            cx, cy = sub[i]
            mx, my = 0.5 * (sub[i] + sub[i + 1])
            cmds.append(f"Q{cx:.1f} {cy:.1f} {mx:.1f} {my:.1f}")
        cmds.append(f"L{sub[-1,0]:.1f} {sub[-1,1]:.1f}")
        return "".join(cmds)


def _make_capsule_path(p0: tuple[float, float], p1: tuple[float, float], r0: float, r1: float) -> skia.Path:
    """Creates a smooth tapered capsule between two joints with radii `r0` and `r1`."""
    a = np.array(p0, dtype=np.float64)
    b = np.array(p1, dtype=np.float64)
    v = b - a
    L = max(float(np.linalg.norm(v)), 1e-3)
    u = v / L
    n = np.array([-u[1], u[0]], dtype=np.float64)

    # Build closed polygon with semicircular end caps (24 segments per end)
    pts = []
    for k in range(25):
        ang = math.atan2(float(n[1]), float(n[0])) + math.pi * (k / 24.0)
        pts.append(a + r0 * np.array([math.cos(ang), math.sin(ang)]))
    for k in range(25):
        ang = math.atan2(float(-n[1]), float(-n[0])) + math.pi * (k / 24.0)
        pts.append(b + r1 * np.array([math.cos(ang), math.sin(ang)]))

    skp = skia.Path()
    skp.moveTo(float(pts[0][0]), float(pts[0][1]))
    for p in pts[1:]:
        skp.lineTo(float(p[0]), float(p[1]))
    skp.close()
    return skp


def _build_coaxial_elkhound_limb(
    joints: list[tuple[float, float]],
    radii: list[float],
    paw_sole_len: float,
    paw_h: float,
    extra_top_paths: list[skia.Path] | None = None,
) -> str:
    """
    Builds a clean, full Norwegian Elkhound limb coaxial with the rest bones
    (eliminating skewed/thin auto-vectorized ovals that caused joint steps and double paws).
    """
    paths: list[skia.Path] = []
    if extra_top_paths:
        paths.extend(extra_top_paths)

    for i in range(len(joints) - 1):
        paths.append(_make_capsule_path(joints[i], joints[i + 1], radii[i], radii[i + 1]))

    # Compact, full Nordic "snowshoe paw" naturally facing forward (+x) with a flat sole
    ank_x, ank_y = joints[-1]
    toe_x = ank_x + paw_sole_len
    sole_y = ank_y + paw_h
    paw_d = (
        f"M{ank_x - radii[-1] * 0.95:.1f} {ank_y - radii[-1] * 0.35:.1f} "
        f"Q{ank_x + paw_sole_len * 0.35:.1f} {ank_y - radii[-1] * 0.75:.1f} {toe_x - 4.0:.1f} {ank_y + paw_h * 0.12:.1f} "
        f"Q{toe_x + 8.0:.1f} {ank_y + paw_h * 0.58:.1f} {toe_x - 2.0:.1f} {sole_y:.1f} "
        f"L{ank_x - radii[-1] * 0.65:.1f} {sole_y:.1f} "
        f"Q{ank_x - radii[-1] * 1.10:.1f} {sole_y - paw_h * 0.35:.1f} {ank_x - radii[-1] * 0.95:.1f} {ank_y - radii[-1] * 0.35:.1f} Z"
    )
    paths.append(svg_d_to_skia_path(paw_d))

    u_path = union_skia_paths(paths)
    pts, _ = sample_skia_path(u_path, step_svg=3.2)[0]
    w = np.full(len(pts), 0.86, dtype=np.float64)
    sm = taubin_smooth_closed(pts, w, iterations=42)
    return pts_to_smooth_svg_d(sm, closed=True, stride=3)


def build_clean_svg(src_svg: Path, dst_svg: Path) -> None:
    root = ET.fromstring(src_svg.read_text(encoding="utf-8"))
    orig_meta = json.loads(root.find(f"{SVG_NS}metadata").text)

    # Place the rest rig (`alf-clean-contur.svg`) in a NEUTRAL STANDING posture (the 2D equivalent of a 3D A-pose),
    # with all 4 paws grounded and joints naturally aligned — zero distortion when extending or flexing.
    neutral_pivots = {
        "body": [377, 292],
        "tail": [177, 245],
        "neck": [564, 262],
        "head": [703, 192],
        "ear-near": [695, 145],
        "ear-far": [712, 102],
        # Near forelimb (sole at y=680)
        "fore-near-shoulder": [538, 304],
        "fore-near-elbow": [508, 456],
        "fore-near-carpus": [520, 606],
        "fore-near-paw": [532, 650],
        # Far forelimb (sole at y=646)
        "fore-far-shoulder": [602, 298],
        "fore-far-elbow": [576, 440],
        "fore-far-carpus": [588, 578],
        "fore-far-paw": [600, 619],
        # Near hindlimb (sole at y=680)
        "hind-near-hip": [202, 344],
        "hind-near-stifle": [232, 476],
        "hind-near-hock": [174, 558],
        "hind-near-paw": [194, 650],
        # Far hindlimb (sole at y=646)
        "hind-far-hip": [244, 334],
        "hind-far-stifle": [276, 458],
        "hind-far-hock": [224, 534],
        "hind-far-paw": [244, 619],
    }
    for k_name, piv_xy in neutral_pivots.items():
        if k_name in orig_meta["keypoints"]:
            orig_meta["keypoints"][k_name]["pivot"] = piv_xy
    meta_text = json.dumps(orig_meta, ensure_ascii=False)

    # 1. Sturdy, athletic, thick-coated Norwegian Elkhound limbs in a neutral standing posture:
    fn_shoulder_fur = svg_d_to_skia_path(
        "M488 282 C522 250 568 254 590 294 C602 332 580 398 552 452 L476 448 C474 398 482 338 488 282 Z"
    )
    d_fore_near = _build_coaxial_elkhound_limb(
        joints=[(538, 304), (508, 456), (520, 606), (532, 650)],
        radii=[48.0, 34.0, 24.5, 22.5],
        paw_sole_len=38.0,
        paw_h=30.0,
        extra_top_paths=[fn_shoulder_fur],
    )

    d_fore_far = _build_coaxial_elkhound_limb(
        joints=[(602, 298), (576, 440), (588, 578), (600, 619)],
        radii=[42.0, 30.5, 22.0, 20.5],
        paw_sole_len=35.0,
        paw_h=27.0,
    )

    hn_breeching_fur = svg_d_to_skia_path(
        "M152 246 C192 224 248 246 272 302 C288 358 278 426 254 476 "
        "C224 504 176 498 150 462 C126 420 120 356 132 304 Q140 268 152 246 Z"
    )
    d_hind_near = _build_coaxial_elkhound_limb(
        joints=[(202, 344), (232, 476), (174, 558), (194, 650)],
        radii=[52.0, 36.0, 25.0, 22.5],
        paw_sole_len=38.0,
        paw_h=30.0,
        extra_top_paths=[hn_breeching_fur],
    )

    d_hind_far = _build_coaxial_elkhound_limb(
        joints=[(244, 334), (276, 458), (224, 534), (244, 619)],
        radii=[45.0, 32.0, 22.5, 20.5],
        paw_sole_len=35.0,
        paw_h=27.0,
    )

    # 2. Unified Torso + Ruff + proportioned Norwegian Elkhound Head silhouette (smoothed along back/abdomen)
    raw_torso_head = (
        "M186 248 "
        "C212 178 264 144 344 145 "
        "C408 146 468 139 518 118 "
        "C564 99 612 92 654 104 "
        "C674 82 706 74 738 82 "
        "C764 89 784 108 796 132 "
        "C803 146 812 155 826 163 "
        "C840 171 852 177 862 185 "
        "Q869 192 865 204 "
        "C856 224 834 238 804 244 "
        "C772 250 738 247 708 252 "
        "C704 298 678 348 636 382 "
        "C598 412 556 422 514 418 "
        "C460 412 412 402 362 398 "
        "C320 395 286 398 256 408 "
        "C224 388 202 344 186 248 Z"
    )
    th_pts, _ = sample_skia_path(svg_d_to_skia_path(raw_torso_head), step_svg=3.2)[0]
    # Gently smooth only the back and belly line (`x < 645`), keeping the head and muzzle 100% intact
    w_th = 1.0 - np.clip((th_pts[:, 0] - 635.0) / 25.0, 0.0, 1.0)
    th_sm = taubin_smooth_closed(th_pts, w_th * 0.85, iterations=24)
    d_torso_head = pts_to_smooth_svg_d(th_sm, closed=True, stride=2)

    # 3. Minimal facial details (no mouth line):
    d_nose_tip = "M849 181 Q866 185 865 200 Q860 209 849 205 Q845 193 849 181 Z"
    d_cheek_ruff = "M692 184 C702 212 706 232 703 250"
    # - Expressive almond-shaped eye with balanced size and catchlight
    d_eye_upper = "M768 144 C779 137 794 139 802 148"
    d_eye_iris = "M773 148 C781 142 793 144 796 151 C792 158 780 159 773 153 Z"
    d_eye_glint = "M783.5 147.0 Q786.0 144.5 788.5 147.0 Q786.0 149.5 783.5 147.0 Z"

    # 4. Nordic ears proportioned to the skull (firm slightly rounded tip, broad Elkhound base)
    d_ear_far = "M688 106 C692 72 700 44 710 28 Q715 21 721 29 C732 48 738 76 740 106 Z"
    d_ear_near = "M668 138 C666 102 672 64 684 40 Q690 31 698 41 C714 64 724 98 720 132 C717 148 704 156 690 152"
    d_ear_near_inner = "M684 128 C683 98 686 70 692 54 C702 74 708 100 707 124"

    # 5. Curled Norwegian Elkhound tail with a natural open spiral (precisely aligned to the croup)
    d_tail_outer = (
        "M143 276 "
        "C150 214 162 146 184 96 "
        "C198 58 228 36 264 36 "
        "C302 36 332 62 340 102 "
        "C348 140 332 182 298 204 "
        "C268 222 232 218 218 196 "
        "C208 180 216 158 238 152 "
        "C254 148 268 156 272 168"
    )
    d_tail_fill = (
        "M143 276 "
        "C150 214 162 146 184 96 "
        "C198 58 228 36 264 36 "
        "C302 36 332 62 340 102 "
        "C348 140 332 182 298 204 "
        "C268 222 232 218 218 196 "
        "C202 228 176 262 143 276 Z"
    )

    # Assemble the clean SVG file, keeping the `alf.pose-rig.v1` metadata intact
    svg_out = f'''<svg xmlns="http://www.w3.org/2000/svg" width="904" height="734" viewBox="-12 -12 904 734" role="img" aria-labelledby="title">
  <title id="title">Alf · contur minimal curățat</title>
  <metadata id="pose-rig">{meta_text}</metadata>
  <g id="alf-clean-rig" data-clean-rig="v2">
    <g id="hind-far" fill="#F9F6EE" stroke="#262320" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">
      <path id="hind-far-silhouette" d="{d_hind_far}" />
    </g>
    <g id="fore-far" fill="#F9F6EE" stroke="#262320" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">
      <path id="fore-far-silhouette" d="{d_fore_far}" />
    </g>
    <g id="ear-far" fill="#F9F6EE" stroke="#262320" stroke-width="2.7" stroke-linecap="round" stroke-linejoin="round">
      <path id="ear-far-silhouette" d="{d_ear_far}" />
    </g>
    <g id="tail" fill="none" stroke="#262320" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">
      <path id="tail-fill" d="{d_tail_fill}" fill="#F9F6EE" stroke="none" />
      <path id="tail-spiral" d="{d_tail_outer}" fill="none" />
    </g>
    <g id="torso-head" fill="#F9F6EE" stroke="#262320" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">
      <path id="torso-head-silhouette" d="{d_torso_head}" />
    </g>
    <g id="head-details" fill="none" stroke="#262320" stroke-linecap="round" stroke-linejoin="round">
      <path id="nose-tip" d="{d_nose_tip}" fill="#262320" stroke="#262320" stroke-width="1.6" />
      <path id="cheek-ruff" d="{d_cheek_ruff}" stroke="#6E6A63" stroke-width="1.8" />
      <path id="eye-upper" d="{d_eye_upper}" stroke-width="2.0" />
      <path id="eye-iris" d="{d_eye_iris}" fill="#262320" stroke="#262320" stroke-width="1.2" />
      <path id="eye-glint" d="{d_eye_glint}" fill="#F9F6EE" stroke="none" />
    </g>
    <g id="ear-near" fill="#F9F6EE" stroke="#262320" stroke-width="2.7" stroke-linecap="round" stroke-linejoin="round">
      <path id="ear-near-silhouette" d="{d_ear_near}" />
      <path id="ear-near-inner" d="{d_ear_near_inner}" fill="none" stroke="#6E6A63" stroke-width="1.8" />
    </g>
    <g id="hind-near" fill="#F9F6EE" stroke="#262320" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">
      <path id="hind-near-silhouette" d="{d_hind_near}" />
    </g>
    <g id="fore-near" fill="#F9F6EE" stroke="#262320" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">
      <path id="fore-near-silhouette" d="{d_fore_near}" />
    </g>
  </g>
</svg>
'''
    dst_svg.write_text(svg_out, encoding="utf-8")
    print(f"[build_clean_alf_svg] Wrote {dst_svg} ({len(svg_out) / 1024:.1f} KB)")


if __name__ == "__main__":
    build_clean_svg(ASSETS_DIR / "alf-mers-1-contur.svg", ASSETS_DIR / "alf-clean-contur.svg")
