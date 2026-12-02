#!/usr/bin/env python3
"""Render Social Visual #3 — The Exact Speed Limit (a <= 1/9) & 1,307x GPU Speedup.

Pure-white #FFFFFF minimalist 16:9 vector rendering matching Visuals #1 and #2.
Runs the exact Theorem 1 rank-1 adversarial antipodal delta + 1-step cubic
Newton-Schulz matrix recursion (beta = 0.5) from t = 0 to t = 100 (zero faked curves)
and loads verified RTX A6000 retraction timings live from results/gpu_scaling_bench.json.

Outputs:
  - website/social/orthosphere_speedlimit.mp4       (1920x1080, H.264 yuv420p, 30fps, 8.5s loop, <5 MB)
  - website/social/orthosphere_speedlimit.gif       (960x540, 18fps palette-optimized looping GIF, <5 MB)
  - website/social/orthosphere_speedlimit_card.png  (1600x900 high-res static card at t = 100)
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle
import numpy as np
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
BENCH_JSON = REPO_ROOT / "results" / "gpu_scaling_bench.json"

# Minimalist palette on pure #FFFFFF canvas (matched to Visuals #1 and #2)
HEX_CHARCOAL = "#3F3F46"
HEX_INK = "#18181B"
HEX_MUTED = "#71717A"
HEX_RULE = "#E5E7EB"
HEX_AXIS = "#D4D4D8"

HEX_BLUE = "#0072B2"       # Theorem 1 safe trajectory & OrthoSphere header
HEX_TEAL = "#0F8A6B"       # Verified GPU speedup & safe invariant floor (11/16)
HEX_VERMILION = "#D55E00"  # Past the speed limit (a = 0.115 > 1/9)
HEX_CRIMSON = "#C93B1E"    # Singularity crossing accent
HEX_LANDMARK = "#E11D48"   # Tracked 3x3 lattice landmark dot

RGB_BLUE = np.array([0, 114, 178]) / 255.0
RGB_TEAL = np.array([15, 138, 107]) / 255.0
RGB_VERMILION = np.array([213, 94, 0]) / 255.0
RGB_CRIMSON = np.array([201, 59, 30]) / 255.0
RGB_CHARCOAL = np.array([63, 63, 70]) / 255.0
RGB_SLATE = np.array([71, 85, 105]) / 255.0

CRIT_A = 1.0 / 9.0
OVER_A = 0.115
FLOOR_VAL = 11.0 / 16.0  # 0.6875
STEPS = 100


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def load_gpu_retraction_stats() -> dict[str, float | str]:
    """Load verified RTX A6000 d=512 square retraction timings directly from JSON."""
    with BENCH_JSON.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    sq512 = raw["micro_retraction"]["square"]["512"]
    return {
        "gpu_name": str(raw["hardware"]["gpu_name"]),
        "d": int(sq512["d"]),
        "ns1_median_ms": float(sq512["ns_1step"]["median_ms"]),
        "svd_median_ms": float(sq512["svd_polar"]["median_ms"]),
        "speedup_vs_svd": float(sq512["speedup_ns1_vs_svd"]),
    }


def run_theorem1_adversarial(a: float, steps: int = STEPS, d: int = 6, beta: float = 0.5) -> dict[str, np.ndarray | int]:
    """Execute the exact Theorem 1 rank-1 adversarial antipodal delta + 1-step cubic NS recursion.

    R_tilde = R + a * (mu - R x) x^T,  mu = -e_0, x = e_0
    R_next  = (1 + beta) * R_tilde - beta * R_tilde @ R_tilde^T @ R_tilde
    """
    R = np.eye(d, dtype=np.float64)
    x = np.zeros(d, dtype=np.float64)
    x[0] = 1.0
    mu = -x

    s_signed = np.zeros(steps + 1, dtype=np.float64)
    s_min = np.zeros(steps + 1, dtype=np.float64)
    s_signed[0] = 1.0
    s_min[0] = 1.0
    cross_zero_t = -1

    for t in range(1, steps + 1):
        y = R @ x
        R_tilde = R + a * np.outer(mu - y, x)
        G = R_tilde.T @ R_tilde
        R = (1.0 + beta) * R_tilde - beta * (R_tilde @ G)
        sv = np.linalg.svd(R, compute_uv=False)
        s0 = float(R[0, 0])
        s_signed[t] = s0
        s_min[t] = float(sv.min())
        if cross_zero_t == -1 and s0 <= 0.0:
            cross_zero_t = t

    return {
        "s_signed": s_signed,
        "s_min": s_min,
        "cross_zero_t": cross_zero_t,
    }


def build_spherical_3x3_lattice() -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """Build a crisp 3x3 curved lattice on the front cap of S^2 (same geometry as Visual #1)."""
    step = 0.34
    pts = []
    for r in (1, 0, -1):
        for c in (-1, 0, 1):
            u = c * step
            v = r * step
            x = math.sin(u) * math.cos(v)
            y = math.sin(v)
            z = math.cos(u) * math.cos(v)
            vec = np.array([x, y, z], dtype=np.float64)
            vec /= np.linalg.norm(vec)
            pts.append(vec)
    arr = np.array(pts, dtype=np.float64)
    edges = []
    for r in range(3):
        for c in range(2):
            edges.append((r * 3 + c, r * 3 + c + 1))
    for r in range(2):
        for c in range(3):
            edges.append((r * 3 + c, (r + 1) * 3 + c))
    return arr, edges, 2  # top-right corner landmark


BASE_PTS, BASE_EDGES, LANDMARK_IDX = build_spherical_3x3_lattice()


def make_sphere_rgba(res: int, tint_rgb: tuple[float, float, float], rim_rgb: tuple[float, float, float], alpha_core: float = 0.42) -> np.ndarray:
    """Create a smooth radial-shaded RGBA sphere image array for imshow."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    dx = (xx - (res - 1) / 2.0) / (res * 0.492)
    dy = (yy - (res - 1) / 2.0) / (res * 0.492)
    r = np.sqrt(dx * dx + dy * dy)

    lx, ly = -0.34, -0.36
    dist_l = np.sqrt((dx - lx) ** 2 + (dy - ly) ** 2)
    glow = np.clip(1.0 - dist_l / 1.45, 0.0, 1.0) ** 1.6
    fresnel = np.clip(r, 0.0, 1.0) ** 2.4

    rgba = np.zeros((res, res, 4), dtype=np.float32)
    for c in range(3):
        base = tint_rgb[c] * (0.72 + 0.28 * glow) + 1.0 * (0.26 * glow)
        rgba[:, :, c] = np.clip(base * (1.0 - 0.30 * fresnel) + rim_rgb[c] * (0.30 * fresnel), 0.0, 1.0)

    edge_aa = np.clip((1.0 - r) * (res * 0.22), 0.0, 1.0)
    rgba[:, :, 3] = np.where(r <= 1.01, (alpha_core + 0.26 * fresnel) * edge_aa, 0.0)
    return rgba


def sample_curve(arr: np.ndarray, t_float: float) -> float:
    """Linearly interpolate a discrete trajectory at fractional step t_float."""
    t_clamped = clamp(t_float, 0.0, float(len(arr) - 1))
    i0 = int(math.floor(t_clamped))
    i1 = min(len(arr) - 1, i0 + 1)
    frac = t_clamped - i0
    return float(lerp(arr[i0], arr[i1], frac))


def step_from_time(sec: float) -> tuple[float, float]:
    """Map animation timestamp (0..8.5 s) -> (t_float in [0, 100], fade_to_reset in [0, 1]).

    Pacing:
      0.00 - 0.45 s : crisp start hold at t = 0
      0.45 - 5.65 s : smooth tick-by-tick sweep t = 0 -> 100 (slight dramatic pause near t = 42)
      5.65 - 8.05 s : clean 2.4 s final hold at t = 100 (matches static card)
      8.05 - 8.50 s : seamless 0.45 s crossfade back to t = 0
    """
    if sec <= 0.45:
        return 0.0, 0.0
    if sec <= 5.65:
        u = (sec - 0.45) / (5.65 - 0.45)  # 0..1
        # Piecewise smooth monotonic time warp that lingers gently around the t=42 collapse
        # u=0.00 -> t=0, u=0.22 -> t=20, u=0.52 -> t=45, u=1.00 -> t=100
        if u <= 0.22:
            t_f = 20.0 * (u / 0.22)
        elif u <= 0.54:
            v = (u - 0.22) / 0.32
            t_f = 20.0 + 28.0 * v  # slower glide across t=20..48 so collapse is unmistakable!
        else:
            v = (u - 0.54) / 0.46
            t_f = 48.0 + 52.0 * (0.85 * v + 0.15 * ease_in_out(v))
        return clamp(t_f, 0.0, 100.0), 0.0
    if sec <= 8.05:
        return 100.0, 0.0
    fade = ease_in_out((sec - 8.05) / 0.45)
    return 100.0, fade


class SpeedLimitRenderer:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.dpi = width / 16.0

        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]
        plt.rcParams["mathtext.fontset"] = "dejavusans"
        plt.rcParams["mathtext.default"] = "regular"

        self.gpu = load_gpu_retraction_stats()
        self.over = run_theorem1_adversarial(OVER_A, steps=STEPS, d=6, beta=0.5)
        self.crit = run_theorem1_adversarial(CRIT_A, steps=STEPS, d=6, beta=0.5)

        assert self.over["cross_zero_t"] == 42, f"Expected collapse at t=42, got {self.over['cross_zero_t']}"
        assert float(self.crit["s_signed"].min()) >= FLOOR_VAL, "a=1/9 must remain >= 11/16 forever"

        # Exact interpolated zero-crossing timestamp for crisp dot placement on the curve
        s_over = self.over["s_signed"]
        s41, s42 = float(s_over[41]), float(s_over[42])
        self.t_zero_exact = 41.0 + s41 / (s41 - s42)

        # Cumulative minimum positive width along the adversarial axis:
        # Once s crosses 0 (singularity det=0), the collapsed dimension cannot un-crush.
        cum_min_over = np.minimum.accumulate(np.maximum(0.0, s_over))
        self.cum_min_over = cum_min_over
        self.cum_min_crit = np.minimum.accumulate(np.maximum(0.0, self.crit["s_signed"]))

        # Precompute high-res smooth sphere sprites
        self.sph_neutral = make_sphere_rgba(400, (0.91, 0.92, 0.94), (0.64, 0.67, 0.72), alpha_core=0.38)
        self.sph_warn = make_sphere_rgba(400, (0.99, 0.87, 0.80), (0.86, 0.38, 0.14), alpha_core=0.48)
        self.sph_blue = make_sphere_rgba(400, (0.87, 0.94, 0.99), (0.45, 0.72, 0.90), alpha_core=0.44)

    def _draw_sphere_widget(
        self,
        ax: plt.Axes,
        cx: float,
        cy: float,
        R: float,
        s_surviving: float,
        is_right: bool,
        t_float: float,
    ) -> None:
        """Draw the translucent sphere + crisp 3x3 curved grid with identical math on both panels.

        While s_surviving >= 11/16 (Theorem 1 safe invariant band), the sphere stays open & rigid.
        Once s_surviving breaches 11/16 and approaches 0, the sphere and its 3x3 grid squash
        cleanly into a degenerate 1D vertical slit!
        """
        # Faint dashed unit-sphere ghost ring (reference undeformed boundary)
        ax.add_patch(
            Circle(
                (cx, cy),
                R,
                facecolor="none",
                edgecolor="#D4D4D8",
                lw=1.0,
                linestyle=(0, (3, 3)),
                alpha=0.80,
                zorder=1,
            )
        )

        # Identical geometric scaling rule on both panels:
        # Inside [11/16, 1.0]: virtually undeformed (0.97..1.00)
        # Below 11/16: compresses linearly to a razor-thin 0.030 vertical slit as s -> 0
        if s_surviving >= FLOOR_VAL:
            norm_safe = (s_surviving - FLOOR_VAL) / (1.0 - FLOOR_VAL)
            scale_x = 0.97 + 0.03 * norm_safe
            breach = 0.0
        else:
            frac = clamp(s_surviving / FLOOR_VAL)
            scale_x = 0.028 + (0.97 - 0.028) * (frac ** 0.92)
            breach = 1.0 - frac

        # Translucent sphere body compressed horizontally by scale_x
        rx = R * scale_x
        ext = [cx - rx, cx + rx, cy - R, cy + R]
        if is_right:
            ax.imshow(self.sph_blue, extent=ext, origin="upper", alpha=0.95, zorder=2, interpolation="bilinear")
            rim_col = "#7BB5E0"
            grid_rgb = RGB_BLUE
            merid_col = "#93C5E8"
        else:
            if breach < 0.01:
                ax.imshow(self.sph_neutral, extent=ext, origin="upper", alpha=0.94, zorder=2, interpolation="bilinear")
            else:
                ax.imshow(self.sph_neutral, extent=ext, origin="upper", alpha=0.94 * (1.0 - breach), zorder=2, interpolation="bilinear")
                ax.imshow(self.sph_warn, extent=ext, origin="upper", alpha=0.96 * breach, zorder=2, interpolation="bilinear")
            rim_col = tuple(lerp(0.68, RGB_VERMILION[c], breach) for c in range(3))
            grid_rgb = (1.0 - breach) * RGB_CHARCOAL + breach * RGB_VERMILION
            merid_col = tuple(lerp(0.78, RGB_VERMILION[c], breach) for c in range(3))

        # Subtle meridian & equator ellipse + outer silhouette ellipse
        tt = np.linspace(0.0, 2.0 * math.pi, 140)
        ax.plot(cx + rx * np.cos(tt), cy + R * 0.28 * np.sin(tt), color=merid_col, lw=0.75, alpha=0.42, zorder=3)
        ax.plot(cx + rx * 0.30 * np.cos(tt), cy + R * np.sin(tt), color=merid_col, lw=0.75, alpha=0.36, zorder=3)
        ax.plot(cx + rx * np.cos(tt), cy + R * np.sin(tt), color=rim_col, lw=1.35 if breach < 0.8 else 1.75, alpha=0.92, zorder=4)

        # Gentle tiny rigid sway on Right to emphasize alive 3D sphere (and symmetric gentle sway on Left before collapse)
        yaw = 0.08 * math.sin(2.0 * math.pi * (t_float / 100.0))
        cyaw, syaw = math.cos(yaw), math.sin(yaw)
        Ry = np.array([[cyaw, 0.0, syaw], [0.0, 1.0, 0.0], [-syaw, 0.0, cyaw]], dtype=np.float64)
        pts_rot = BASE_PTS @ Ry.T

        # Apply horizontal compression scale_x directly to the 3x3 curved lattice
        grid_scale = R * 0.84
        segs = []
        for i, j in BASE_EDGES:
            p0, p1 = pts_rot[i], pts_rot[j]
            sub = []
            for k in range(11):
                u = k / 10.0
                v = (1.0 - u) * p0 + u * p1
                v /= np.linalg.norm(v)
                px = cx + v[0] * grid_scale * scale_x
                py = cy + v[1] * grid_scale
                sub.append((px, py))
            segs.append(sub)

        ax.add_collection(
            LineCollection(
                segs,
                colors=[(*grid_rgb, 0.90)],
                linewidths=1.85 if scale_x > 0.12 else 2.2,
                capstyle="round",
                joinstyle="round",
                zorder=5,
            )
        )

        # 9 lattice nodes + tracked landmark corner
        xs = cx + pts_rot[:, 0] * grid_scale * scale_x
        ys = cy + pts_rot[:, 1] * grid_scale
        ax.scatter(xs, ys, s=22.0 if scale_x > 0.12 else 16.0, color=[(*grid_rgb, 0.95)], edgecolors="white", linewidths=0.8, zorder=6)
        ax.scatter([xs[LANDMARK_IDX]], [ys[LANDMARK_IDX]], s=42.0 if scale_x > 0.12 else 30.0, color=[HEX_LANDMARK], edgecolors="white", linewidths=1.1, zorder=7)

        # Clean status readout to the right of each sphere (zero pill boxes!)
        tx = cx + R + 0.34
        if is_right:
            ax.text(tx, cy + 0.16, "Rigid & intact", ha="left", va="center", fontsize=12.0, fontweight="semibold", color=HEX_BLUE, zorder=6)
            ax.text(tx, cy - 0.18, "3×3 grid undeformed", ha="left", va="center", fontsize=10.5, color=HEX_TEAL, zorder=6)
        else:
            if s_surviving <= 0.001:
                ax.text(tx, cy + 0.16, "1D slit collapse", ha="left", va="center", fontsize=12.2, fontweight="semibold", color=HEX_VERMILION, zorder=6)
                sub_txt = "Singular (det R = 0)" if t_float < 43.0 else "Collapsed at t = 42 (det R = −1)"
                ax.text(tx, cy - 0.18, sub_txt, ha="left", va="center", fontsize=10.5, color=HEX_CRIMSON, zorder=6)
            elif s_surviving < 0.50:
                ax.text(tx, cy + 0.16, "Crushing fast", ha="left", va="center", fontsize=12.2, fontweight="semibold", color=HEX_VERMILION, zorder=6)
                ax.text(tx, cy - 0.18, "Heading to σ = 0", ha="left", va="center", fontsize=10.5, color=HEX_MUTED, zorder=6)
            elif s_surviving < FLOOR_VAL:
                ax.text(tx, cy + 0.16, "Breached 11/16", ha="left", va="center", fontsize=12.2, fontweight="semibold", color=HEX_VERMILION, zorder=6)
                ax.text(tx, cy - 0.18, "Compressing...", ha="left", va="center", fontsize=10.5, color=HEX_MUTED, zorder=6)
            else:
                ax.text(tx, cy + 0.16, "Compressing...", ha="left", va="center", fontsize=12.2, fontweight="semibold", color=HEX_CHARCOAL, zorder=6)
                ax.text(tx, cy - 0.18, "Approaching 11/16", ha="left", va="center", fontsize=10.5, color=HEX_MUTED, zorder=6)

    def _draw_tufte_plot(
        self,
        ax: plt.Axes,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        series: np.ndarray,
        t_float: float,
        is_right: bool,
    ) -> None:
        """Draw a razor-sharp Tufte line plot of the exact Theorem 1 trajectory."""
        y_min, y_max = -1.18, 1.16

        def sx(t_val: float) -> float:
            return x0 + (t_val / float(STEPS)) * (x1 - x0)

        def sy(v_val: float) -> float:
            return y0 + ((v_val - y_min) / (y_max - y_min)) * (y1 - y0)

        # 1. Soft tinted safe invariant band [11/16, 1.0]
        y_fl = sy(FLOOR_VAL)
        y_one = sy(1.0)
        ax.add_patch(
            Rectangle(
                (x0, y_fl),
                x1 - x0,
                y_one - y_fl,
                facecolor=HEX_TEAL,
                alpha=0.09,
                edgecolor="none",
                zorder=1,
            )
        )

        # 2. Subtle horizontal reference lines
        for ref_v in (1.0, -1.0):
            yy = sy(ref_v)
            ax.plot([x0, x1], [yy, yy], color="#F1F1F3", lw=0.9, zorder=1)

        # Dashed 11/16 floor line
        ax.plot([x0, x1], [y_fl, y_fl], color=HEX_TEAL, lw=1.25, linestyle=(0, (4, 3)), alpha=0.80, zorder=2)

        # Crisp horizontal zero line (Collapse: sigma = 0)
        y_zero = sy(0.0)
        if is_right:
            ax.plot([x0, x1], [y_zero, y_zero], color="#E5E7EB", lw=1.0, linestyle=(0, (3, 3)), zorder=2)
        else:
            ax.plot([x0, x1], [y_zero, y_zero], color=HEX_VERMILION, lw=1.15, linestyle=(0, (4, 3)), alpha=0.55, zorder=2)
            ax.text(x1 - 0.04, y_zero + 0.11, "Collapse: σ = 0", ha="right", va="bottom", fontsize=9.8, fontweight="medium", color=HEX_VERMILION, alpha=0.85, zorder=3)

        # 3. Minimal Tufte left & bottom axes + ticks
        ax.plot([x0, x0], [y0, y1], color=HEX_AXIS, lw=1.0, zorder=3)
        ax.plot([x0, x1], [y0, y0], color=HEX_AXIS, lw=1.0, zorder=3)

        y_ticks = [
            (1.0, "1.0", HEX_MUTED),
            (FLOOR_VAL, "11/16", HEX_TEAL),
            (0.0, "0", HEX_VERMILION if not is_right else HEX_MUTED),
            (-1.0, "−1.0", HEX_MUTED),
        ]
        for tv, label, col in y_ticks:
            yy = sy(tv)
            ax.plot([x0 - 0.07, x0], [yy, yy], color=col if tv == FLOOR_VAL else HEX_AXIS, lw=1.0, zorder=3)
            ax.text(x0 - 0.13, yy, label, ha="right", va="center", fontsize=9.6, fontweight="semibold" if tv == FLOOR_VAL else "normal", color=col, zorder=3)

        for tx_v in (0, 25, 50, 75, 100):
            xx = sx(float(tx_v))
            ax.plot([xx, xx], [y0 - 0.07, y0], color=HEX_AXIS, lw=1.0, zorder=3)
            ax.text(xx, y0 - 0.13, str(tx_v), ha="center", va="top", fontsize=9.5, color=HEX_MUTED, zorder=3)

        # Quiet axis titles
        ax.text(x0 - 0.13, y1 + 0.08, r"$\sigma_{\mathrm{min}}$ (signed)", ha="right", va="bottom", fontsize=9.6, color=HEX_MUTED, zorder=3)
        ax.text((x0 + x1) * 0.5, y0 - 0.42, "Adversarial step t", ha="center", va="top", fontsize=9.8, color=HEX_MUTED, zorder=3)

        # Symmetrical safe-band label cleanly above y = 1.0 on both panels
        ax.text(x1 - 0.04, y_one + 0.07, "Safe band [11/16, 1]", ha="right", va="bottom", fontsize=9.5, color=HEX_TEAL, alpha=0.84, zorder=3)

        # 4. Exact animated trajectory up to t_float
        i_max = int(math.floor(t_float))
        ts = [float(i) for i in range(i_max + 1)]
        vs = [float(series[i]) for i in range(i_max + 1)]
        if t_float > i_max and i_max < STEPS:
            ts.append(t_float)
            vs.append(sample_curve(series, t_float))

        xs_line = [sx(t_v) for t_v in ts]
        ys_line = [sy(v_v) for v_v in vs]

        curve_col = HEX_BLUE if is_right else HEX_VERMILION
        ax.plot(xs_line, ys_line, color=curve_col, lw=2.8, solid_capstyle="round", solid_joinstyle="round", zorder=5)

        # Live tip marker
        ax.scatter([xs_line[-1]], [ys_line[-1]], s=46.0, color=[curve_col], edgecolors="white", linewidths=1.3, zorder=7)

        # 5. Direct crisp Tufte annotations (zero boxes, zero overlaps!)
        if not is_right:
            if t_float >= self.t_zero_exact:
                a_fade = clamp((t_float - self.t_zero_exact) / 4.0)
                xz = sx(self.t_zero_exact)
                # Crisp collapse marker right at the exact zero crossing
                ax.plot([xz, xz], [y0, y_zero], color=HEX_CRIMSON, lw=1.0, linestyle=(0, (2, 2)), alpha=0.45 * a_fade, zorder=4)
                ax.scatter([xz], [y_zero], s=68.0, color=[HEX_CRIMSON], edgecolors="white", linewidths=1.5, alpha=a_fade, zorder=8)
                ax.text(
                    xz + 0.22,
                    y_zero + 0.24,
                    "Collapses at t = 42",
                    ha="left",
                    va="bottom",
                    fontsize=11.4,
                    fontweight="semibold",
                    color=HEX_CRIMSON,
                    alpha=a_fade,
                    zorder=8,
                )
            if t_float >= 55.0:
                tail_fade = clamp((t_float - 55.0) / 10.0)
                ax.text(
                    sx(98.0),
                    sy(-0.82),
                    "Flipped reflection (det R = −1)",
                    ha="right",
                    va="bottom",
                    fontsize=9.6,
                    color=HEX_MUTED,
                    alpha=0.88 * tail_fade,
                    zorder=6,
                )
        else:
            if t_float >= 28.0:
                r_fade = clamp((t_float - 28.0) / 14.0)
                # Place cleanly in open space right below the 11/16 floor line!
                ax.text(
                    sx(62.0),
                    sy(0.38),
                    "Holds ≥ 11/16 forever",
                    ha="center",
                    va="center",
                    fontsize=11.8,
                    fontweight="semibold",
                    color=HEX_TEAL,
                    alpha=r_fade,
                    zorder=8,
                )
                # Subtle short vertical tick pointing up from label to the 11/16 floor
                ax.plot(
                    [sx(62.0), sx(62.0)],
                    [sy(0.49), y_fl - 0.04],
                    color=HEX_TEAL,
                    lw=1.0,
                    alpha=0.55 * r_fade,
                    zorder=6,
                )
            if t_float >= 80.0:
                end_fade = clamp((t_float - 80.0) / 12.0)
                s_end = sample_curve(series, t_float)
                ax.text(
                    sx(98.0),
                    sy(0.14),
                    rf"$\sigma_{{\mathrm{{min}}}}(100) = {s_end:.3f} > 0.688$",
                    ha="right",
                    va="center",
                    fontsize=9.8,
                    color=HEX_MUTED,
                    alpha=0.90 * end_fade,
                    zorder=6,
                )

    def _render_at_step(self, t_float: float) -> np.ndarray:
        fig = plt.figure(figsize=(16.0, 9.0), dpi=self.dpi, facecolor="#FFFFFF")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, 16.0)
        ax.set_ylim(0.0, 9.0)
        ax.axis("off")
        ax.set_facecolor("#FFFFFF")

        # Subtle vertical center divider with clean break for centered step readout
        ax.plot([8.0, 8.0], [8.14, 8.66], color=HEX_RULE, lw=1.1, zorder=1)
        ax.plot([8.0, 8.0], [1.05, 7.50], color=HEX_RULE, lw=1.1, zorder=1)

        # Panel Headers (matching Visuals #1 and #2)
        ax.text(4.0, 8.38, "Past the Speed Limit · a = 0.115 (> 1/9)", ha="center", va="center", fontsize=18.5, fontweight="bold", color=HEX_CHARCOAL)
        ax.text(12.0, 8.38, "Exact Speed Limit · a = 1/9 (Theorem 1)", ha="center", va="center", fontsize=18.5, fontweight="bold", color=HEX_BLUE)

        # Centered live step readout
        t_int = int(round(t_float))
        ax.text(8.0, 7.80, f"Step t = {t_int}", ha="center", va="center", fontsize=13.5, fontweight="semibold", color=HEX_INK)

        # Top Stage: Matching Translucent Spheres with 3x3 Curved Grids
        s_surv_over = sample_curve(self.cum_min_over, t_float)
        s_surv_crit = sample_curve(self.cum_min_crit, t_float)
        self._draw_sphere_widget(ax, cx=3.35, cy=6.28, R=0.98, s_surviving=s_surv_over, is_right=False, t_float=t_float)
        self._draw_sphere_widget(ax, cx=11.35, cy=6.28, R=0.98, s_surviving=s_surv_crit, is_right=True, t_float=t_float)

        # Lower Stage: Matching Tufte Line Plots (exact Theorem 1 math)
        self._draw_tufte_plot(ax, x0=1.22, x1=7.30, y0=1.98, y1=4.82, series=self.over["s_signed"], t_float=t_float, is_right=False)
        self._draw_tufte_plot(ax, x0=9.22, x1=15.30, y0=1.98, y1=4.82, series=self.crit["s_signed"], t_float=t_float, is_right=True)

        # Quiet Minimal Footers (verified JSON GPU metrics on Right)
        ns_ms = self.gpu["ns1_median_ms"]
        speedup = self.gpu["speedup_vs_svd"]
        ax.text(4.0, 1.05, "Just +0.004 past 1/9 · Matrix collapses", ha="center", va="center", fontsize=14.0, fontweight="semibold", color=HEX_VERMILION)
        ax.text(12.0, 1.05, f"{ns_ms:.3f} ms / step · {speedup:,.0f}× faster than SVD (0 backprop)", ha="center", va="center", fontsize=14.0, fontweight="semibold", color=HEX_TEAL)

        # Quiet verified footnote
        ax.text(
            8.0,
            0.44,
            f"Exact Theorem 1 rank-1 adversarial stream (β = 0.5) · Timings on {self.gpu['gpu_name']} (d = {self.gpu['d']})",
            ha="center",
            va="center",
            fontsize=10.2,
            color=HEX_MUTED,
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].copy()
        plt.close(fig)
        return buf

    def render_frame(self, sec: float) -> np.ndarray:
        t_float, fade = step_from_time(sec)
        if fade <= 0.0:
            return self._render_at_step(t_float)
        end_img = self._render_at_step(100.0).astype(np.float32)
        start_img = self._render_at_step(0.0).astype(np.float32)
        blended = (1.0 - fade) * end_img + fade * start_img
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes", action="store_true", help="Extract t=20, t=45, t=100 keyframes from MP4")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Static High-Res Social Card (1600x900 at t = 100)
    print("Rendering 1600x900 static speed-limit card (t=100)...")
    card_renderer = SpeedLimitRenderer(1600, 900)
    card_rgb = card_renderer._render_at_step(100.0)
    card_path = OUT_DIR / "orthosphere_speedlimit_card.png"
    Image.fromarray(card_rgb, mode="RGB").save(card_path, optimize=True)
    print(f"  Saved {card_path} ({card_path.stat().st_size / 1024:.1f} KB)")

    # 2. Render 8.5s @ 30fps (255 frames) at 1920x1080 -> H.264 MP4
    fps = 30
    dur_sec = 8.5
    n_frames = int(round(fps * dur_sec))
    mp4_path = OUT_DIR / "orthosphere_speedlimit.mp4"
    print(f"Rendering {n_frames} frames (1920x1080 @ {fps}fps) -> {mp4_path.name}...")

    video_renderer = SpeedLimitRenderer(1920, 1080)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", "1920x1080",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None

    # Cache static hold frames to keep rendering fast and deterministic
    frame_t0: np.ndarray | None = None
    frame_t100: np.ndarray | None = None
    for idx in range(n_frames):
        sec = idx / float(fps)
        t_f, fade = step_from_time(sec)
        if fade <= 0.0 and t_f <= 0.0:
            if frame_t0 is None:
                frame_t0 = video_renderer._render_at_step(0.0)
            rgb = frame_t0
        elif fade <= 0.0 and t_f >= 100.0:
            if frame_t100 is None:
                frame_t100 = video_renderer._render_at_step(100.0)
            rgb = frame_t100
        elif fade > 0.0:
            if frame_t0 is None:
                frame_t0 = video_renderer._render_at_step(0.0)
            if frame_t100 is None:
                frame_t100 = video_renderer._render_at_step(100.0)
            rgb = np.clip(np.round((1.0 - fade) * frame_t100.astype(np.float32) + fade * frame_t0.astype(np.float32)), 0, 255).astype(np.uint8)
        else:
            rgb = video_renderer._render_at_step(t_f)
        proc.stdin.write(rgb.tobytes())

    proc.stdin.close()
    err = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 failed ({rc}): {err.decode('utf-8', errors='replace')}")
    print(f"  Saved {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")

    # 3. Palette-optimized GIF (960x540 @ 18fps, <5 MB)
    gif_path = OUT_DIR / "orthosphere_speedlimit.gif"
    print(f"Encoding palette-optimized GIF (960x540 @ 18fps) -> {gif_path.name}...")
    gif_cmd = [
        "ffmpeg",
        "-y",
        "-i", str(mp4_path),
        "-vf", "fps=18,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0",
        str(gif_path),
    ]
    res = subprocess.run(gif_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg GIF failed: {res.stderr}")
    print(f"  Saved {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")

    # 4. Extract MP4 keyframes at t=20, t=45, t=100 for Visual QA
    if args.keyframes:
        preview_dir = Path("/tmp/web_v2_preview")
        preview_dir.mkdir(parents=True, exist_ok=True)
        # Find exact timestamps for t=20, t=45, t=100 from step_from_time:
        # u=0.22 -> sec = 0.45 + 0.22*5.20 = 1.594s (t=20)
        # t=45 -> v = 25/28 = 0.8929 -> u = 0.22 + 0.32*0.8929 = 0.5057 -> sec = 0.45 + 0.5057*5.20 = 3.080s
        # t=100 hold -> sec = 6.80s
        for tag, ts in [("speedlimit_01_t20", 1.60), ("speedlimit_02_t45", 3.08), ("speedlimit_03_t100", 6.80)]:
            kf_path = preview_dir / f"{tag}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4_path), "-vframes", "1", str(kf_path)],
                check=True,
                capture_output=True,
            )
            print(f"  Extracted MP4 keyframe {kf_path}")


if __name__ == "__main__":
    main()
