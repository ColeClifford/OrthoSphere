#!/usr/bin/env python3
"""Render minimalist 16:9 social animation & preview card for OrthoSphere.

Pure-white, anti-aliased vector-quality rendering (matplotlib Agg + smooth radial
sphere shading + exact SO(3) rigid rotation of curved 3x3 spherical lattices).

Symmetric 4-corner layout around each central shared sphere:
  - Top-Left:     Vision (M1)
  - Bottom-Left:  Text (M2)
  - Top-Right:    Audio (M3)
  - Bottom-Right: + 3D (M4, hot-plugged smoothly from/to bottom-right)

Outputs:
  - website/social/orthosphere_social.mp4       (1920x1080, H.264 yuv420p, 30fps, 9.6s seamless loop, <5 MB)
  - website/social/orthosphere_social.gif       (960x540, 18fps palette-optimized looping GIF, <5 MB)
  - website/social/orthosphere_social_card.png  (1600x900 high-res static OpenGraph preview card)
"""
from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# Restrained minimalist palette on pure #FFFFFF canvas
HEX_CHARCOAL = "#3F3F46"
HEX_INK = "#18181B"
HEX_MUTED = "#71717A"
HEX_RULE = "#E5E7EB"
HEX_GHOST = "#D4D4D8"

HEX_BLUE = "#0066A6"       # OrthoSphere & Vision (M1, Top-Left)
HEX_TEAL = "#0F8A6B"       # Text (M2, Bottom-Left) & Exact Geometry / Lock Halo
HEX_AMBER = "#D98A00"      # Audio (M3, Top-Right)
HEX_SLATE = "#334155"      # + 3D (M4, Bottom-Right)
HEX_VERMILION = "#D63A22"  # Warped / crumpled geometry
HEX_LANDMARK = "#E11D48"   # Bright coral-crimson tracked corner landmark

RGB_BLUE = np.array([0, 102, 166]) / 255.0
RGB_TEAL = np.array([15, 138, 107]) / 255.0
RGB_AMBER = np.array([217, 138, 0]) / 255.0
RGB_SLATE = np.array([51, 65, 85]) / 255.0
RGB_VERMILION = np.array([214, 58, 34]) / 255.0
RGB_LANDMARK = np.array([225, 29, 72]) / 255.0
RGB_CHARCOAL = np.array([63, 63, 70]) / 255.0

MOD_RGB = {
    "VISION": RGB_BLUE,
    "TEXT": RGB_TEAL,
    "AUDIO": RGB_AMBER,
    "3D": RGB_SLATE,
}

MOD_LABEL = {
    "VISION": "VISION · M1",
    "TEXT": "TEXT · M2",
    "AUDIO": "AUDIO · M3",
    "3D": "+ 3D · M4",
}

INIT_MODS = ("VISION", "TEXT", "AUDIO")


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def build_spherical_3x3_lattice() -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """Build a crisp, symmetric 3x3 curved lattice on the front cap of S^2 (9 unit vectors).

    Every vertex obeys ||p||_2 = 1. Landmark index = 2 (top-right corner: row=+1, col=+1)
    so rigid 3D rotation is unmistakably obvious at a glance.
    """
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
    landmark_idx = 2  # top-right corner (r=+1, c=+1)
    return arr, edges, landmark_idx


BASE_PTS, BASE_EDGES, LANDMARK_IDX = build_spherical_3x3_lattice()

# Distinct rigid 3D initial rotations for the 4 modalities (all keep front-readable grid)
MOD_INIT_ROT = {
    "VISION": (np.array([0.18, 0.32, 0.93]), 0.72),
    "TEXT": (np.array([0.35, -0.25, 0.90]), -1.18),
    "AUDIO": (np.array([-0.28, -0.35, -0.89]), 0.96),
    "3D": (np.array([-0.22, 0.30, 0.93]), 1.32),
}

# Tiny crisp angular offsets on S^2 so all 4 aligned 3x3 grids nest cleanly like glass plates
MOD_ALIGNED_SHIFT = {
    "VISION": rodrigues(np.array([0.0, 1.0, 0.0]), -0.022) @ rodrigues(np.array([1.0, 0.0, 0.0]), 0.018),
    "TEXT": rodrigues(np.array([1.0, 0.0, 0.0]), -0.022),
    "AUDIO": rodrigues(np.array([0.0, 1.0, 0.0]), 0.022) @ rodrigues(np.array([1.0, 0.0, 0.0]), 0.016),
    "3D": rodrigues(np.array([0.0, 1.0, 0.0]), 0.008) @ rodrigues(np.array([1.0, 0.0, 0.0]), -0.006),
}

# Crumpled / folded clay-warped target for Left Panel (Standard Alignment)
WARP_CRUMPLED = np.array([
    [-0.14,  0.46, 0.87],
    [ 0.34,  0.12, 0.93],
    [ 0.16,  0.54, 0.82],
    [-0.58, -0.06, 0.81],
    [-0.22,  0.22, 0.95],
    [-0.08, -0.38, 0.92],
    [ 0.44, -0.30, 0.85],
    [-0.36, -0.48, 0.80],
    [ 0.24, -0.10, 0.96],
], dtype=np.float64)
WARP_CRUMPLED /= np.linalg.norm(WARP_CRUMPLED, axis=1, keepdims=True)

# Secondary twist/jolt when + 3D forces fine-tuning on Left Panel
WARP_HOTPLUG_SHIFT = np.array([
    [-0.12, -0.10, 0.02],
    [ 0.10,  0.12, 0.02],
    [-0.14, -0.08, 0.02],
    [ 0.12, -0.10, 0.02],
    [ 0.11, -0.09, 0.02],
    [-0.10,  0.14, 0.02],
    [-0.12,  0.11, 0.02],
    [ 0.14,  0.08, 0.02],
    [-0.09, -0.13, 0.02],
], dtype=np.float64)


def make_sphere_rgba(
    res: int,
    tint_rgb: tuple[float, float, float],
    rim_rgb: tuple[float, float, float],
    alpha_core: float = 0.42,
) -> np.ndarray:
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


def slerp_arc_3d(p0: np.ndarray, p1: np.ndarray, n_seg: int = 10) -> np.ndarray:
    """Sample n_seg+1 unit-sphere points along the geodesic arc from p0 to p1."""
    d = clamp(float(np.dot(p0, p1)), -1.0, 1.0)
    theta = math.acos(d)
    ts = np.linspace(0.0, 1.0, n_seg + 1)
    if theta < 1e-4:
        pts = (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * p1[None, :]
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        return pts
    sin_t = math.sin(theta)
    w0 = np.sin((1.0 - ts) * theta) / sin_t
    w1 = np.sin(ts * theta) / sin_t
    pts = w0[:, None] * p0[None, :] + w1[:, None] * p1[None, :]
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts


class VectorSocialRenderer:
    """Pure-white, anti-aliased 16:9 vector renderer using matplotlib Agg.

    Logical coordinate space: x in [0, 16], y in [0, 9] (exact 16:9 aspect).
    """

    def __init__(self, width: int = 1920, height: int = 1080):
        self.W = width
        self.H = height
        self.dpi = 120
        self.fig_w = width / self.dpi
        self.fig_h = height / self.dpi

        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]

        self.sph_right = make_sphere_rgba(512, (0.87, 0.935, 0.985), (0.56, 0.77, 0.91), alpha_core=0.52)
        self.sph_left = make_sphere_rgba(512, (0.945, 0.948, 0.958), (0.76, 0.78, 0.82), alpha_core=0.46)
        self.sph_mini_r = make_sphere_rgba(256, (0.89, 0.945, 0.99), (0.60, 0.79, 0.92), alpha_core=0.50)
        self.sph_mini_l = make_sphere_rgba(256, (0.95, 0.952, 0.962), (0.78, 0.80, 0.84), alpha_core=0.45)

    def _project_ortho(
        self, pts3d: np.ndarray, cx: float, cy: float, radius: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strict orthographic unit-sphere projection guaranteed <= 0.84 * radius inside sphere."""
        scale = 0.84 * radius
        sx = cx + scale * pts3d[:, 0]
        sy = cy + scale * pts3d[:, 1]
        sz = pts3d[:, 2]
        max_dist = float(np.max(np.hypot(sx - cx, sy - cy)))
        assert max_dist <= 0.90 * radius + 1e-6, f"Sphere containment violated: {max_dist:.3f} > 0.90*{radius:.3f}"
        return sx, sy, sz

    def _draw_sphere_backdrop(
        self, ax, sprite: np.ndarray, cx: float, cy: float, radius: float, rim_color: str, alpha: float = 1.0
    ):
        if alpha <= 0.01:
            return
        ext = [cx - radius, cx + radius, cy - radius, cy + radius]
        ax.imshow(sprite, extent=ext, origin="upper", alpha=alpha, zorder=1, interpolation="bilinear")
        t = np.linspace(0, 2 * math.pi, 120)
        ax.plot(cx + radius * np.cos(t), cy + radius * 0.26 * np.sin(t), color=rim_color, lw=0.70, alpha=0.36 * alpha, zorder=2)
        ax.plot(cx + radius * 0.28 * np.cos(t), cy + radius * np.sin(t), color=rim_color, lw=0.70, alpha=0.28 * alpha, zorder=2)
        ax.add_patch(Circle((cx, cy), radius, facecolor="none", edgecolor=rim_color, lw=1.10, alpha=0.72 * alpha, zorder=2))

    def _draw_curved_lattice(
        self,
        ax,
        pts3d: np.ndarray,
        cx: float,
        cy: float,
        radius: float,
        mod_rgb: np.ndarray,
        warp_amt: float = 0.0,
        alpha: float = 1.0,
        node_size: float = 48.0,
        is_ghost: bool = False,
        line_scale: float = 1.0,
    ):
        if alpha <= 0.02:
            return
        sx, sy, sz = self._project_ortho(pts3d, cx, cy, radius)

        segs = []
        cols = []
        edge_rgb = (1.0 - warp_amt) * mod_rgb + warp_amt * RGB_VERMILION
        if is_ghost:
            edge_rgb = np.array([0.78, 0.79, 0.82])

        for i, j in BASE_EDGES:
            arc3d = slerp_arc_3d(pts3d[i], pts3d[j], n_seg=9)
            ax_x, ax_y, ax_z = self._project_ortho(arc3d, cx, cy, radius)
            for k in range(len(ax_x) - 1):
                z_mid = 0.5 * (ax_z[k] + ax_z[k + 1])
                depth_a = clamp(0.35 + 0.65 * (z_mid + 0.5) / 1.5, 0.20, 1.0)
                a_seg = (0.45 if is_ghost else (0.72 + 0.22 * warp_amt)) * depth_a * alpha
                segs.append([(ax_x[k], ax_y[k]), (ax_x[k + 1], ax_y[k + 1])])
                cols.append((*edge_rgb, a_seg))

        lw = (1.15 if is_ghost else (1.75 + 0.80 * warp_amt)) * line_scale
        ls = (0, (2.2, 2.6)) if is_ghost else "solid"
        lc = LineCollection(segs, colors=cols, linewidths=lw, linestyles=ls, capstyle="round", zorder=3 if is_ghost else 5)
        ax.add_collection(lc)

        if is_ghost:
            ax.scatter(sx, sy, s=node_size * 0.40, color=HEX_GHOST, alpha=0.45 * alpha, edgecolors="none", zorder=3)
            return

        order = np.argsort(sz)
        for idx in order:
            z = sz[idx]
            is_lm = idx == LANDMARK_IDX
            depth_scale = clamp(0.75 + 0.30 * (z + 0.8) / 1.8, 0.70, 1.12)
            depth_a = clamp(0.35 + 0.65 * (z + 0.6) / 1.6, 0.28, 1.0) * alpha
            col = RGB_LANDMARK if is_lm else mod_rgb
            sz_pt = node_size * (1.70 if is_lm else 1.0) * (depth_scale ** 2)
            ax.scatter(
                [sx[idx]],
                [sy[idx]],
                s=sz_pt,
                color=[(*col, depth_a)],
                edgecolors=[(1.0, 1.0, 1.0, min(1.0, depth_a * 1.15))],
                linewidths=(1.45 if is_lm else 1.10) * max(0.72, line_scale),
                zorder=7 if is_lm else 6,
            )

    def _draw_connector_arrow(
        self,
        ax,
        src: tuple[float, float],
        dst: tuple[float, float],
        r_src: float,
        r_dst_pad: float,
        rgb: np.ndarray,
        progress: float,
        alpha: float = 1.0,
        dashed_guide: bool = True,
    ):
        """Draw a crisp anti-aliased radial arrow from a corner sphere to the central sphere."""
        if alpha <= 0.02:
            return
        dx = dst[0] - src[0]
        dy = dst[1] - src[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            return
        ux, uy = dx / dist, dy / dist
        p0 = (src[0] + (r_src + 0.12) * ux, src[1] + (r_src + 0.12) * uy)
        p1 = (dst[0] - r_dst_pad * ux, dst[1] - r_dst_pad * uy)

        if dashed_guide and progress < 0.99:
            ax.plot(
                [p0[0], p1[0]],
                [p0[1], p1[1]],
                color="#D4D4D8",
                lw=1.15,
                ls=(0, (2.4, 3.0)),
                alpha=0.55 * alpha * (1.0 - 0.6 * progress),
                solid_capstyle="round",
                zorder=2,
            )

        if progress > 0.03:
            tip = (lerp(p0[0], p1[0], progress), lerp(p0[1], p1[1], progress))
            arrow = FancyArrowPatch(
                p0,
                tip,
                arrowstyle="-|>,head_length=6.2,head_width=3.6",
                color=(*rgb, 0.78 * alpha * clamp(progress * 2.2)),
                linewidth=1.75,
                capstyle="round",
                joinstyle="round",
                zorder=4,
            )
            ax.add_patch(arrow)

    def render_frame(self, t_sec: float, duration: float = 9.6, card_mode: bool = False) -> np.ndarray:
        """Render frame as uint8 RGB array (H, W, 3)."""
        if card_mode:
            p_arrow_13 = 1.0
            p_in_13 = 1.0
            p_rot_13 = 1.0
            m4_corner = 1.0
            m4_arrow = 1.0
            m4_in = 1.0
            m4_rot = 1.0
            m4_halo = 1.0
        else:
            # Seamless 9.6s loop (every lattice point stays STRICTLY inside a sphere <= 0.84 R):
            #   0.00 - 0.85s : initial 3 corners (TL VISION, BL TEXT, TR AUDIO)
            #   0.85 - 3.05s : arrows draw -> M1-3 appear inside center sphere & rotate rigidly / warp
            #   3.35 - 5.75s : M4 enters bottom-right -> arrow draws -> M4 rotates rigidly / warps inside center
            #   5.75 - 7.75s : hold all 4 corners active
            #   7.75 - 8.85s : M4 fades from center, arrow retracts, M4 corner slides back out to bottom-right
            #   8.60 - 9.60s : M1-3 smoothly unwind & retract back to initial 3 corners
            p_reset = ease_in_out((t_sec - 8.60) / 1.00)
            p_arrow_13 = ease_in_out((t_sec - 0.85) / 0.70) * (1.0 - p_reset)
            p_in_13 = ease_in_out((t_sec - 1.15) / 0.55) * (1.0 - ease_in_out(clamp(p_reset * 1.35)))
            p_rot_13 = ease_in_out((t_sec - 1.45) / 1.60) * (1.0 - p_reset)

            p_m4_exit = ease_in_out((t_sec - 7.75) / 1.10)
            if p_m4_exit <= 0.0:
                m4_corner = ease_in_out((t_sec - 3.35) / 0.85)
                m4_arrow = ease_in_out((t_sec - 3.95) / 0.65)
                m4_in = ease_in_out((t_sec - 4.30) / 0.45)
                m4_rot = ease_in_out((t_sec - 4.55) / 1.20)
                m4_halo = ease_in_out((t_sec - 4.30) / 1.25)
            else:
                m4_in = 1.0 - ease_in_out(clamp(p_m4_exit / 0.40))
                m4_rot = 1.0 - ease_in_out(clamp(p_m4_exit / 0.50))
                m4_halo = 1.0 - ease_in_out(clamp(p_m4_exit / 0.55))
                m4_arrow = 1.0 - ease_in_out(clamp((p_m4_exit - 0.15) / 0.45))
                m4_corner = 1.0 - ease_in_out(clamp((p_m4_exit - 0.32) / 0.68))

        idle_yaw = 0.14 * math.sin(2.0 * math.pi * (t_sec / duration)) if not card_mode else 0.05
        R_idle = rodrigues(np.array([0.0, 1.0, 0.0]), idle_yaw)

        fig = plt.figure(figsize=(self.fig_w, self.fig_h), dpi=self.dpi, facecolor="#FFFFFF")
        ax = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
        ax.set_xlim(0.0, 16.0)
        ax.set_ylim(0.0, 9.0)
        ax.set_aspect("equal")
        ax.axis("off")

        # 1. Thin center vertical divider
        ax.plot([8.0, 8.0], [0.95, 8.58], color=HEX_RULE, lw=1.1, zorder=0)

        # 2. Clean Minimalist Panel Titles
        ax.text(4.0, 8.42, "CLIP-Style Alignment · Warps Space", ha="center", va="center", fontsize=18.5, fontweight="semibold", color=HEX_CHARCOAL)
        ax.text(12.0, 8.42, "OrthoSphere · Rotates Rigidly", ha="center", va="center", fontsize=18.5, fontweight="semibold", color=HEX_BLUE)

        # 3. Exact symmetric 4-corner geometry around BOTH center spheres
        centers = {"left": (4.0, 4.65), "right": (12.0, 4.65)}
        R_main = 1.68
        R_mini = 0.58
        R_halo = R_main + 0.16       # 1.84
        R_arrow_dst = R_main + 0.24  # 1.92 (cleanly outside halo!)

        # Exact symmetric 4 corners around (cx, cy):
        #   TL = VISION (M1), BL = TEXT (M2), TR = AUDIO (M3), BR = + 3D (M4)
        DX, DY = 2.80, 1.68
        corner_offsets = {
            "VISION": (-DX,  DY),
            "TEXT":   (-DX, -DY),
            "AUDIO":  ( DX,  DY),
            "3D":     ( DX, -DY),
        }
        # M4 entry/exit offset strictly inside right edge of each half-panel (cx + 2.80 + 0.36 + 0.58 = cx + 3.74 < cx + 4.0)
        m4_slide_delta = (0.36, -0.28)

        # 4. Central shared spheres
        main_alpha = 0.36 + 0.64 * p_in_13
        self._draw_sphere_backdrop(ax, self.sph_left, *centers["left"], R_main, "#C6C9D2", alpha=main_alpha)
        self._draw_sphere_backdrop(ax, self.sph_right, *centers["right"], R_main, "#90C2E7", alpha=main_alpha)

        # Faint ghost of the clean 3x3 lattice inside Left center sphere once warping begins
        if p_rot_13 > 0.08:
            ghost_a = clamp((p_rot_13 - 0.08) / 0.50) * 0.75 * p_in_13
            self._draw_curved_lattice(
                ax, BASE_PTS @ R_idle.T, *centers["left"], R_main, RGB_CHARCOAL,
                alpha=ghost_a, node_size=30.0, is_ghost=True,
            )

        # 5. Symmetrical hot-plug halos & M1-3 status readouts centered above each center sphere
        #    y_status = 4.65 + 1.68 + 0.46 = 6.79 (generous clearance from TL/TR corner spheres at x=cx±2.80 and labels at y=7.17!)
        if m4_halo > 0.02:
            lock_a = clamp(m4_halo * 2.2)
            y_status = centers["left"][1] + R_main + 0.46

            # Left Panel (fine-tuned): dashed vermilion halo + honest drift readout
            lcx0, lcy0 = centers["left"]
            drift_val = lerp(0.0, -11.2, m4_rot)
            ax.add_patch(Circle((lcx0, lcy0), R_halo, facecolor="none", edgecolor=HEX_VERMILION, lw=1.55, ls=(0, (4, 4)), alpha=0.42 * lock_a, zorder=2))
            ax.add_patch(Circle((lcx0, lcy0), R_halo + 0.06, facecolor="none", edgecolor=HEX_VERMILION, lw=5.0, alpha=0.06 * lock_a, zorder=1))
            drift_str = f"−{abs(drift_val):.1f}%" if drift_val <= -0.05 else "0.0%"
            ax.text(lcx0, y_status, f"M1–3 fine-tuned · {drift_str} drift", ha="center", va="center", fontsize=11.0, fontweight="medium", color=HEX_VERMILION, alpha=lock_a)

            # Right Panel (frozen): solid emerald halo + 0.0% drift readout
            rcx0, rcy0 = centers["right"]
            ax.add_patch(Circle((rcx0, rcy0), R_halo, facecolor="none", edgecolor=HEX_TEAL, lw=1.9, alpha=0.56 * lock_a, zorder=2))
            ax.add_patch(Circle((rcx0, rcy0), R_halo + 0.06, facecolor="none", edgecolor=HEX_TEAL, lw=5.5, alpha=0.09 * lock_a, zorder=1))
            ax.text(rcx0, y_status, "M1–3 frozen · 0.0% drift", ha="center", va="center", fontsize=11.0, fontweight="medium", color=HEX_TEAL, alpha=lock_a)

        # 6. Draw 3 initial corner spheres (TL VISION, BL TEXT, TR AUDIO) + connecting arrows on BOTH panels
        for side, spr, rim_col in [("left", self.sph_mini_l, "#CFD2DA"), ("right", self.sph_mini_r, "#9BC8E9")]:
            pcx, pcy = centers[side]
            is_left = side == "left"
            for m_name in INIT_MODS:
                ox, oy = corner_offsets[m_name]
                gx, gy = pcx + ox, pcy + oy
                self._draw_sphere_backdrop(ax, spr, gx, gy, R_mini, rim_col, alpha=0.94)

                # Native unaligned 3x3 lattice inside corner sphere (strictly <= 0.84*R_mini)
                ax0, ang0 = MOD_INIT_ROT[m_name]
                pts_native = (BASE_PTS @ rodrigues(ax0, ang0).T) @ R_idle.T
                self._draw_curved_lattice(
                    ax, pts_native, gx, gy, R_mini, MOD_RGB[m_name],
                    warp_amt=0.0, alpha=0.95, node_size=18.5, line_scale=0.68,
                )

                # Strictly outside corner label (above for top corners, below for bottom corners)
                ly = gy + (R_mini + 0.25) if oy > 0 else gy - (R_mini + 0.25)
                ax.text(gx, ly, MOD_LABEL[m_name], ha="center", va="center", fontsize=9.8, fontweight="bold", color=MOD_RGB[m_name])

                # Smooth anti-aliased connecting arrow from corner to center sphere
                arrow_rgb = (
                    (1.0 - 0.55 * p_rot_13) * MOD_RGB[m_name] + (0.55 * p_rot_13) * RGB_VERMILION
                    if is_left
                    else MOD_RGB[m_name]
                )
                self._draw_connector_arrow(
                    ax, (gx, gy), (pcx, pcy), R_mini, R_arrow_dst, arrow_rgb, progress=p_arrow_13, alpha=1.0
                )

        # 7. Draw M1-3 lattices strictly INSIDE the center spheres (zero floating dots over arrows!)
        if p_in_13 > 0.02:
            lcx, lcy = centers["left"]
            rcx, rcy = centers["right"]

            for m_name in INIT_MODS:
                ax0, ang0 = MOD_INIT_ROT[m_name]
                pts_start = (BASE_PTS @ rodrigues(ax0, ang0).T) @ R_idle.T

                # Left center: warps & crumples (+ jolts on M4 fine-tune)
                pts_warp = WARP_CRUMPLED @ MOD_ALIGNED_SHIFT[m_name].T + WARP_HOTPLUG_SHIFT * m4_rot
                pts_warp /= np.linalg.norm(pts_warp, axis=1, keepdims=True)
                pts_l = (1.0 - p_rot_13) * pts_start + p_rot_13 * (pts_warp @ R_idle.T)
                pts_l /= np.linalg.norm(pts_l, axis=1, keepdims=True)
                self._draw_curved_lattice(
                    ax, pts_l, lcx, lcy, R_main, MOD_RGB[m_name],
                    warp_amt=p_rot_13, alpha=p_in_13, node_size=46.0, line_scale=1.0,
                )

                # Right center: exact SO(3) rigid rotation (zero distortion!)
                R_t = rodrigues(ax0, ang0 * (1.0 - p_rot_13))
                pts_r = ((BASE_PTS @ MOD_ALIGNED_SHIFT[m_name].T) @ R_t.T) @ R_idle.T
                self._draw_curved_lattice(
                    ax, pts_r, rcx, rcy, R_main, MOD_RGB[m_name],
                    warp_amt=0.0, alpha=p_in_13, node_size=46.0, line_scale=1.0,
                )

        # 8. BEAT 2 & 4: Bottom-Right + 3D (M4) enters from bottom-right & exits back to bottom-right on BOTH panels!
        if m4_corner > 0.01:
            ox4, oy4 = corner_offsets["3D"]
            sdx, sdy = m4_slide_delta
            ax4, ang4 = MOD_INIT_ROT["3D"]
            pts4_native = (BASE_PTS @ rodrigues(ax4, ang4).T) @ R_idle.T

            for side, spr, rim_col in [("left", self.sph_mini_l, "#CFD2DA"), ("right", self.sph_mini_r, "#9BC8E9")]:
                pcx, pcy = centers[side]
                is_left = side == "left"

                # Corner mini-sphere slides cleanly onto Bottom-Right corner (cx + DX, cy - DY)
                gx4 = pcx + ox4 + sdx * (1.0 - m4_corner)
                gy4 = pcy + oy4 + sdy * (1.0 - m4_corner)
                self._draw_sphere_backdrop(ax, spr, gx4, gy4, R_mini, rim_col, alpha=0.94 * m4_corner)
                self._draw_curved_lattice(
                    ax, pts4_native, gx4, gy4, R_mini, RGB_SLATE,
                    warp_amt=0.0, alpha=0.95 * m4_corner, node_size=18.5, line_scale=0.68,
                )
                ax.text(
                    gx4, gy4 - (R_mini + 0.25), MOD_LABEL["3D"],
                    ha="center", va="center", fontsize=9.8, fontweight="bold", color=HEX_SLATE, alpha=m4_corner,
                )

                # Smooth connecting arrow from Bottom-Right corner to center sphere
                arrow_rgb4 = (
                    (1.0 - 0.55 * m4_rot) * RGB_SLATE + (0.55 * m4_rot) * RGB_VERMILION
                    if is_left
                    else RGB_SLATE
                )
                self._draw_connector_arrow(
                    ax, (gx4, gy4), (pcx, pcy), R_mini, R_arrow_dst, arrow_rgb4,
                    progress=m4_arrow, alpha=m4_corner, dashed_guide=(m4_arrow > 0.01),
                )

                # + 3D lattice rotates rigidly / warps strictly INSIDE the center sphere (never overlapping arrow!)
                if m4_in > 0.02:
                    if is_left:
                        pts4_warp = WARP_CRUMPLED @ MOD_ALIGNED_SHIFT["3D"].T + WARP_HOTPLUG_SHIFT * m4_rot
                        pts4_warp /= np.linalg.norm(pts4_warp, axis=1, keepdims=True)
                        pts4_cur = (1.0 - m4_rot) * pts4_native + m4_rot * (pts4_warp @ R_idle.T)
                        pts4_cur /= np.linalg.norm(pts4_cur, axis=1, keepdims=True)
                        self._draw_curved_lattice(
                            ax, pts4_cur, pcx, pcy, R_main, RGB_SLATE,
                            warp_amt=m4_rot, alpha=m4_in, node_size=46.0, line_scale=1.0,
                        )
                    else:
                        R4_t = rodrigues(ax4, ang4 * (1.0 - m4_rot))
                        pts4_cur = ((BASE_PTS @ MOD_ALIGNED_SHIFT["3D"].T) @ R4_t.T) @ R_idle.T
                        self._draw_curved_lattice(
                            ax, pts4_cur, pcx, pcy, R_main, RGB_SLATE,
                            warp_amt=0.0, alpha=m4_in, node_size=46.0, line_scale=1.0,
                        )

        # 9. One clean quiet metric per side
        knn_left = int(round(lerp(100, 48, p_rot_13)))
        left_col = (1.0 - p_rot_13) * RGB_CHARCOAL + p_rot_13 * RGB_VERMILION
        left_state = "Intact" if p_rot_13 < 0.25 else "Distorted"
        ax.text(
            4.0, 1.32,
            f"Local Geometry: {left_state} ({knn_left}% k-NN)",
            ha="center", va="center", fontsize=14.5, fontweight="semibold", color=tuple(left_col),
        )
        ax.text(
            12.0, 1.32,
            "Local Geometry: Exact (100% k-NN)",
            ha="center", va="center", fontsize=14.5, fontweight="semibold", color=HEX_TEAL,
        )

        # 10. Quiet 5-dot modality legend centered along bottom
        leg_y = 0.56
        leg_items = [
            ("Vision (M1)", HEX_BLUE),
            ("Text (M2)", HEX_TEAL),
            ("Audio (M3)", HEX_AMBER),
            ("+ 3D (M4)", HEX_SLATE),
            ("Tracked landmark", HEX_LANDMARK),
        ]
        xs = [3.65, 5.45, 7.05, 8.80, 10.45]
        for x0, (lbl, col) in zip(xs, leg_items):
            ax.scatter([x0], [leg_y], s=42, color=col, edgecolors="none", zorder=10)
            ax.text(x0 + 0.18, leg_y, lbl, ha="left", va="center", fontsize=10.8, color=HEX_MUTED)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].copy()
        plt.close(fig)
        return buf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes", action="store_true", help="Also extract 4 QA keyframes from the final MP4")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. High-Res Static Social Card (1600x900)
    print("Rendering 1600x900 static social card...")
    card_renderer = VectorSocialRenderer(1600, 900)
    card_rgb = card_renderer.render_frame(6.8, duration=9.6, card_mode=True)
    from PIL import Image
    card_path = OUT_DIR / "orthosphere_social_card.png"
    Image.fromarray(card_rgb, mode="RGB").save(card_path, optimize=True)
    print(f"  Saved {card_path} ({card_path.stat().st_size / 1024:.1f} KB)")

    # 2. Render 9.6s @ 30fps (288 frames) at 1920x1080 -> H.264 MP4
    fps = 30
    duration = 9.6
    n_frames = int(round(fps * duration))
    mp4_path = OUT_DIR / "orthosphere_social.mp4"
    print(f"Rendering {n_frames} frames (1920x1080 @ {fps}fps) -> {mp4_path.name}...")

    vid_renderer = VectorSocialRenderer(1920, 1080)
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    for i in range(n_frames):
        buf = vid_renderer.render_frame(i / fps, duration=duration, card_mode=False)
        proc.stdin.write(buf.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg MP4 failed: {err.decode()}")
    print(f"  Saved {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")

    # 3. Convert MP4 -> crisp palette-optimized 960x540 looping GIF (< 5 MB)
    gif_path = OUT_DIR / "orthosphere_social.gif"
    print(f"Encoding palette-optimized GIF (960x540 @ 18fps) -> {gif_path.name}...")
    gif_cmd = [
        "ffmpeg", "-y", "-i", str(mp4_path),
        "-vf", "fps=18,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0",
        str(gif_path),
    ]
    res = subprocess.run(gif_cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg GIF failed: {res.stderr.decode()}")
    print(f"  Saved {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")

    # 4. Extract 4 QA keyframes directly from the actual encoded .mp4 via ffmpeg
    if args.keyframes:
        kf_dir = Path("/tmp/web_v2_preview")
        kf_dir.mkdir(parents=True, exist_ok=True)
        for name, ts in [
            ("v9_social_01_init3.png", "0.30"),
            ("v9_social_02_m4_enter.png", "4.75"),
            ("v9_social_03_all4.png", "6.80"),
            ("v9_social_04_m4_exit.png", "8.40"),
        ]:
            out_kf = kf_dir / name
            subprocess.run(
                ["ffmpeg", "-y", "-ss", ts, "-i", str(mp4_path), "-frames:v", "1", str(out_kf)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"  Extracted MP4 keyframe {out_kf}")


if __name__ == "__main__":
    main()
