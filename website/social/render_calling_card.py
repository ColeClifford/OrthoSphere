#!/usr/bin/env python3
"""Render the Field Notebook Calling Card (NO. 01) for OrthoSphere.

Follows STYLE_GUIDE.md Section 5 — Warm Midori dot-grid paper, faint archival
margin rule, tilted vermilion lab stamp (C. CLIFFORD · NO. 01), minimal serif
title + 6-word tagline, and open text-free OrthoSphere rigid-rotation geometry.

Outputs:
  - website/social/orthosphere_og_card.png         (1200x630, 1.91:1 OG/Slack/X unfurl)
  - website/social/orthosphere_github_preview.png  (1280x640, 2:1 GitHub social preview)
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib.transforms as transforms
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

PAPER = "#FAF7F0"
DOT_COL = "#D5CEBE"
MARGIN_COL = "#E4C6BC"
INK = "#1A1917"
INK_SEC = "#524F49"
INK_MUTED = "#7C776D"

BLUE = "#0066A6"
TEAL = "#0F8A6B"
AMBER = "#D98A00"
SLATE = "#334155"
VERMILION = "#D6401B"
LANDMARK = "#E11D48"


def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _sphere_grid_3x3(half_span: float = 0.42) -> tuple[np.ndarray, list[tuple[int, int]]]:
    vals = [-half_span, 0.0, half_span]
    pts = []
    for v in vals:
        for u in vals:
            p = np.array([u, v, 1.0], dtype=float)
            pts.append(p / np.linalg.norm(p))
    edges = []
    for r in range(3):
        for c in range(3):
            idx = r * 3 + c
            if c < 2:
                edges.append((idx, idx + 1))
            if r < 2:
                edges.append((idx, idx + 3))
    return np.array(pts), edges


def _draw_shaded_sphere(ax, cx: float, cy: float, radius: float, *, tint_rgb=(0.94, 0.96, 0.99), edge_col="#CBD5E1", zorder: float = 3.0) -> None:
    """Smooth radial shaded 3D-feel sphere rendered onto a crisp masked image patch."""
    n = 180
    yy, xx = np.mgrid[-1:1:complex(0, n), -1:1:complex(0, n)]
    rr2 = xx * xx + yy * yy
    mask = rr2 <= 1.0
    zz = np.sqrt(np.clip(1.0 - rr2, 0.0, 1.0))

    # Soft studio light from upper-left
    lx, ly, lz = -0.38, 0.42, 0.82
    ndotl = np.clip(xx * lx + yy * ly + zz * lz, 0.0, 1.0)
    spec = np.power(np.clip(ndotl, 0.0, 1.0), 10.0) * 0.20

    rgba = np.zeros((n, n, 4), dtype=float)
    base = np.array(tint_rgb)
    shade = 0.78 + 0.24 * ndotl
    for ch in range(3):
        rgba[:, :, ch] = np.clip(base[ch] * shade + spec, 0.0, 1.0)
    # Anti-aliased edge alpha
    alpha = np.clip((1.0 - np.sqrt(rr2)) * 28.0, 0.0, 1.0)
    rgba[:, :, 3] = np.where(mask, alpha, 0.0)

    ax.imshow(
        rgba,
        extent=(cx - radius, cx + radius, cy - radius, cy + radius),
        origin="lower",
        interpolation="bilinear",
        zorder=zorder,
    )
    # Subtle equator & meridian hairlines
    th = np.linspace(0, math.pi, 60)
    ax.plot(cx + radius * np.cos(th), cy - radius * 0.22 * np.sin(th), color="#94A3B8", lw=0.75, alpha=0.32, zorder=zorder + 0.1)
    ax.plot(cx + radius * 0.24 * np.sin(th), cy + radius * np.cos(th), color="#94A3B8", lw=0.75, alpha=0.32, zorder=zorder + 0.1)
    ax.add_patch(Circle((cx, cy), radius, facecolor="none", edgecolor=edge_col, lw=1.2, zorder=zorder + 0.2))


def _draw_lattice(ax, cx: float, cy: float, radius: float, R: np.ndarray, col: str, *, lw: float = 2.0, dot_r: float = 0.045, offset=(0.0, 0.0), landmark_col: str | None = LANDMARK, zorder: float = 6.0) -> None:
    pts3, edges = _sphere_grid_3x3(0.42)
    rot_pts = (R @ pts3.T).T
    xs = cx + offset[0] + rot_pts[:, 0] * radius
    ys = cy + offset[1] + rot_pts[:, 1] * radius

    for i, j in edges:
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=col, lw=lw, solid_capstyle="round", alpha=0.92, zorder=zorder)
    for k in range(len(xs)):
        is_lm = (k == 8) and (landmark_col is not None)
        c = landmark_col if is_lm else col
        r = dot_r * (1.35 if is_lm else 1.0)
        ax.add_patch(Circle((xs[k], ys[k]), r, facecolor=c, edgecolor="#FFFFFF", lw=0.9, zorder=zorder + 0.4))


def _draw_orthosphere_glyph(ax, cx: float, cy: float) -> None:
    """Open, text-free OrthoSphere hero: central locked shared sphere + 4 orbiting rotated modality globes."""
    R_main = 1.46
    # Teal locked outer halo signifying 0.0% drift & exact rigid alignment
    ax.add_patch(Circle((cx, cy), R_main + 0.17, facecolor="none", edgecolor=TEAL, lw=2.3, alpha=0.45, zorder=2.5))
    ax.add_patch(Circle((cx, cy), R_main + 0.27, facecolor="none", edgecolor=TEAL, lw=1.0, linestyle=(0, (4, 3)), alpha=0.40, zorder=2.5))

    _draw_shaded_sphere(ax, cx, cy, R_main, tint_rgb=(0.94, 0.96, 0.99), edge_col="#94A3B8", zorder=3.0)

    # Aligned 3x3 rigid lattices from all 4 modalities snapped cleanly onto the central sphere
    R_target = _rot_xyz(0.08, -0.06, 0.0)
    offsets = [(-0.020, 0.020), (0.020, -0.020), (0.020, 0.020), (-0.020, -0.020)]
    cols = [BLUE, TEAL, AMBER, SLATE]
    for col, off in zip(cols, offsets):
        _draw_lattice(ax, cx, cy, R_main * 0.92, R_target, col, lw=2.2, dot_r=0.052, offset=off, landmark_col=None, zorder=5.0)
    # Single crisp top coral landmark dot on upper-right corner of the aligned lattice
    pts3, _ = _sphere_grid_3x3(0.42)
    lm_pt = R_target @ pts3[8]
    ax.add_patch(Circle((cx + lm_pt[0] * R_main * 0.92, cy + lm_pt[1] * R_main * 0.92), 0.088, facecolor=LANDMARK, edgecolor="#FFFFFF", lw=1.6, zorder=6.5))

    # 4 corner modality spheres (each rigidly rotated at its own natural orientation!)
    satellites = [
        # (dx, dy, color, (rx, ry, rz))
        (-2.50, 1.72, BLUE, (0.20, -0.15, 0.62)),      # Vision (M1)
        (-2.50, -1.72, TEAL, (-0.18, 0.22, -0.48)),    # Text (M2)
        (2.50, 1.72, AMBER, (0.16, 0.24, -0.74)),      # Audio (M3)
        (2.50, -1.72, SLATE, (-0.22, -0.16, 0.35)),    # +3D (M4)
    ]
    R_sat = 0.62
    for dx, dy, col, angles in satellites:
        sx, sy = cx + dx, cy + dy
        _draw_shaded_sphere(ax, sx, sy, R_sat, tint_rgb=(0.96, 0.97, 0.98), edge_col="#CBD5E1", zorder=3.5)
        _draw_lattice(ax, sx, sy, R_sat * 0.92, _rot_xyz(*angles), col, lw=1.45, dot_r=0.034, landmark_col=LANDMARK, zorder=5.5)

        # Clean crisp arrow pointing inward from satellite to central sphere
        dist = math.hypot(dx, dy)
        ux, uy = -dx / dist, -dy / dist
        p0 = (sx + ux * (R_sat + 0.14), sy + uy * (R_sat + 0.14))
        p1 = (cx - ux * (R_main + 0.35), cy - uy * (R_main + 0.35))
        ax.add_patch(
            FancyArrowPatch(
                p0, p1,
                arrowstyle="-|>,head_length=6.8,head_width=4.2",
                color=col, linewidth=2.3, alpha=0.88, zorder=4.5,
            )
        )


def render_card(out_path: Path, width_px: int, height_px: int) -> None:
    dpi = 100
    H = 6.30
    W = H * (width_px / height_px)

    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_facecolor(PAPER)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]

    # Millimeter dot grid
    xs = np.arange(0.35, W - 0.20, 0.35)
    ys = np.arange(0.35, H - 0.20, 0.35)
    gx, gy = np.meshgrid(xs, ys)
    ax.scatter(gx.ravel(), gy.ravel(), s=2.2, color=DOT_COL, alpha=0.75, linewidths=0, zorder=1)

    # Delicate archival left margin line
    ax.plot([0.55, 0.55], [0.0, H], color=MARGIN_COL, linewidth=1.2, alpha=0.85, zorder=1.5)

    # Tilted vermilion collectible lab stamp (NO. 01)
    stamp_cx, stamp_cy = 1.98, 5.42
    stamp_box = FancyBboxPatch(
        (stamp_cx - 1.08, stamp_cy - 0.27), 2.16, 0.54,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="none", edgecolor=VERMILION, linewidth=1.8, alpha=0.86, zorder=5,
    )
    rot = transforms.Affine2D().rotate_deg_around(stamp_cx, stamp_cy, 2.2) + ax.transData
    stamp_box.set_transform(rot)
    ax.add_patch(stamp_box)
    ax.text(
        stamp_cx, stamp_cy, "C. CLIFFORD · NO. 01",
        ha="center", va="center", fontsize=10.5, family="Menlo", fontweight="bold",
        color=VERMILION, alpha=0.88, rotation=2.2, zorder=6,
    )

    # Minimal editorial title + 6-word tagline
    ax.text(0.88, 3.62, "OrthoSphere", ha="left", va="center", fontsize=43, family="Georgia", color=INK, zorder=6)
    ax.text(
        0.90, 2.78,
        "Aligning modalities by\nrotating, not warping.",
        ha="left", va="top", fontsize=18.0, family="Avenir Next", color=INK_SEC, linespacing=1.32, zorder=6,
    )
    ax.text(0.90, 0.62, "coleclifford.github.io/OrthoSphere", ha="left", va="center", fontsize=10.2, family="Menlo", color=INK_MUTED, zorder=6)

    # Open right-side signature visual
    glyph_cx = 8.48 if W < 12.3 else 8.82
    _draw_orthosphere_glyph(ax, glyph_cx, 3.16)

    fig.savefig(out_path, dpi=dpi, facecolor=PAPER)
    plt.close(fig)
    print(f"Saved {out_path} ({width_px}x{height_px}, {out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    render_card(OUT_DIR / "orthosphere_og_card.png", 1200, 630)
    render_card(OUT_DIR / "orthosphere_github_preview.png", 1280, 640)


if __name__ == "__main__":
    main()
