#!/usr/bin/env python3
"""Render Social Visual #2: O(M^2) Pairwise Explosion vs. O(M) Shared Sphere (M = 2 -> 32).

Pure-white minimalist 16:9 vector animation matching Visual #1's exact palette & typography.
All timing and parameter ratios are loaded live from results/gpu_scaling_bench.json.

Outputs:
  - website/social/orthosphere_scaling.mp4       (1920x1080, H.264 yuv420p, 30fps, 9.0s loop, <5 MB)
  - website/social/orthosphere_scaling.gif       (960x540, 18fps palette-optimized looping GIF, <5 MB)
  - website/social/orthosphere_scaling_card.png  (1600x900 high-res static preview card at M=32)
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
from matplotlib.patches import Circle
import numpy as np
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
SCALING_JSON = REPO_ROOT / "results" / "gpu_scaling_bench.json"

HEX_CHARCOAL = "#3F3F46"
HEX_MUTED = "#71717A"
HEX_RULE = "#E5E7EB"
HEX_BLUE = "#0066A6"
HEX_TEAL = "#0F8A6B"
HEX_VERMILION = "#D63A22"

RGB_SLATE = np.array([100, 116, 139]) / 255.0
RGB_CHARCOAL = np.array([63, 63, 70]) / 255.0
RGB_BLUE = np.array([0, 102, 166]) / 255.0
RGB_TEAL = np.array([15, 138, 107]) / 255.0
RGB_VERMILION = np.array([214, 58, 34]) / 255.0


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def load_verified_scaling() -> dict[int, dict[str, float]]:
    raw = json.loads(SCALING_JSON.read_text())
    out: dict[int, dict[str, float]] = {}
    for m_str in ("2", "4", "8", "16", "32"):
        m = int(m_str)
        s = raw["high_m_scaling"][m_str]["summary"]
        pw = s["Pairwise-CLIP-DualHead"]
        on = s["OrthoSphere-Online-GPU"]
        pw_t = float(pw["train_wall_sec"]["mean"])
        on_t = float(on["train_wall_sec"]["mean"])
        pw_p = float(pw["n_params"]["mean"])
        on_p = float(on["n_params"]["mean"])
        out[m] = {
            "pairs": m * (m - 1) // 2,
            "pw_time": pw_t,
            "on_time": on_t,
            "speedup": pw_t / on_t,
            "param_ratio": pw_p / on_p,
        }
    return out


def bit_reversed_angles(max_m: int = 32) -> np.ndarray:
    """Order 32 equally-spaced circle angles so M=2, 4, 8, 16, 32 are nested prefixes!

    Existing modality nodes stay completely motionless while each doubling inserts
    new nodes symmetrically halfway between existing ones.
    """
    # Generation 0 (M=2): 0, pi
    # Generation 1 (M=4): +pi/2, 3pi/2
    # Generation 2 (M=8): odd multiples of pi/4 ...
    angles = [0.0, math.pi]
    step = math.pi / 2.0
    while len(angles) < max_m:
        gen = []
        a = step
        while a < 2.0 * math.pi - 1e-9:
            gen.append(a)
            a += 2.0 * step
        angles.extend(gen)
        step /= 2.0
    # Offset by +pi/2 so M=2 sits cleanly left-right or top-bottom (0 and pi -> horizontal!)
    return np.array(angles[:max_m], dtype=np.float64)


def make_sphere_rgba(res: int, tint_rgb: tuple[float, float, float], rim_rgb: tuple[float, float, float]) -> np.ndarray:
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    dx = (xx - (res - 1) / 2.0) / (res * 0.492)
    dy = (yy - (res - 1) / 2.0) / (res * 0.492)
    r = np.sqrt(dx * dx + dy * dy)
    lx, ly = -0.34, -0.36
    glow = np.clip(1.0 - np.sqrt((dx - lx) ** 2 + (dy - ly) ** 2) / 1.45, 0.0, 1.0) ** 1.6
    fresnel = np.clip(r, 0.0, 1.0) ** 2.4

    rgba = np.zeros((res, res, 4), dtype=np.float32)
    for c in range(3):
        base = tint_rgb[c] * (0.72 + 0.28 * glow) + 1.0 * (0.28 * glow)
        rgba[:, :, c] = np.clip(base * (1.0 - 0.30 * fresnel) + rim_rgb[c] * (0.30 * fresnel), 0.0, 1.0)
    edge_aa = np.clip((1.0 - r) * (res * 0.22), 0.0, 1.0)
    rgba[:, :, 3] = np.where(r <= 1.01, (0.56 + 0.26 * fresnel) * edge_aa, 0.0)
    return rgba


class ScalingSocialRenderer:
    """16:9 vector renderer (logical coords x in [0, 16], y in [0, 9])."""

    def __init__(self, width: int = 1920, height: int = 1080):
        self.W = width
        self.H = height
        self.dpi = 120
        self.fig_w = width / self.dpi
        self.fig_h = height / self.dpi

        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]

        self.stats = load_verified_scaling()
        self.angles = bit_reversed_angles(32)
        self.sph_hub = make_sphere_rgba(512, (0.86, 0.935, 0.985), (0.52, 0.75, 0.90))

    def _stage_state(self, t_sec: float, card_mode: bool) -> tuple[int, int, float, float]:
        """Return (prev_m, curr_m, blend_0_1, reset_fade_0_1).

        Timeline (9.0s seamless loop):
          0.00 -> 0.90: M = 2 hold
          0.90 -> 2.15: M = 2 -> 4 (grow 0.65s + hold 0.60s)
          2.15 -> 3.45: M = 4 -> 8
          3.45 -> 4.85: M = 8 -> 16
          4.85 -> 6.30: M = 16 -> 32
          6.30 -> 8.25: M = 32 crisp final hold (1.95s)
          8.25 -> 9.00: smooth seamless dissolve back to M = 2
        """
        if card_mode:
            return 32, 32, 1.0, 0.0
        if t_sec < 0.90:
            return 2, 2, 1.0, 0.0
        if t_sec < 2.15:
            return 2, 4, ease_out_cubic((t_sec - 0.90) / 0.65), 0.0
        if t_sec < 3.45:
            return 4, 8, ease_out_cubic((t_sec - 2.15) / 0.68), 0.0
        if t_sec < 4.85:
            return 8, 16, ease_out_cubic((t_sec - 3.45) / 0.72), 0.0
        if t_sec < 6.30:
            return 16, 32, ease_out_cubic((t_sec - 4.85) / 0.78), 0.0
        if t_sec < 8.25:
            return 32, 32, 1.0, 0.0
        # Seamless reset: dissolve extra nodes 2..31 cleanly back to M=2
        rf = ease_in_out((t_sec - 8.25) / 0.75)
        return 2, 32, 1.0 - rf, rf

    def render_frame(self, t_sec: float, card_mode: bool = False) -> np.ndarray:
        prev_m, curr_m, blend, reset_f = self._stage_state(t_sec, card_mode)

        # Effective continuous M for smooth color/metric interpolation
        m_eff = lerp(float(prev_m), float(curr_m), blend)
        m_display = curr_m if blend > 0.35 else prev_m
        if reset_f > 0.55:
            m_display = 2
        log_prog = clamp((math.log2(max(2.0, m_eff)) - 1.0) / 4.0)  # 0 at M=2, 1 at M=32

        fig = plt.figure(figsize=(self.fig_w, self.fig_h), dpi=self.dpi, facecolor="#FFFFFF")
        ax = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
        ax.set_xlim(0.0, 16.0)
        ax.set_ylim(0.0, 9.0)
        ax.set_aspect("equal")
        ax.axis("off")

        # 1. Center vertical hairline divider (breaks cleanly behind M counter)
        ax.plot([8.0, 8.0], [1.05, 7.25], color=HEX_RULE, lw=1.1, zorder=0)
        ax.plot([8.0, 8.0], [7.98, 8.55], color=HEX_RULE, lw=1.1, zorder=0)

        # 2. Panel Headers (exact visual twin of Visual #1)
        ax.text(4.0, 8.32, "Pairwise Alignment · O(M²) Pairs", ha="center", va="center", fontsize=19, fontweight="semibold", color=HEX_CHARCOAL)
        ax.text(12.0, 8.32, "OrthoSphere · O(M) Shared Sphere", ha="center", va="center", fontsize=19, fontweight="semibold", color=HEX_BLUE)

        # Clean quiet centered M counter (zero pill box!)
        ax.text(8.0, 7.62, f"M = {m_display} modalities", ha="center", va="center", fontsize=13.5, fontweight="semibold", color=HEX_CHARCOAL)

        # Ring geometry
        lcx, lcy = 4.0, 4.66
        rcx, rcy = 12.0, 4.66
        R_ring = 2.28
        R_hub = 0.90

        # Subtle outer guide circle on both panels
        ax.add_patch(Circle((lcx, lcy), R_ring, facecolor="none", edgecolor="#EFEFF2", lw=1.0, zorder=1))
        ax.add_patch(Circle((rcx, rcy), R_ring, facecolor="none", edgecolor="#E6F1F9", lw=1.0, zorder=1))

        # Per-node alpha (existing nodes 0..prev_m-1 = 1.0; newly entering prev_m..curr_m-1 = blend)
        node_alphas = np.zeros(32, dtype=np.float64)
        node_alphas[:prev_m] = 1.0
        if curr_m > prev_m:
            node_alphas[prev_m:curr_m] = blend

        active_idx = np.where(node_alphas > 0.01)[0]
        xs_unit = np.cos(self.angles)
        ys_unit = np.sin(self.angles)

        # ==================== LEFT PANEL: O(M^2) PAIRWISE WEB ====================
        # Smooth color progression: slate -> vermilion as pairs explode 1 -> 496
        web_rgb = (1.0 - log_prog) * RGB_SLATE + log_prog * RGB_VERMILION
        # Adaptive linewidth & opacity so K_32 looks visibly dense & tangled without muddying into solid black
        edge_lw = lerp(2.6, 0.88, log_prog)
        edge_base_a = lerp(0.82, 0.34, log_prog)

        segs_l = []
        cols_l = []
        n_act = len(active_idx)
        for a_i in range(n_act):
            i = active_idx[a_i]
            xi, yi = lcx + R_ring * xs_unit[i], lcy + R_ring * ys_unit[i]
            for a_j in range(a_i + 1, n_act):
                j = active_idx[a_j]
                xj, yj = lcx + R_ring * xs_unit[j], lcy + R_ring * ys_unit[j]
                ea = min(node_alphas[i], node_alphas[j]) * edge_base_a
                segs_l.append([(xi, yi), (xj, yj)])
                cols_l.append((*web_rgb, ea))

        if segs_l:
            ax.add_collection(LineCollection(segs_l, colors=cols_l, linewidths=edge_lw, capstyle="round", zorder=2))

        # Left modality nodes
        node_sz = lerp(115.0, 44.0, log_prog)
        for i in active_idx:
            a = node_alphas[i]
            px, py = lcx + R_ring * xs_unit[i], lcy + R_ring * ys_unit[i]
            ax.scatter([px], [py], s=node_sz * (0.6 + 0.4 * a), color=[(*web_rgb, a)], edgecolors=[(1.0, 1.0, 1.0, a)], linewidths=1.4, zorder=5)

        # ==================== RIGHT PANEL: O(M) SHARED SPHERE ====================
        # Translucent pale-blue shared sphere at center
        ext = [rcx - R_hub, rcx + R_hub, rcy - R_hub, rcy + R_hub]
        ax.imshow(self.sph_hub, extent=ext, origin="upper", alpha=0.96, zorder=3, interpolation="bilinear")
        tt = np.linspace(0, 2 * math.pi, 100)
        ax.plot(rcx + R_hub * np.cos(tt), rcy + R_hub * 0.28 * np.sin(tt), color="#8CC0E6", lw=0.75, alpha=0.45, zorder=4)
        ax.plot(rcx + R_hub * 0.30 * np.cos(tt), rcy + R_hub * np.sin(tt), color="#8CC0E6", lw=0.75, alpha=0.35, zorder=4)
        ax.add_patch(Circle((rcx, rcy), R_hub, facecolor="none", edgecolor="#7BB5E0", lw=1.3, alpha=0.88, zorder=4))
        ax.text(rcx, rcy, "Shared\nSphere", ha="center", va="center", fontsize=11.0, fontweight="semibold", color=HEX_BLUE, alpha=0.85, zorder=5)

        # Clean spokes (ONLY M spokes, 1 per modality!)
        spoke_lw = lerp(2.5, 1.45, log_prog)
        segs_r = []
        cols_r = []
        for i in active_idx:
            a = node_alphas[i]
            # Animate new spokes growing smoothly from outer node into the shared sphere!
            grow = a if i >= prev_m else 1.0
            ox, oy = rcx + R_ring * xs_unit[i], rcy + R_ring * ys_unit[i]
            ix = rcx + lerp(R_ring, R_hub + 0.04, grow) * xs_unit[i]
            iy = rcy + lerp(R_ring, R_hub + 0.04, grow) * ys_unit[i]
            segs_r.append([(ox, oy), (ix, iy)])
            cols_r.append((*RGB_BLUE, 0.72 * a))

        if segs_r:
            ax.add_collection(LineCollection(segs_r, colors=cols_r, linewidths=spoke_lw, capstyle="round", zorder=2))

        # Right outer nodes + crisp teal contact dots on the sphere rim
        for i in active_idx:
            a = node_alphas[i]
            ox, oy = rcx + R_ring * xs_unit[i], rcy + R_ring * ys_unit[i]
            ax.scatter([ox], [oy], s=node_sz * (0.6 + 0.4 * a), color=[(*RGB_BLUE, a)], edgecolors=[(1.0, 1.0, 1.0, a)], linewidths=1.4, zorder=6)
            if a > 0.75:
                rx, ry = rcx + (R_hub + 0.01) * xs_unit[i], rcy + (R_hub + 0.01) * ys_unit[i]
                ax.scatter([rx], [ry], s=14.0, color=[(*RGB_TEAL, (a - 0.75) * 4.0 * 0.9)], edgecolors="none", zorder=6)

        # ==================== MINIMAL VERIFIED BOTTOM READOUTS ====================
        st_prev = self.stats[prev_m]
        st_curr = self.stats[curr_m]
        pairs_disp = int(round(lerp(st_prev["pairs"], st_curr["pairs"], blend)))
        maps_disp = int(round(m_eff))
        pw_t = lerp(st_prev["pw_time"], st_curr["pw_time"], blend)
        on_t = lerp(st_prev["on_time"], st_curr["on_time"], blend)
        speedup = pw_t / max(0.01, on_t)
        pratio = lerp(st_prev["param_ratio"], st_curr["param_ratio"], blend)

        pair_word = "pair" if pairs_disp == 1 else "pairs"
        left_top_col = tuple((1.0 - log_prog) * RGB_CHARCOAL + log_prog * RGB_VERMILION)
        ax.text(4.0, 1.62, f"{pairs_disp} {pair_word}", ha="center", va="center", fontsize=16.5, fontweight="semibold", color=left_top_col)
        ax.text(4.0, 1.16, f"Dual-head GPU: {pw_t:.1f} s · {pratio:.0f}× params", ha="center", va="center", fontsize=12.5, fontweight="medium", color=left_top_col if log_prog > 0.45 else HEX_MUTED)

        ax.text(12.0, 1.62, f"{maps_disp} sphere maps", ha="center", va="center", fontsize=16.5, fontweight="semibold", color=HEX_BLUE)
        ax.text(12.0, 1.16, f"OrthoSphere GPU: {on_t:.1f} s · {speedup:.0f}× faster", ha="center", va="center", fontsize=12.5, fontweight="medium", color=HEX_TEAL)

        # Quiet verified footnote
        ax.text(8.0, 0.48, "Measured on NVIDIA RTX A6000 (d = 256, 3-seed mean)", ha="center", va="center", fontsize=10.5, color=HEX_MUTED)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].copy()
        plt.close(fig)
        return buf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes", action="store_true", help="Extract M=4, M=16, M=32 keyframes from MP4")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Static High-Res Social Card (1600x900 at M=32)
    print("Rendering 1600x900 static scaling card (M=32)...")
    card_renderer = ScalingSocialRenderer(1600, 900)
    card_rgb = card_renderer.render_frame(7.2, card_mode=True)
    card_path = OUT_DIR / "orthosphere_scaling_card.png"
    Image.fromarray(card_rgb, mode="RGB").save(card_path, optimize=True)
    print(f"  Saved {card_path} ({card_path.stat().st_size / 1024:.1f} KB)")

    # 2. Render 9.0s @ 30fps (270 frames) at 1920x1080 -> H.264 MP4
    fps = 30
    duration = 9.0
    n_frames = int(round(fps * duration))
    mp4_path = OUT_DIR / "orthosphere_scaling.mp4"
    print(f"Rendering {n_frames} frames (1920x1080 @ {fps}fps) -> {mp4_path.name}...")

    vid_renderer = ScalingSocialRenderer(1920, 1080)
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
        buf = vid_renderer.render_frame(i / fps, card_mode=False)
        proc.stdin.write(buf.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg MP4 failed: {err.decode()}")
    print(f"  Saved {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")

    # 3. Convert MP4 -> palette-optimized 960x540 looping GIF (< 5 MB)
    gif_path = OUT_DIR / "orthosphere_scaling.gif"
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

    # 4. Extract M=4, M=16, M=32 keyframes straight from the encoded MP4
    if args.keyframes:
        kf_dir = Path("/tmp/web_v2_preview")
        kf_dir.mkdir(parents=True, exist_ok=True)
        for name, ts in [
            ("scaling_01_m4.png", "1.80"),
            ("scaling_02_m16.png", "4.40"),
            ("scaling_03_m32.png", "7.20"),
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
