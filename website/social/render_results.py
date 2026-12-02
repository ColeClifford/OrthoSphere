#!/usr/bin/env python3
"""Render Social Visual #4 (v7) — Converged Wide Stiefel (d*=256) & Byte-Matched Zero-SVD CumNS.

Pure-white #FFFFFF minimalist 16:9 vector rendering matching Visuals #1-#3.
Loads ALL verified RTX A6000 5-seed mean metrics live from:
  - results/gpu_v7_offline_converged.json
  - results/gpu_v7_third_dataset.json
  - results/gpu_v7_streaming_fair.json

Outputs:
  - website/social/orthosphere_results.mp4       (1920x1080, H.264 yuv420p, 30fps, 8.5s loop, <5 MB)
  - website/social/orthosphere_results.gif       (960x540, 18fps palette-optimized looping GIF, <5 MB)
  - website/social/orthosphere_results_card.png  (1600x900 high-res static preview card)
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
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
OFF_JSON = REPO_ROOT / "results" / "gpu_v7_offline_converged.json"
VGG_JSON = REPO_ROOT / "results" / "gpu_v7_third_dataset.json"
STR8_JSON = REPO_ROOT / "results" / "gpu_v8_streaming_upgrades.json"
V9_JSON = REPO_ROOT / "results" / "gpu_v9_technical_audit.json"

# Minimalist palette on pure #FFFFFF canvas (matched to Visuals #1-#3)
HEX_INK = "#18181B"
HEX_CHARCOAL = "#3F3F46"
HEX_MUTED = "#71717A"
HEX_RULE = "#E5E7EB"
HEX_AXIS = "#D4D4D8"

HEX_BLUE = "#0072B2"       # OrthoSphere primary
HEX_TEAL = "#0F8A6B"       # OrthoSphere breakthrough / delta / frontier
HEX_VERMILION = "#D55E00"  # Contrastive / Reservoir baseline
HEX_VERM_SOFT = "#E39B7E"  # CLIP-Shared / FIFO baseline
HEX_SLATE = "#64748B"      # Periodic SVD / GPA baseline
HEX_GRAY_BAR = "#CBD5E1"   # Secondary baseline bar


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def load_verified_v7_results() -> dict:
    """Load every single v9 n=5 metric strictly from verified RTX A6000 JSON files."""
    off = json.loads(OFF_JSON.read_text(encoding="utf-8"))
    vgg = json.loads(VGG_JSON.read_text(encoding="utf-8"))
    s8 = json.loads(STR8_JSON.read_text(encoding="utf-8"))
    v9 = json.loads(V9_JSON.read_text(encoding="utf-8"))

    # 1. VGGSound Converged Offline (306 classes, single val-selected d*=256)
    vg_fa = vgg["offline_converged"]["full_alignment"]["summary"]
    vg_br = vgg["offline_converged"]["indirect_bridge"]["summary"]
    vg_hp = vgg["offline_converged"]["hot_plug_frozen"]["summary"]

    vgg_off = {
        "zs_winf": float(vg_fa["OrthoSphere-Wide-InfoNCE (d=256)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        "zs_wqr": float(vg_fa["OrthoSphere-Wide-QR (d=256)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        "zs_centro": float(vg_fa["CentroBind (d=256)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        "zs_clip": float(vg_fa["CLIP-Shared (d=256)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        "br_wqr": float(vg_br["OrthoSphere-Wide-QR (d=256)"]["mean_av_R@1"]["mean"]) * 100.0,
        "br_winf": float(vg_br["OrthoSphere-Wide-InfoNCE (d=256)"]["mean_av_R@1"]["mean"]) * 100.0,
        "br_centro": float(vg_br["CentroBind (d=256)"]["mean_av_R@1"]["mean"]) * 100.0,
        "br_clip": float(vg_br["CLIP-Shared (d=256)"]["mean_av_R@1"]["mean"]) * 100.0,
        "hp_winf": float(vg_hp["OrthoSphere-Wide-InfoNCE (d=256)"]["new_audio_zs_Top@1"]["mean"]) * 100.0,
        "hp_clip": float(vg_hp["CLIP-Shared (d=256)"]["new_audio_zs_Top@1"]["mean"]) * 100.0,
    }

    # 2. ModelNet40-Full Converged Offline (d*=256, 1,500 steps, deduplicated 40-class loss)
    mn_fa = off["modelnet40_full"]["full_alignment"]["summary"]
    mn_hp = off["modelnet40_full"]["hot_plug_frozen"]["summary"]
    mn40_off = {
        "zs_os": float(mn_fa["OrthoSphere-Wide-InfoNCE (d=256)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        "zs_clip": float(mn_fa["CLIP-Shared (d=256)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        "hp_os": float(mn_hp["OrthoSphere-Wide-InfoNCE (d=256)"]["new_mod_zs_Top@1"]["mean"]) * 100.0,
        "hp_clip": float(mn_hp["CLIP-Shared (d=256)"]["new_mod_zs_Top@1"]["mean"]) * 100.0,
        "lp_os": float(mn_fa["OrthoSphere-Wide-InfoNCE (d=256)"]["ws_mean_linprobe"]["mean"]) * 100.0,
        "lp_clip": float(mn_fa["CLIP-Shared (d=256)"]["ws_mean_linprobe"]["mean"]) * 100.0,
        "knn_os": float(mn_fa["OrthoSphere-Wide-InfoNCE (d=256)"]["mean_intra_knn10"]["mean"]) * 100.0,
        "knn_clip": float(mn_fa["CLIP-Shared (d=256)"]["mean_intra_knn10"]["mean"]) * 100.0,
    }

    # 3. Oracle-Free no-gt & Exact Strict-FP32 gesvd Streaming (ModelNet40-Full & VGGSound)
    sm8 = s8["modelnet40_v8"]["summary"]
    g_mn = v9["part1_svd_strict_fp32_audit"]["streaming_strict_fp32_gesvd"]["modelnet40_full"]["summary"]
    n_mn = v9["part3_nogt_and_drift_sw_audit"]["nogt_contrastive_fair"]["modelnet40_full"]["summary"]
    stream_mn = {
        "cumns_nogt": (
            float(sm8["CumNS-PR (Wide d=256, grel=1e-3, no-gt)"]["stream_wall_sec"]["mean"]),
            float(sm8["CumNS-PR (Wide d=256, grel=1e-3, no-gt)"]["final_avg_zs_Top@1"]["mean"]) * 100.0,
        ),
        "cumns_meta_t": float(sm8["CumNS-PR (Wide d=256, grel=1e-3, meta)"]["stream_wall_sec"]["mean"]),
        "svd_wide": (
            float(g_mn["Online-GPA (Wide d=256, gesvd, K=50)"]["stream_wall_sec"]["mean"]),
            float(g_mn["Online-GPA (Wide d=256, gesvd, K=50)"]["final_avg_zs_Top@1"]["mean"]) * 100.0,
        ),
        "svd_full_sp": (
            float(g_mn["Online-GPA (Full d=768, gesvd, K=50)"]["stream_wall_sec"]["mean"])
            / float(sm8["CumNS-PR (Full d=768, grel=1e-3, meta)"]["stream_wall_sec"]["mean"])
        ),
        "res256_nogt": (
            float(n_mn["Online-Contrastive-AdamW (Res.256, d=256, no-gt)"]["stream_wall_sec"]["mean"]),
            float(n_mn["Online-Contrastive-AdamW (Res.256, d=256, no-gt)"]["final_avg_zs_Top@1"]["mean"]) * 100.0,
        ),
        "fifo64_nogt": (
            float(n_mn["Online-Contrastive-AdamW (FIFO Q=64, d=256, no-gt)"]["stream_wall_sec"]["mean"]),
            float(n_mn["Online-Contrastive-AdamW (FIFO Q=64, d=256, no-gt)"]["final_avg_zs_Top@1"]["mean"]) * 100.0,
        ),
    }

    sv8 = s8["vggsound_v8"]["summary"]
    g_vg = v9["part1_svd_strict_fp32_audit"]["streaming_strict_fp32_gesvd"]["vggsound"]["summary"]
    n_vg = v9["part3_nogt_and_drift_sw_audit"]["nogt_contrastive_fair"]["vggsound"]["summary"]
    stream_vg = {
        "cumns_nogt": (
            float(sv8["CumNS-PR (Wide d=256, grel=1e-3, no-gt)"]["stream_wall_sec"]["mean"]),
            float(sv8["CumNS-PR (Wide d=256, grel=1e-3, no-gt)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        ),
        "cumns_meta_t": float(sv8["CumNS-PR (Wide d=256, grel=1e-3, meta)"]["stream_wall_sec"]["mean"]),
        "svd_wide": (
            float(g_vg["Online-GPA (Wide d=256, gesvd, K=50)"]["stream_wall_sec"]["mean"]),
            float(g_vg["Online-GPA (Wide d=256, gesvd, K=50)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        ),
        "svd_full_sp": (
            float(g_vg["Online-GPA (Full d=768, gesvd, K=50)"]["stream_wall_sec"]["mean"])
            / float(sv8["CumNS-PR (Full d=768, grel=1e-3, meta)"]["stream_wall_sec"]["mean"])
        ),
        "res256_nogt": (
            float(n_vg["Online-Contrastive-AdamW (Res.256, d=256, no-gt)"]["stream_wall_sec"]["mean"]),
            float(n_vg["Online-Contrastive-AdamW (Res.256, d=256, no-gt)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        ),
        "fifo64_nogt": (
            float(n_vg["Online-Contrastive-AdamW (FIFO Q=64, d=256, no-gt)"]["stream_wall_sec"]["mean"]),
            float(n_vg["Online-Contrastive-AdamW (FIFO Q=64, d=256, no-gt)"]["mean_zs_Top@1"]["mean"]) * 100.0,
        ),
    }

    return {
        "gpu_name": str(off["hardware"]["gpu_name"]),
        "seeds": len(off["protocol"]["seeds"]),
        "vgg_off": vgg_off,
        "mn40_off": mn40_off,
        "stream_mn": stream_mn,
        "stream_vg": stream_vg,
    }


class ResultsVisualRenderer:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.dpi = width / 16.0

        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]
        plt.rcParams["mathtext.fontset"] = "dejavusans"
        plt.rcParams["mathtext.default"] = "regular"

        self.data = load_verified_v7_results()

    def _draw_left_panel(self, ax: plt.Axes, t_sec: float) -> None:
        vg = self.data["vgg_off"]
        mn = self.data["mn40_off"]

        # Animation phases for Left Panel (0.35s -> 3.20s)
        p_vg_base = ease_out_cubic((t_sec - 0.35) / 0.90)
        p_vg_wide = ease_out_cubic((t_sec - 0.85) / 1.00)
        p_vg_anno = clamp((t_sec - 1.55) / 0.55)

        p_mn_base = ease_out_cubic((t_sec - 1.35) / 0.95)
        p_mn_wide = ease_out_cubic((t_sec - 1.75) / 1.00)
        p_mn_anno = clamp((t_sec - 2.45) / 0.55)

        # ==================== BLOCK 1: VGGSOUND (306 NATURAL SOUND EVENTS) ====================
        ax.text(0.65, 7.28, "VGGSound (306 Classes · DINOv2 + AST + BGE · d* = 256)", ha="left", va="center", fontsize=11.3, fontweight="semibold", color=HEX_INK)

        def draw_mini_bars(
            x_title: float,
            x_left: float,
            bar_max_w: float,
            x_callout: float,
            y_top: float,
            title: str,
            rows: list[tuple[str, float, str, bool]],
            vmax: float,
            callout: str,
        ) -> None:
            ax.text(x_title, y_top, title, ha="left", va="center", fontsize=10.0, fontweight="semibold", color=HEX_CHARCOAL)
            y_axis_top = y_top - 0.30
            row_step = 0.41
            bar_h = 0.22
            ax.plot([x_left, x_left], [y_axis_top - len(rows) * row_step + 0.14, y_axis_top + 0.06], color=HEX_AXIS, lw=1.0, zorder=2)

            for idx, (lbl, val, col, is_os) in enumerate(rows):
                yc = y_axis_top - idx * row_step - 0.12
                prog = p_vg_wide if is_os else p_vg_base
                bw = max(0.01, (val / vmax) * bar_max_w * prog)
                ax.add_patch(Rectangle((x_left, yc - bar_h * 0.5), bw, bar_h, facecolor=col, edgecolor="none", zorder=3))
                ax.text(x_left + bw + 0.08, yc, f"{val * prog:.1f}%", ha="left", va="center", fontsize=9.6, fontweight="bold" if is_os else "normal", color=col if is_os else HEX_MUTED, zorder=4)
                ax.text(x_left - 0.10, yc, lbl, ha="right", va="center", fontsize=9.3, fontweight="semibold" if is_os else "normal", color=HEX_INK if is_os else HEX_MUTED, zorder=4)

            if p_vg_anno > 0.01:
                ax.text(x_callout, y_top, callout, ha="right", va="center", fontsize=9.6, fontweight="semibold", color=HEX_TEAL, alpha=p_vg_anno)

        zs_gain = vg["zs_wqr"] - vg["zs_clip"]
        br_gain = vg["br_wqr"] - vg["br_clip"]

        draw_mini_bars(
            x_title=0.65,
            x_left=1.96,
            bar_max_w=1.38,
            x_callout=3.95,
            y_top=6.88,
            title="Direct ZS Top@1",
            rows=[
                ("Wide-QR", vg["zs_wqr"], HEX_TEAL, True),
                ("Wide-InfoNCE", vg["zs_winf"], HEX_BLUE, True),
                ("CentroBind", vg["zs_centro"], HEX_GRAY_BAR, False),
                ("CLIP-Shared", vg["zs_clip"], HEX_VERM_SOFT, False),
            ],
            vmax=48.0,
            callout=f"+{zs_gain:.1f} pp vs. CLIP",
        )

        draw_mini_bars(
            x_title=4.28,
            x_left=5.58,
            bar_max_w=1.34,
            x_callout=7.52,
            y_top=6.88,
            title=r"Unseen V$\leftrightarrow$A Bridge",
            rows=[
                ("Wide-QR", vg["br_wqr"], HEX_TEAL, True),
                ("Wide-InfoNCE", vg["br_winf"], HEX_BLUE, True),
                ("CentroBind", vg["br_centro"], HEX_GRAY_BAR, False),
                ("CLIP-Shared", vg["br_clip"], HEX_VERM_SOFT, False),
            ],
            vmax=12.0,
            callout=f"+{br_gain:.1f} pp vs. CLIP",
        )

        # Subtle horizontal hairline separating VGGSound & ModelNet40 blocks
        ax.plot([0.65, 7.52], [4.62, 4.62], color=HEX_RULE, lw=0.95, zorder=1)

        # ==================== BLOCK 2: MODELNET40-FULL CONVERGED (d* = 256) ====================
        ax.text(0.65, 4.30, "ModelNet40-Full (d* = 256 · Converged) · Wide-InfoNCE vs. CLIP", ha="left", va="center", fontsize=11.3, fontweight="semibold", color=HEX_INK)

        ax.add_patch(Rectangle((0.65, 3.88), 0.24, 0.11, facecolor=HEX_BLUE, edgecolor="none"))
        ax.text(0.97, 3.935, "OrthoSphere Wide-InfoNCE (d*=256)", ha="left", va="center", fontsize=9.5, fontweight="semibold", color=HEX_BLUE)
        ax.add_patch(Rectangle((4.10, 3.88), 0.24, 0.11, facecolor=HEX_VERM_SOFT, edgecolor="none"))
        ax.text(4.42, 3.935, "CLIP-Shared (converged)", ha="left", va="center", fontsize=9.5, color=HEX_CHARCOAL)

        # 4 crisp paired horizontal bars (range 55% .. 95%)
        x_b0, x_b1 = 2.65, 6.26
        vmin, vmax = 55.0, 95.0

        def bx(v: float) -> float:
            return x_b0 + clamp((v - vmin) / (vmax - vmin)) * (x_b1 - x_b0)

        mn_rows = [
            ("Direct ZS Top@1", mn["zs_os"], mn["zs_clip"]),
            (r"Hot-Plug (M=3$\rightarrow$4)", mn["hp_os"], mn["hp_clip"]),
            ("Within-Sense Probe", mn["lp_os"], mn["lp_clip"]),
            ("Intra-Modal k-NN", mn["knn_os"], mn["knn_clip"]),
        ]

        y_start = 3.44
        y_step = 0.50
        y_bot_axis = y_start - (len(mn_rows) - 1) * y_step - 0.28

        ax.plot([x_b0, x_b0], [y_bot_axis, y_start + 0.22], color=HEX_AXIS, lw=1.0, zorder=2)
        for tv in (60, 70, 80, 90):
            xx = bx(float(tv))
            ax.plot([xx, xx], [y_bot_axis, y_start + 0.20], color="#F1F1F3", lw=0.9, zorder=1)
            ax.text(xx, y_bot_axis - 0.08, f"{tv}%", ha="center", va="top", fontsize=8.8, color=HEX_MUTED)
        ax.text(x_b0, y_bot_axis - 0.08, "55%", ha="center", va="top", fontsize=8.8, color=HEX_MUTED)

        for idx, (label, v_os, v_clip) in enumerate(mn_rows):
            yc = y_start - idx * y_step
            bh = 0.145
            ax.text(x_b0 - 0.14, yc, label, ha="right", va="center", fontsize=9.9, fontweight="semibold", color=HEX_INK)

            v_os_cur = lerp(vmin, v_os, p_mn_wide)
            w_os = max(0.01, bx(v_os_cur) - x_b0)
            ax.add_patch(Rectangle((x_b0, yc + 0.015), w_os, bh, facecolor=HEX_BLUE, edgecolor="none", zorder=3))
            if p_mn_wide > 0.05:
                ax.text(x_b0 + w_os + 0.07, yc + 0.015 + bh * 0.5, f"{v_os_cur:.1f}%", ha="left", va="center", fontsize=9.1, fontweight="bold", color=HEX_BLUE, zorder=4)

            v_cl_cur = lerp(vmin, v_clip, p_mn_base)
            w_cl = max(0.01, bx(v_cl_cur) - x_b0)
            ax.add_patch(Rectangle((x_b0, yc - 0.015 - bh), w_cl, bh, facecolor=HEX_VERM_SOFT, edgecolor="none", zorder=3))
            if p_mn_base > 0.05:
                ax.text(x_b0 + w_cl + 0.07, yc - 0.015 - bh * 0.5, f"{v_cl_cur:.1f}%", ha="left", va="center", fontsize=8.8, color=HEX_MUTED, zorder=4)

            if p_mn_anno > 0.01:
                diff = v_os - v_clip
                if diff >= 0.45:
                    ax.text(7.55, yc, f"+{diff:.1f} pp", ha="right", va="center", fontsize=10.2, fontweight="bold", color=HEX_TEAL, alpha=p_mn_anno)
                else:
                    ax.text(7.55, yc, "#1 tie", ha="right", va="center", fontsize=9.4, fontweight="semibold", color=HEX_BLUE, alpha=p_mn_anno)

    def _draw_right_panel(self, ax: plt.Axes, t_sec: float) -> None:
        sm = self.data["stream_mn"]
        sv = self.data["stream_vg"]

        p_base = ease_out_cubic((t_sec - 2.40) / 0.85)
        p_os = ease_out_cubic((t_sec - 3.35) / 0.90)
        p_arrows = ease_out_cubic((t_sec - 4.10) / 0.95)

        # ==================== TOP PARETO: MODELNET40-FULL (8 TASKS, BYTE-MATCHED) ====================
        ax.text(8.55, 7.28, "ModelNet40-Full · 8-Task Async Streaming (Byte-Matched)", ha="left", va="center", fontsize=11.3, fontweight="semibold", color=HEX_INK)

        mx0, mx1 = 9.25, 15.30
        my0, my1 = 4.98, 6.96
        lx_min, lx_max = math.log10(1.5), math.log10(26.0)
        my_min, my_max = 26.0, 82.0

        def msx(sec_v: float) -> float:
            return mx0 + ((math.log10(sec_v) - lx_min) / (lx_max - lx_min)) * (mx1 - mx0)

        def msy(acc_v: float) -> float:
            return my0 + ((acc_v - my_min) / (my_max - my_min)) * (my1 - my0)

        ax.add_patch(Rectangle((mx0, msy(60.0)), msx(4.6) - mx0, my1 - msy(60.0), facecolor=HEX_TEAL, alpha=0.06, edgecolor="none", zorder=1))
        ax.text(mx1, my1 + 0.05, r"$\uparrow$ Higher accuracy · $\leftarrow$ Faster", ha="right", va="bottom", fontsize=8.8, color=HEX_TEAL, alpha=0.88, zorder=2)

        ax.plot([mx0, mx0], [my0, my1], color=HEX_AXIS, lw=1.0, zorder=2)
        ax.plot([mx0, mx1], [my0, my0], color=HEX_AXIS, lw=1.0, zorder=2)
        for yv in (30, 50, 70):
            yy = msy(float(yv))
            ax.plot([mx0, mx1], [yy, yy], color="#F1F1F3", lw=0.85, zorder=1)
            ax.plot([mx0 - 0.06, mx0], [yy, yy], color=HEX_AXIS, lw=1.0, zorder=2)
            ax.text(mx0 - 0.11, yy, f"{yv}%", ha="right", va="center", fontsize=9.0, color=HEX_MUTED)
        for xv in (2, 4, 10, 20):
            xx = msx(float(xv))
            ax.plot([xx, xx], [my0 - 0.06, my0], color=HEX_AXIS, lw=1.0, zorder=2)
            ax.text(xx, my0 - 0.11, f"{xv}s", ha="center", va="top", fontsize=9.0, color=HEX_MUTED)
        ax.text(mx0 - 0.11, my1 + 0.06, "ZS Top@1", ha="right", va="bottom", fontsize=8.8, color=HEX_MUTED)

        t_cm, a_cm = sm["cumns_nogt"]
        t_sv, a_sv = sm["svd_wide"]
        t_r2, a_r2 = sm["res256_nogt"]
        t_q6, a_q6 = sm["fifo64_nogt"]

        if p_base > 0.01:
            ax.scatter([msx(t_sv)], [msy(a_sv)], s=68.0 * p_base, marker="s", color=[HEX_SLATE], edgecolors="white", linewidths=1.2, alpha=p_base, zorder=5)
            ax.text(msx(t_sv) + 0.12, msy(a_sv), f"FP32 gesvd (d=256) · {a_sv:.1f}% · {t_sv:.1f} s", ha="left", va="center", fontsize=8.5, color=HEX_SLATE, alpha=p_base, zorder=5)

            ax.scatter([msx(t_r2)], [msy(a_r2)], s=76.0 * p_base, marker="^", color=[HEX_VERMILION], edgecolors="white", linewidths=1.2, alpha=p_base, zorder=5)
            ax.text(msx(t_r2) - 0.14, msy(a_r2), f"Reservoir=256 (no-gt) · {a_r2:.1f}% · {t_r2:.1f} s", ha="right", va="center", fontsize=8.8, fontweight="medium", color=HEX_VERMILION, alpha=p_base, zorder=5)

            ax.scatter([msx(t_q6)], [msy(a_q6)], s=66.0 * p_base, marker="^", color=[HEX_VERM_SOFT], edgecolors="white", linewidths=1.2, alpha=p_base, zorder=5)
            ax.text(msx(t_q6) + 0.14, msy(a_q6), f"Contrastive FIFO Q=64 (no-gt) · {a_q6:.1f}%", ha="left", va="center", fontsize=8.6, color=HEX_MUTED, alpha=p_base, zorder=5)

        if p_os > 0.01:
            ax.scatter([msx(t_cm)], [msy(a_cm)], s=160.0 * p_os, marker="o", color=[HEX_TEAL], alpha=0.18 * p_os, zorder=6)
            ax.scatter([msx(t_cm)], [msy(a_cm)], s=108.0 * p_os, marker="o", color=[HEX_TEAL], edgecolors="white", linewidths=1.6, alpha=p_os, zorder=7)
            ax.text(
                msx(t_cm) - 0.04,
                msy(a_cm) + 0.16,
                f"CumNS-PR Wide (no-gt) · {a_cm:.1f}% in {t_cm:.2f} s",
                ha="left",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=HEX_TEAL,
                alpha=p_os,
                zorder=8,
            )

        if p_arrows > 0.01:
            x_ar_s = msx(t_sv) - 0.14
            x_ar_e = lerp(x_ar_s, msx(t_cm) + 0.17, p_arrows)
            y_ar = msy(a_sv)
            ax.add_patch(
                FancyArrowPatch(
                    (x_ar_s, y_ar),
                    (x_ar_e, y_ar),
                    arrowstyle="-|>,head_length=5.5,head_width=3.2",
                    color=HEX_TEAL,
                    lw=1.35,
                    linestyle=(0, (3, 2)),
                    alpha=0.88 * p_arrows,
                    zorder=4,
                )
            )
            sp_mn = t_sv / sm["cumns_meta_t"]
            ax.text(msx(t_sv) + 0.12, y_ar + 0.14, f"{sp_mn:.1f}× vs. FP32 gesvd ({sm['svd_full_sp']:.1f}× Full)", ha="left", va="bottom", fontsize=8.6, fontweight="semibold", color=HEX_TEAL, alpha=p_arrows, zorder=6)

            # Vertical gap vs no-gt Reservoir=256
            xg = msx(t_cm)
            yg0 = msy(a_r2)
            yg1 = lerp(yg0, msy(a_cm) - 0.13, p_arrows)
            ax.plot([xg, xg], [yg0, yg1], color=HEX_TEAL, lw=1.15, linestyle=(0, (2, 2)), alpha=0.65 * p_arrows, zorder=4)
            ax.text(xg + 0.10, (msy(a_r2) + msy(a_cm)) * 0.52, f"+{a_cm - a_r2:.1f} pp\n(oracle-free)", ha="left", va="center", fontsize=8.7, fontweight="semibold", color=HEX_TEAL, alpha=p_arrows, zorder=6)

        ax.plot([8.55, 15.35], [4.46, 4.46], color=HEX_RULE, lw=0.95, zorder=1)

        # ==================== BOTTOM PARETO: VGGSOUND (306 CLASSES, 2.25 MB BYTE-MATCHED) ====================
        ax.text(8.55, 4.18, "VGGSound (306 Classes) · 2.25 MB Oracle-Free Async Streaming", ha="left", va="center", fontsize=11.3, fontweight="semibold", color=HEX_INK)

        fx0, fx1 = 9.25, 15.30
        fy0, fy1 = 1.98, 3.86
        flx_min, flx_max = math.log10(0.38), math.log10(5.2)
        fy_min, fy_max = 12.0, 31.5

        def fsx(sec_v: float) -> float:
            return fx0 + ((math.log10(sec_v) - flx_min) / (flx_max - flx_min)) * (fx1 - fx0)

        def fsy(acc_v: float) -> float:
            return fy0 + ((acc_v - fy_min) / (fy_max - fy_min)) * (fy1 - fy0)

        ax.add_patch(Rectangle((fx0, fsy(21.0)), fsx(1.0) - fx0, fy1 - fsy(21.0), facecolor=HEX_TEAL, alpha=0.06, edgecolor="none", zorder=1))

        ax.plot([fx0, fx0], [fy0, fy1], color=HEX_AXIS, lw=1.0, zorder=2)
        ax.plot([fx0, fx1], [fy0, fy0], color=HEX_AXIS, lw=1.0, zorder=2)
        for yv in (15, 20, 25, 30):
            yy = fsy(float(yv))
            ax.plot([fx0, fx1], [yy, yy], color="#F1F1F3", lw=0.85, zorder=1)
            ax.plot([fx0 - 0.06, fx0], [yy, yy], color=HEX_AXIS, lw=1.0, zorder=2)
            ax.text(fx0 - 0.11, yy, f"{yv}%", ha="right", va="center", fontsize=9.0, color=HEX_MUTED)
        for xv, xl in [(0.5, "0.5s"), (1.0, "1s"), (2.0, "2s"), (4.0, "4s")]:
            xx = fsx(xv)
            ax.plot([xx, xx], [fy0 - 0.06, fy0], color=HEX_AXIS, lw=1.0, zorder=2)
            ax.text(xx, fy0 - 0.11, xl, ha="center", va="top", fontsize=9.0, color=HEX_MUTED)
        ax.text(fx0 - 0.11, fy1 + 0.05, "ZS Top@1", ha="right", va="bottom", fontsize=8.8, color=HEX_MUTED)
        ax.text((fx0 + fx1) * 0.5, fy0 - 0.36, r"Wall-clock time (s, log scale · faster $\leftarrow$)", ha="center", va="top", fontsize=9.3, color=HEX_MUTED)

        vt_cm, va_cm = sv["cumns_nogt"]
        vt_sv, va_sv = sv["svd_wide"]
        vt_r2, va_r2 = sv["res256_nogt"]
        vt_q6, va_q6 = sv["fifo64_nogt"]

        if p_base > 0.01:
            ax.scatter([fsx(vt_sv)], [fsy(va_sv)], s=68.0 * p_base, marker="s", color=[HEX_SLATE], edgecolors="white", linewidths=1.2, alpha=p_base, zorder=5)
            ax.text(fsx(vt_sv) + 0.12, fsy(va_sv), f"FP32 gesvd (d=256) · {va_sv:.1f}% · {vt_sv:.2f} s", ha="left", va="center", fontsize=8.5, color=HEX_SLATE, alpha=p_base, zorder=5)

            ax.scatter([fsx(vt_r2)], [fsy(va_r2)], s=76.0 * p_base, marker="^", color=[HEX_VERMILION], edgecolors="white", linewidths=1.2, alpha=p_base, zorder=5)
            ax.text(fsx(vt_r2) - 0.14, fsy(va_r2) + 0.10, f"Reservoir=256 (no-gt) · {va_r2:.1f}% · {vt_r2:.2f} s", ha="right", va="bottom", fontsize=8.7, fontweight="medium", color=HEX_VERMILION, alpha=p_base, zorder=5)

            ax.scatter([fsx(vt_q6)], [fsy(va_q6)], s=66.0 * p_base, marker="^", color=[HEX_VERM_SOFT], edgecolors="white", linewidths=1.2, alpha=p_base, zorder=5)
            ax.text(fsx(vt_q6) + 0.14, fsy(va_q6) - 0.06, f"Contrastive FIFO Q=64 (no-gt) · {va_q6:.1f}%", ha="left", va="top", fontsize=8.5, color=HEX_MUTED, alpha=p_base, zorder=5)

        if p_os > 0.01:
            ax.scatter([fsx(vt_cm)], [fsy(va_cm)], s=160.0 * p_os, marker="o", color=[HEX_TEAL], alpha=0.18 * p_os, zorder=6)
            ax.scatter([fsx(vt_cm)], [fsy(va_cm)], s=108.0 * p_os, marker="o", color=[HEX_TEAL], edgecolors="white", linewidths=1.6, alpha=p_os, zorder=7)
            ax.text(
                fsx(vt_cm) - 0.04,
                fsy(va_cm) + 0.14,
                f"CumNS-PR Wide (no-gt) · {va_cm:.1f}% in {vt_cm:.2f} s",
                ha="left",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=HEX_TEAL,
                alpha=p_os,
                zorder=8,
            )

        if p_arrows > 0.01:
            x_ar_s = fsx(vt_sv) - 0.14
            x_ar_e = lerp(x_ar_s, fsx(vt_cm) + 0.17, p_arrows)
            y_ar = fsy(va_sv)
            ax.add_patch(
                FancyArrowPatch(
                    (x_ar_s, y_ar),
                    (x_ar_e, y_ar),
                    arrowstyle="-|>,head_length=5.5,head_width=3.2",
                    color=HEX_TEAL,
                    lw=1.35,
                    linestyle=(0, (3, 2)),
                    alpha=0.88 * p_arrows,
                    zorder=4,
                )
            )
            sp_vg = vt_sv / sv["cumns_meta_t"]
            ax.text(fsx(vt_sv) + 0.12, y_ar + 0.14, f"{sp_vg:.1f}× vs. FP32 gesvd ({sv['svd_full_sp']:.1f}× Full)", ha="left", va="bottom", fontsize=8.6, fontweight="semibold", color=HEX_TEAL, alpha=p_arrows, zorder=6)

            xg = fsx(vt_cm)
            yg0 = fsy(va_r2)
            yg1 = lerp(yg0, fsy(va_cm) - 0.13, p_arrows)
            ax.plot([xg, xg], [yg0, yg1], color=HEX_TEAL, lw=1.15, linestyle=(0, (2, 2)), alpha=0.65 * p_arrows, zorder=4)
            ax.text(xg + 0.10, (fsy(va_r2) + fsy(va_cm)) * 0.54, f"+{va_cm - va_r2:.1f} pp\n(oracle-free)", ha="left", va="center", fontsize=8.7, fontweight="semibold", color=HEX_TEAL, alpha=p_arrows, zorder=6)

    def _render_at_sec(self, t_sec: float) -> np.ndarray:
        fig = plt.figure(figsize=(16.0, 9.0), dpi=self.dpi, facecolor="#FFFFFF")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, 16.0)
        ax.set_ylim(0.0, 9.0)
        ax.axis("off")
        ax.set_facecolor("#FFFFFF")

        ax.plot([8.0, 8.0], [1.05, 8.65], color=HEX_RULE, lw=1.1, zorder=1)

        # Top Headers
        ax.text(4.0, 8.38, r"Wide Stiefel ($d^* = 256$) · Converged Offline Results", ha="center", va="center", fontsize=16.5, fontweight="bold", color=HEX_BLUE)
        ax.text(12.0, 8.38, "Zero-SVD CumNS · Oracle-Free Async Streaming", ha="center", va="center", fontsize=16.5, fontweight="bold", color=HEX_TEAL)

        # Sub-kickers
        ax.text(4.0, 7.90, "Single val-selected d* = 256 · 1,500 steps cosine LR · 5 seeds", ha="center", va="center", fontsize=10.5, color=HEX_MUTED)
        ax.text(12.0, 7.90, "80% unlabeled · 20% distractors · zero oracle gating · strict FP32", ha="center", va="center", fontsize=10.5, color=HEX_MUTED)

        self._draw_left_panel(ax, t_sec)
        self._draw_right_panel(ax, t_sec)

        vg = self.data["vgg_off"]
        mn = self.data["mn40_off"]
        sm = self.data["stream_mn"]
        sv = self.data["stream_vg"]
        gap_vg = sv["cumns_nogt"][1] - sv["res256_nogt"][1]
        gap_mn = sm["cumns_nogt"][1] - sm["res256_nogt"][1]

        ax.text(
            4.0,
            0.98,
            f"+{vg['zs_wqr'] - vg['zs_clip']:.1f} pp VGGSound ZS · +{mn['hp_os'] - mn['hp_clip']:.1f} pp MN40 hot-plug · +{mn['knn_os'] - mn['knn_clip']:.1f} pp k-NN",
            ha="center",
            va="center",
            fontsize=12.4,
            fontweight="semibold",
            color=HEX_BLUE,
        )
        ax.text(
            12.0,
            0.98,
            f"3.9–9.3× vs. FP32 gesvd · +{gap_vg:.1f} to +{gap_mn:.1f} pp over no-gt Replay",
            ha="center",
            va="center",
            fontsize=12.2,
            fontweight="semibold",
            color=HEX_TEAL,
        )

        ax.text(
            8.0,
            0.42,
            f"All metrics: {self.data['seeds']}-seed mean on {self.data['gpu_name']} · Pretrained frozen encoders (VGGSound 306-class & ModelNet40-Full)",
            ha="center",
            va="center",
            fontsize=10.0,
            color=HEX_MUTED,
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].copy()
        plt.close(fig)
        return buf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes", action="store_true", help="Extract early, mid, and final hold keyframes from MP4")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Rendering 1600x900 static v7 results card...")
    card_renderer = ResultsVisualRenderer(1600, 900)
    card_rgb = card_renderer._render_at_sec(6.8)
    card_path = OUT_DIR / "orthosphere_results_card.png"
    Image.fromarray(card_rgb, mode="RGB").save(card_path, optimize=True)
    print(f"  Saved {card_path} ({card_path.stat().st_size / 1024:.1f} KB)")

    fps = 30
    dur_sec = 8.5
    n_frames = int(round(fps * dur_sec))
    mp4_path = OUT_DIR / "orthosphere_results.mp4"
    print(f"Rendering {n_frames} frames (1920x1080 @ {fps}fps) -> {mp4_path.name}...")

    video_renderer = ResultsVisualRenderer(1920, 1080)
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

    frame_start: np.ndarray | None = None
    frame_hold: np.ndarray | None = None
    for idx in range(n_frames):
        sec = idx / float(fps)
        if sec <= 0.30:
            if frame_start is None:
                frame_start = video_renderer._render_at_sec(0.0)
            rgb = frame_start
        elif sec <= 5.35:
            rgb = video_renderer._render_at_sec(sec)
        elif sec <= 7.95:
            if frame_hold is None:
                frame_hold = video_renderer._render_at_sec(6.8)
            rgb = frame_hold
        else:
            if frame_start is None:
                frame_start = video_renderer._render_at_sec(0.0)
            if frame_hold is None:
                frame_hold = video_renderer._render_at_sec(6.8)
            fade = ease_in_out((sec - 7.95) / 0.55)
            rgb = np.clip(np.round((1.0 - fade) * frame_hold.astype(np.float32) + fade * frame_start.astype(np.float32)), 0, 255).astype(np.uint8)
        proc.stdin.write(rgb.tobytes())

    proc.stdin.close()
    err = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 failed ({rc}): {err.decode('utf-8', errors='replace')}")
    print(f"  Saved {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")

    gif_path = OUT_DIR / "orthosphere_results.gif"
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

    if args.keyframes:
        preview_dir = Path("/tmp/web_v2_preview")
        preview_dir.mkdir(parents=True, exist_ok=True)
        for tag, ts in [("v7_results_01_left", 1.85), ("v7_results_02_pareto", 4.15), ("v7_results_03_final", 6.80)]:
            kf_path = preview_dir / f"{tag}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4_path), "-vframes", "1", str(kf_path)],
                check=True,
                capture_output=True,
            )
            print(f"  Extracted MP4 keyframe {kf_path}")


if __name__ == "__main__":
    main()
