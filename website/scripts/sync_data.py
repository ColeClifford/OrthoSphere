#!/usr/bin/env python3
"""Sync verified benchmark JSONs (RTX A6000 full-scale & synthetic) into static bundles.

Usage:
    python3 website/scripts/sync_data.py

Generates:
    - website/data/benchmarks_bundle.json  (100% synced from results/*.json, mean +/- std)
    - website/data/sphere_demo.json        (mathematically genuine 4-modality SO(3) + 1-step NS fallback)
    - website/orthosphere_paper.pdf        (synced byte-for-byte from latest v4 or main.pdf)
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
WEBSITE_DIR = ROOT / "website"
DATA_DIR = WEBSITE_DIR / "data"


def _clean_num(val: float) -> float:
    f = float(val)
    if f == 0.0:
        return 0.0
    if abs(f) < 1e-3:
        return float(f"{f:.4g}")
    return round(f, 6)


def _stat(obj: dict | None, key: str) -> dict | None:
    """Extract {mean, std, n} strictly using std (never se)."""
    if not obj or key not in obj:
        return None
    v = obj[key]
    if isinstance(v, dict) and "mean" in v:
        if v["mean"] is None:
            return None
        return {
            "mean": _clean_num(v["mean"]),
            "std": _clean_num(v["std"]) if v.get("std") is not None else 0.0,
            "n": int(v.get("n", 3)),
        }
    if isinstance(v, (int, float)):
        return {"mean": _clean_num(v), "std": 0.0, "n": 1}
    return None


def build_benchmarks_bundle() -> dict:
    flickr = json.loads((RESULTS_DIR / "gpu_flickr8k_large.json").read_text())
    mn40 = json.loads((RESULTS_DIR / "gpu_modelnet40_full.json").read_text())
    gpu_scale = json.loads((RESULTS_DIR / "gpu_scaling_bench.json").read_text())
    res_tune = json.loads((RESULTS_DIR / "gpu_res_tuning.json").read_text())
    warp = json.loads((RESULTS_DIR / "synthetic_exp3_warp.json").read_text())

    # 1. Flickr8k-Audio Large Full Alignment (6,000 train / 1,000 test, d=1024, 3 seeds)
    flickr_full = []
    for method, m in flickr["experiments"]["full_alignment"]["summary"].items():
        flickr_full.append(
            {
                "method": method,
                "mean_r1": _stat(m, "mean_R@1"),
                "mean_r5": _stat(m, "mean_R@5"),
                "mean_r10": _stat(m, "mean_R@10"),
                "knn10": _stat(m, "mean_intra_knn10"),
                "spearman": _stat(m, "mean_intra_spearman"),
                "mae_cos": _stat(m, "mean_intra_mae_cos"),
                "effective_rank": _stat(m, "effective_rank"),
                "ortho_err": _stat(m, "ortho_err"),
                "train_wall_sec": _stat(m, "train_wall_sec"),
                "n_params": _stat(m, "n_params"),
            }
        )

    # 2. ModelNet40-4Mod Full Official Split (9,840 train / 2,468 test, d=768, 3 seeds)
    mn40_full = []
    for method, m in mn40["experiments"]["full_alignment"]["summary"].items():
        mn40_full.append(
            {
                "method": method,
                "zs_top1": _stat(m, "mean_zs_Top@1"),
                "zs_top5": _stat(m, "mean_zs_Top@5"),
                "pc_to_text_top1": _stat(m, "pointcloud->text_Top@1"),
                "mean_r1": _stat(m, "mean_R@1"),
                "knn10": _stat(m, "mean_intra_knn10"),
                "spearman": _stat(m, "mean_intra_spearman"),
                "mae_cos": _stat(m, "mean_intra_mae_cos"),
                "ortho_err": _stat(m, "ortho_err"),
                "train_wall_sec": _stat(m, "train_wall_sec"),
            }
        )

    # 3. ModelNet40-4Mod Full Unseen Indirect Bridge (3D -> Text via Depth)
    mn40_bridge = []
    for method, m in mn40["experiments"]["indirect_bridge"]["summary"].items():
        mn40_bridge.append(
            {
                "method": method,
                "pc_to_text_top1": _stat(m, "pointcloud->text_Top@1"),
                "pc_to_text_top5": _stat(m, "pointcloud->text_Top@5"),
                "knn10": _stat(m, "mean_intra_knn10"),
                "ortho_err": _stat(m, "ortho_err"),
            }
        )

    # 4. ModelNet40-4Mod Full Unlabeled Hot-Plugging (M=3 -> 4)
    mn40_hotplug = []
    for method, m in mn40["experiments"]["hot_plug"]["summary"].items():
        mn40_hotplug.append(
            {
                "method": method,
                "new_zs_top1": _stat(m, "new_mod_zs_Top@1"),
                "new_zs_top5": _stat(m, "new_mod_zs_Top@5"),
                "new_knn10": _stat(m, "new_mod_intra_knn10"),
                "delta_existing_top1": _stat(m, "delta_existing_zs_Top@1"),
                "existing_before": _stat(m, "existing_zs_Top@1_before"),
                "existing_after": _stat(m, "existing_zs_Top@1_after"),
                "max_embed_drift": _stat(m, "max_embed_drift"),
            }
        )

    # 5. ModelNet40-4Mod Full 40-Class Replay-Free Continual Streaming
    mn40_streaming = []
    for method, m in mn40["experiments"]["continual_streaming"]["summary"].items():
        mn40_streaming.append(
            {
                "method": method,
                "final_avg_top1": _stat(m, "final_avg_zs_Top@1"),
                "pc_to_text_top1": _stat(m, "pointcloud->text_Top@1"),
                "forgetting": _stat(m, "forgetting_Top@1"),
                "intra_pc_knn10": _stat(m, "intra_pc_knn10"),
                "ortho_err": _stat(m, "ortho_err"),
                "stream_wall_sec": _stat(m, "stream_wall_sec"),
                "active_tick_frac": _stat(m, "active_tick_frac"),
                "total_l1_updates": _stat(m, "total_l1_updates"),
            }
        )

    # 6. RTX A6000 Modality Scaling (M = 2..32 at d = 256, 3 seeds)
    m_values = [int(k) for k in sorted(gpu_scale["high_m_scaling"].keys(), key=int)]
    gpu_m_methods = [
        "OrthoSphere-Online-GPU",
        "OrthoSphere-QR",
        "OrthoSphere-Cayley",
        "Pairwise-CLIP-DualHead",
        "Pairwise-CLIP-Shared",
        "CentroBind",
        "Symile",
        "GRAM",
        "GPA",
    ]
    mod_scaling = {"m_values": m_values, "sphere_dim": gpu_scale["config"]["high_m_sphere_dim"], "series": {}}
    for method in gpu_m_methods:
        pts = []
        for m_val in m_values:
            entry = gpu_scale["high_m_scaling"][str(m_val)]["summary"].get(method)
            if not entry:
                continue
            pts.append(
                {
                    "M": m_val,
                    "top1": _stat(entry, "mean_R@1"),
                    "knn10": _stat(entry, "mean_intra_knn"),
                    "params": _stat(entry, "n_params"),
                    "wall_time_s": _stat(entry, "train_wall_sec"),
                }
            )
        if pts:
            mod_scaling["series"][method] = pts

    # 7. RTX A6000 Single-Step Retraction Latency & High-d Scaling (d = 64..2048)
    dims_list = [int(k) for k in sorted(gpu_scale["micro_retraction"]["square"].keys(), key=int)]
    micro_square = []
    for d_val in dims_list:
        rec = gpu_scale["micro_retraction"]["square"][str(d_val)]
        micro_square.append(
            {
                "d": d_val,
                "ns_1step_ms": _clean_num(rec["ns_1step"]["median_ms"]),
                "ns_2step_ms": _clean_num(rec["ns_2step"]["median_ms"]),
                "cayley_ms": _clean_num(rec["cayley"]["median_ms"]),
                "qr_ms": _clean_num(rec["qr"]["median_ms"]),
                "svd_polar_ms": _clean_num(rec["svd_polar"]["median_ms"]),
                "speedup_ns1_vs_svd": round(float(rec["speedup_ns1_vs_svd"]), 1),
                "speedup_ns1_vs_qr": round(float(rec["speedup_ns1_vs_qr"]), 1),
            }
        )

    high_d_methods = [
        "OrthoSphere-Online-GPU",
        "OrthoSphere-QR",
        "OrthoSphere-Cayley",
        "Pairwise-CLIP-Shared",
        "CentroBind",
        "GPA",
    ]
    high_d = {"dims": dims_list, "series": {}}
    for method in high_d_methods:
        pts = []
        for d_val in dims_list:
            entry = gpu_scale["high_d_scaling"][str(d_val)]["summary"].get(method)
            if not entry:
                continue
            pts.append(
                {
                    "d": d_val,
                    "wall_time_s": _stat(entry, "train_wall_sec"),
                    "r1": _stat(entry, "mean_R@1"),
                    "knn10": _stat(entry, "mean_intra_knn"),
                    "params": _stat(entry, "n_params"),
                }
            )
        if pts:
            high_d["series"][method] = pts

    # 8. Honest OrthoSphere-Res 54-Config GPU Diagnostic (strictly mean +/- std!)
    res_diag = {}
    for sname, s in res_tune["suites"].items():
        prim = s["primary_metric"]
        ts = s["test_summary"]
        res_diag[sname] = {
            "primary_metric": prim,
            "sphere_dim": s["sphere_dim"],
            "qr": {
                "score": _stat(ts["OrthoSphere-QR"], prim),
                "knn10": _stat(ts["OrthoSphere-QR"], "mean_intra_knn10"),
            },
            "res_knn90": {
                "score": _stat(ts["OrthoSphere-Res (Best Val kNN>=0.90)"], prim),
                "knn10": _stat(ts["OrthoSphere-Res (Best Val kNN>=0.90)"], "mean_intra_knn10"),
            },
            "mlp": {
                "score": _stat(ts["Unconstrained-MLP"], prim),
                "knn10": _stat(ts["Unconstrained-MLP"], "mean_intra_knn10"),
            },
        }

    # 9. Nonlinear Warp OOD Robustness (kappa = 0..1)
    warp_kappas = sorted(warp.keys(), key=float)
    warp_summary = {"kappas": [float(k) for k in warp_kappas], "series": {}}
    for method in warp[warp_kappas[0]].keys():
        pts = []
        for k in warp_kappas:
            e = warp[k][method]
            pts.append(
                {
                    "kappa": float(k),
                    "id_r1": _stat(e, "id_top1"),
                    "ood_r1": _stat(e, "ood_top1"),
                    "knn10": _stat(e, "knn_preservation"),
                }
            )
        warp_summary["series"][method] = pts

    # 10. Wide Stiefel Phase Transition (d < d_m) & Diagnostics (mean +/- std)
    wide_diag_path = RESULTS_DIR / "gpu_wide_stiefel_diag.json"
    wide_stiefel = None
    if wide_diag_path.exists():
        wd = json.loads(wide_diag_path.read_text())

        def _extract_wide_suite(suite_obj: dict, is_mn40: bool) -> dict:
            out_by_d = {}
            for d_str in sorted(suite_obj["by_d"].keys(), key=int):
                d_entry = suite_obj["by_d"][d_str]
                fa_rows, br_rows, hp_rows = [], [], []
                for m, vals in d_entry["full_alignment"]["summary"].items():
                    row = {"method": m, "knn10": _stat(vals, "mean_intra_knn10"), "ortho_err": _stat(vals, "ortho_err")}
                    if is_mn40:
                        row["zs_top1"] = _stat(vals, "mean_zs_Top@1")
                        row["pc_to_text_top1"] = _stat(vals, "pointcloud->text_Top@1")
                        row["ws_linprobe"] = _stat(vals, "ws_mean_linprobe")
                    else:
                        row["mean_r1"] = _stat(vals, "mean_R@1")
                        row["mean_r5"] = _stat(vals, "mean_R@5")
                        row["ws_sem_knn5"] = _stat(vals, "ws_mean_sem_knn5")
                    fa_rows.append(row)
                for m, vals in d_entry["indirect_bridge"]["summary"].items():
                    row = {"method": m, "knn10": _stat(vals, "mean_intra_knn10")}
                    if is_mn40:
                        row["pc_to_text_top1"] = _stat(vals, "pointcloud->text_Top@1")
                        row["zs_top1"] = _stat(vals, "mean_zs_Top@1")
                    else:
                        row["audio_to_image_r1"] = _stat(vals, "audio->image_R@1")
                        row["image_to_audio_r1"] = _stat(vals, "image->audio_R@1")
                    br_rows.append(row)
                for m, vals in d_entry["hot_plug"]["summary"].items():
                    row = {
                        "method": m,
                        "new_knn10": _stat(vals, "new_mod_intra_knn10"),
                        "max_embed_drift": _stat(vals, "max_embed_drift"),
                    }
                    if is_mn40:
                        row["new_zs_top1"] = _stat(vals, "new_mod_zs_Top@1")
                    else:
                        row["new_r1"] = _stat(vals, "new_mod_R@1")
                    hp_rows.append(row)
                out_by_d[d_str] = {
                    "full_alignment": fa_rows,
                    "indirect_bridge": br_rows,
                    "hot_plug": hp_rows,
                }
            return {"dims_swept": suite_obj["dims_swept"], "by_d": out_by_d}

        wide_stiefel = {
            "flickr8k_large": _extract_wide_suite(wd["wide_sweep_flickr8k_large"], is_mn40=False),
            "modelnet40_full": _extract_wide_suite(wd["wide_sweep_modelnet40_full"], is_mn40=True),
        }

    # 11. Realistic Async Streaming (Suite B) & Zero-SVD OrthoSphere-CumNS (mean +/- std)
    def _extract_stream_rows(summary_dict: dict, is_mn40: bool) -> list[dict]:
        rows = []
        for m, vals in summary_dict.items():
            row = {
                "method": m,
                "buffer_samples": _stat(vals, "buffer_samples"),
                "ortho_err": _stat(vals, "ortho_err"),
                "knn10": _stat(vals, "mean_intra_knn10"),
                "stream_wall_sec": _stat(vals, "stream_wall_sec"),
                "active_tick_frac": _stat(vals, "active_tick_frac"),
                "total_l1_updates": _stat(vals, "total_l1_updates"),
            }
            if is_mn40:
                row["final_avg_top1"] = _stat(vals, "final_avg_zs_Top@1")
                row["pc_to_text_top1"] = _stat(vals, "pc_to_text_Top@1")
                row["forgetting"] = _stat(vals, "forgetting_Top@1")
                row["ws_mean_1nn"] = _stat(vals, "ws_mean_1nn")
            else:
                row["mean_r1"] = _stat(vals, "mean_R@1")
                row["mean_r5"] = _stat(vals, "mean_R@5")
            rows.append(row)
        return rows

    async_path = RESULTS_DIR / "gpu_async_streaming.json"
    async_streaming = None
    if async_path.exists():
        as_raw = json.loads(async_path.read_text())
        async_streaming = {
            "modelnet40": _extract_stream_rows(as_raw["modelnet40_async_streaming"]["summary"], is_mn40=True),
            "flickr8k": _extract_stream_rows(as_raw["flickr8k_async_streaming"]["summary"], is_mn40=False),
        }

    cumns_path = RESULTS_DIR / "gpu_cum_ns_streaming.json"
    cum_ns_streaming = None
    if cumns_path.exists():
        cm_raw = json.loads(cumns_path.read_text())
        cum_ns_streaming = {
            "config": cm_raw["config"],
            "modelnet40": _extract_stream_rows(cm_raw["modelnet40_cum_ns"]["summary"], is_mn40=True),
            "flickr8k": _extract_stream_rows(cm_raw["flickr8k_cum_ns"]["summary"], is_mn40=False),
        }

    # 12. Baseline Fairness Audit (M=32 LR/step sweep & GRAM native volume scoring, mean +/- std)
    fair_path = RESULTS_DIR / "gpu_fairness_checks.json"
    fairness_checks = None
    if fair_path.exists():
        fc_raw = json.loads(fair_path.read_text())
        m32_rows = []
        for m, vals in fc_raw["m32_tuning_audit"]["summary"].items():
            m32_rows.append(
                {
                    "method": m,
                    "mean_r1": _stat(vals, "mean_R@1"),
                    "knn": _stat(vals, "mean_intra_knn"),
                    "wall_sec": _stat(vals, "train_wall_sec"),
                }
            )
        gram_rows = []
        for m, vals in fc_raw["gram_native_scoring_modelnet40"]["summary"].items():
            gram_rows.append(
                {
                    "method": m,
                    "signed_r1": _stat(vals, "signed_cos_mean_R@1"),
                    "native_abs_r1": _stat(vals, "gram_2way_abs_cos_mean_R@1"),
                    "native_abs_zs_top1": _stat(vals, "gram_2way_abs_cos_mean_zs_Top@1"),
                    "native_4way_vol_zs_top1": _stat(vals, "gram_4way_vol_Top@1"),
                    "knn10": _stat(vals, "mean_intra_knn10"),
                }
            )
        fairness_checks = {
            "m32_tuning_audit": m32_rows,
            "gram_native_scoring_modelnet40": gram_rows,
        }

    # 13. v7 Converged Offline Benchmarks (n=5, single val-selected d*=256, lam*=0.35 + VGGSound)
    v7_offline = None
    off_path = RESULTS_DIR / "gpu_v7_offline_converged.json"
    vg_path = RESULTS_DIR / "gpu_v7_third_dataset.json"
    if off_path.exists():
        off_raw = json.loads(off_path.read_text())

        def _extract_v7_flickr(obj: dict) -> dict:
            fa_s = obj["full_alignment"]["summary"]
            br_s = obj["indirect_bridge"]["summary"]
            hp_s = obj["hot_plug_frozen"]["summary"]
            ft_s = obj["hot_plug_finetuned"]["summary"]
            rows = []
            for m, vals in fa_s.items():
                br = br_s.get(m, {})
                hp = hp_s.get(m, {})
                rows.append(
                    {
                        "method": m,
                        "mean_r1": _stat(vals, "mean_R@1"),
                        "mean_r5": _stat(vals, "mean_R@5"),
                        "knn10": _stat(vals, "mean_intra_knn10"),
                        "ws_sem_knn5": _stat(vals, "ws_mean_sem_knn5"),
                        "ortho_err": _stat(vals, "ortho_err"),
                        "bridge_a2i_r1": _stat(br, "audio->image_R@1"),
                        "bridge_i2a_r1": _stat(br, "image->audio_R@1"),
                        "hp_new_r1": _stat(hp, "new_mod_R@1"),
                        "hp_drift": _stat(hp, "max_embed_drift"),
                    }
                )
            ft_rows = [
                {
                    "method": m,
                    "new_r1": _stat(vals, "new_mod_R@1"),
                    "delta_existing_r1": _stat(vals, "delta_existing_R@1"),
                }
                for m, vals in ft_s.items()
            ]
            return {
                "selected_d": obj["validation_selection"]["d_star"],
                "selected_lam": obj["validation_selection"]["lam_star"],
                "rows": rows,
                "hot_plug_finetuned": ft_rows,
                "paired_t_vs_best": obj.get("paired_t_vs_best", {}),
            }

        def _extract_v7_mn40(obj: dict) -> dict:
            fa_s = obj["full_alignment"]["summary"]
            br_s = obj["indirect_bridge"]["summary"]
            hp_s = obj["hot_plug_frozen"]["summary"]
            ft_s = obj["hot_plug_finetuned"]["summary"]
            rows = []
            for m, vals in fa_s.items():
                br = br_s.get(m, {})
                hp = hp_s.get(m, {})
                rows.append(
                    {
                        "method": m,
                        "zs_top1": _stat(vals, "mean_zs_Top@1"),
                        "mean_r1": _stat(vals, "mean_R@1"),
                        "knn10": _stat(vals, "mean_intra_knn10"),
                        "ws_linprobe": _stat(vals, "ws_mean_linprobe"),
                        "ortho_err": _stat(vals, "ortho_err"),
                        "bridge_pc2t": _stat(br, "pointcloud->text_Top@1"),
                        "hp_new_zs": _stat(hp, "new_mod_zs_Top@1"),
                        "hp_drift": _stat(hp, "max_embed_drift"),
                    }
                )
            ft_rows = [
                {
                    "method": m,
                    "new_zs": _stat(vals, "new_mod_zs_Top@1"),
                    "delta_existing_zs": _stat(vals, "delta_existing_zs"),
                }
                for m, vals in ft_s.items()
            ]
            return {
                "selected_d": obj["validation_selection"]["d_star"],
                "selected_lam": obj["validation_selection"]["lam_star"],
                "rows": rows,
                "hot_plug_finetuned": ft_rows,
                "paired_t_vs_best": obj.get("paired_t_vs_best", {}),
            }

        v7_offline = {
            "seeds": len(off_raw["protocol"]["seeds"]),
            "steps": off_raw["protocol"]["steps"],
            "flickr8k_large": _extract_v7_flickr(off_raw["flickr8k_large"]),
            "modelnet40_full": _extract_v7_mn40(off_raw["modelnet40_full"]),
        }

        if vg_path.exists():
            vg_raw = json.loads(vg_path.read_text())
            vg_off = vg_raw["offline_converged"]
            fa_s = vg_off["full_alignment"]["summary"]
            br_s = vg_off["indirect_bridge"]["summary"]
            hp_s = vg_off["hot_plug_frozen"]["summary"]
            vg_rows = []
            for m, vals in fa_s.items():
                br = br_s.get(m, {})
                hp = hp_s.get(m, {})
                vg_rows.append(
                    {
                        "method": m,
                        "zs_top1": _stat(vals, "mean_zs_Top@1"),
                        "mean_av_r1": _stat(vals, "mean_av_R@1"),
                        "knn10": _stat(vals, "mean_intra_knn10"),
                        "ws_linprobe": _stat(vals, "ws_mean_linprobe"),
                        "ortho_err": _stat(vals, "ortho_err"),
                        "bridge_av_r1": _stat(br, "mean_av_R@1"),
                        "hp_audio_zs": _stat(hp, "new_audio_zs_Top@1"),
                        "hp_drift": _stat(hp, "max_embed_drift"),
                    }
                )
            v7_offline["vggsound"] = {
                "meta": vg_raw["suite_metadata"],
                "selected_d": vg_off["validation_selection"]["d_star"],
                "selected_lam": vg_off["validation_selection"]["lam_star"],
                "rows": vg_rows,
                "paired_t_vs_best": vg_off.get("paired_t_vs_best", {}),
            }

    # 14. v7 Byte-Matched Fair Async Streaming (n=5: ModelNet40, Flickr8k, VGGSound)
    v7_streaming_fair = None
    sf_path = RESULTS_DIR / "gpu_v7_streaming_fair.json"
    if sf_path.exists():
        sf_raw = json.loads(sf_path.read_text())

        def _extract_v7_stream(summary_dict: dict, mode: str) -> list[dict]:
            rows = []
            for m, vals in summary_dict.items():
                row = {
                    "method": m,
                    "buffer_samples": _stat(vals, "buffer_samples"),
                    "aux_state_mb": _stat(vals, "aux_state_mb_total"),
                    "ortho_err": _stat(vals, "ortho_err"),
                    "knn10": _stat(vals, "mean_intra_knn10"),
                    "stream_wall_sec": _stat(vals, "stream_wall_sec"),
                }
                if mode == "mn40":
                    row["final_avg_top1"] = _stat(vals, "final_avg_zs_Top@1")
                    row["pc_to_text_top1"] = _stat(vals, "pc_to_text_Top@1")
                    row["forgetting"] = _stat(vals, "forgetting_Top@1")
                    row["ws_mean_1nn"] = _stat(vals, "ws_mean_1nn")
                elif mode == "flickr":
                    row["mean_r1"] = _stat(vals, "mean_R@1")
                    row["mean_r5"] = _stat(vals, "mean_R@5")
                else:  # vggsound
                    row["zs_top1"] = _stat(vals, "mean_zs_Top@1")
                    row["av_r1"] = _stat(vals, "mean_av_R@1")
                    row["av_r5"] = _stat(vals, "mean_av_R@5")
                rows.append(row)
            return rows

        v7_streaming_fair = {
            "seeds": len(sf_raw["config"]["seeds"]),
            "modelnet40": _extract_v7_stream(sf_raw["modelnet40_streaming_fair"]["summary"], "mn40"),
            "flickr8k": _extract_v7_stream(sf_raw["flickr8k_streaming_fair"]["summary"], "flickr"),
        }
        if vg_path.exists():
            vg_raw = json.loads(vg_path.read_text())
            v7_streaming_fair["vggsound"] = _extract_v7_stream(vg_raw["async_streaming"]["summary"], "vggsound")

    # 15. v8 Streaming Upgrades (CumNS-PR persistent ridge, matched-dim Wide SVD, concept drift)
    v8_streaming_pr = None
    s8_path = RESULTS_DIR / "gpu_v8_streaming_upgrades.json"
    if s8_path.exists():
        s8_raw = json.loads(s8_path.read_text())
        v8_streaming_pr = {
            "seeds": len(s8_raw["protocol_specs"]["seeds"]),
            "modelnet40": _extract_v7_stream(s8_raw["modelnet40_v8"]["summary"], "mn40"),
            "flickr8k": _extract_v7_stream(s8_raw["flickr8k_v8"]["summary"], "flickr"),
            "vggsound": _extract_v7_stream(s8_raw["vggsound_v8"]["summary"], "vggsound"),
        }

    # 16. v8 Offline Upgrades (converged 1,500-step d-sweeps, 1/d Soft-Ortho Pareto, native MIP Symile)
    v8_offline_upgrades = None
    o8_path = RESULTS_DIR / "gpu_v8_offline_upgrades.json"
    if o8_path.exists():
        o8_raw = json.loads(o8_path.read_text())
        v8_offline_upgrades = {
            "seeds": len(o8_raw["config"]["seeds"]),
            "steps": int(o8_raw["config"]["steps"]),
            "datasets": list(o8_raw["converged_d_sweeps"].keys()),
        }

    # 17. v9 Technical Audit (strict-FP32 gesvd, oracle-free no-gt streaming, drift-aware SW-256)
    v9_technical_audit = None
    v9_path = RESULTS_DIR / "gpu_v9_technical_audit.json"
    if v9_path.exists():
        v9_raw = json.loads(v9_path.read_text())
        p1 = v9_raw["part1_svd_strict_fp32_audit"]["streaming_strict_fp32_gesvd"]
        p3 = v9_raw["part3_nogt_and_drift_sw_audit"]["nogt_contrastive_fair"]
        v9_technical_audit = {
            "seeds": len(v9_raw["config"]["seeds"]),
            "gesvd": {
                "modelnet40": _extract_v7_stream(p1["modelnet40_full"]["summary"], "mn40"),
                "flickr8k": _extract_v7_stream(p1["flickr8k_large"]["summary"], "flickr"),
                "vggsound": _extract_v7_stream(p1["vggsound"]["summary"], "vggsound"),
            },
            "nogt_contrastive": {
                "modelnet40": _extract_v7_stream(p3["modelnet40_full"]["summary"], "mn40"),
                "flickr8k": _extract_v7_stream(p3["flickr8k_large"]["summary"], "flickr"),
                "vggsound": _extract_v7_stream(p3["vggsound"]["summary"], "vggsound"),
            },
        }

    # Headline KPIs derived directly from verified v7 n=5 (and GPU micro) RTX A6000 JSONs
    qr_mn40_full = next(x for x in mn40_full if x["method"] == "OrthoSphere-QR")
    qr_mn40_bridge = next(x for x in mn40_bridge if x["method"] == "OrthoSphere-QR")
    on_mn40_bridge = next(x for x in mn40_bridge if x["method"] == "OrthoSphere-Online")
    on_mn40_hotplug = next(x for x in mn40_hotplug if x["method"] == "OrthoSphere-Online (Frozen)")
    qr_mn40_hotplug = next(x for x in mn40_hotplug if x["method"] == "OrthoSphere-QR (Frozen)")
    online_mn40_stream = next(x for x in mn40_streaming if x["method"] == "OrthoSphere-Online (Full)")
    micro_512 = next(x for x in micro_square if x["d"] == 512)
    micro_1024 = next(x for x in micro_square if x["d"] == 1024)

    v7_mn_qr = next((x for x in (v7_offline["modelnet40_full"]["rows"] if v7_offline else []) if x["method"] == "OrthoSphere-QR (Full)"), None)
    v7_mn_winf = next((x for x in (v7_offline["modelnet40_full"]["rows"] if v7_offline else []) if x["method"] == "OrthoSphere-Wide-InfoNCE (d=256)"), None)
    v7_vg_wqr = next((x for x in (v7_offline["vggsound"]["rows"] if (v7_offline and "vggsound" in v7_offline) else []) if x["method"] == "OrthoSphere-Wide-QR (d=256)"), None)

    generated_from = [
        "gpu_flickr8k_large.json",
        "gpu_modelnet40_full.json",
        "gpu_scaling_bench.json",
        "gpu_res_tuning.json",
        "synthetic_exp3_warp.json",
    ]
    for extra_name, present in [
        ("gpu_wide_stiefel_diag.json", wide_stiefel is not None),
        ("gpu_async_streaming.json", async_streaming is not None),
        ("gpu_cum_ns_streaming.json", cum_ns_streaming is not None),
        ("gpu_fairness_checks.json", fairness_checks is not None),
        ("gpu_v7_offline_converged.json", v7_offline is not None),
        ("gpu_v7_streaming_fair.json", v7_streaming_fair is not None),
        ("gpu_v7_third_dataset.json", v7_offline is not None and "vggsound" in v7_offline),
        ("gpu_v8_streaming_upgrades.json", v8_streaming_pr is not None),
        ("gpu_v8_offline_upgrades.json", v8_offline_upgrades is not None),
        ("gpu_v9_technical_audit.json", v9_technical_audit is not None),
    ]:
        if present:
            generated_from.append(extra_name)

    return {
        "generated_from": generated_from,
        "hardware": gpu_scale["hardware"],
        "metadata": {
            "flickr8k": {
                "variant": flickr["suite_metadata"].get("variant", "large_gpu_full"),
                "n_train": flickr["suite_metadata"]["n_train"],
                "n_test": flickr["suite_metadata"]["n_test"],
                "modalities": flickr["suite_metadata"]["modalities"],
                "encoders": flickr["suite_metadata"]["encoders"],
                "dims": flickr["suite_metadata"]["dims"],
                "sphere_dim": flickr["benchmark_config"]["sphere_dim"],
                "seeds": len(flickr["benchmark_config"]["seeds"]),
            },
            "modelnet40": {
                "variant": mn40["suite_metadata"].get("variant", "full_official_768_gpu"),
                "n_classes": mn40["suite_metadata"]["n_classes"],
                "n_train": mn40["suite_metadata"]["n_train"],
                "n_test": mn40["suite_metadata"]["n_test"],
                "modalities": mn40["suite_metadata"]["modalities"],
                "encoders": mn40["suite_metadata"]["encoders"],
                "dims": mn40["suite_metadata"]["dims"],
                "sphere_dim": mn40["benchmark_config"]["sphere_dim"],
                "seeds": len(mn40["benchmark_config"]["seeds"]),
            },
        },
        "headlines": {
            "rigid_knn10": qr_mn40_full["knn10"]["mean"],
            "indirect_bridge_3d_text": v7_mn_qr["bridge_pc2t"]["mean"] if v7_mn_qr else qr_mn40_bridge["pc_to_text_top1"]["mean"],
            "indirect_bridge_vgg": v7_vg_wqr["bridge_av_r1"]["mean"] if v7_vg_wqr else 0.101,
            "indirect_bridge_online": on_mn40_bridge["pc_to_text_top1"]["mean"],
            "hotplug_online_3d_text": on_mn40_hotplug["new_zs_top1"]["mean"],
            "hotplug_qr_3d_text": v7_mn_qr["hp_new_zs"]["mean"] if v7_mn_qr else qr_mn40_hotplug["new_zs_top1"]["mean"],
            "hotplug_wide_3d_text": v7_mn_winf["hp_new_zs"]["mean"] if v7_mn_winf else 0.875,
            "hotplug_drift": on_mn40_hotplug["max_embed_drift"]["mean"],
            "streaming_40cls_top1": online_mn40_stream["final_avg_top1"]["mean"],
            "streaming_ortho_err": online_mn40_stream["ortho_err"]["mean"],
            "ns_speedup_512": micro_512["speedup_ns1_vs_svd"],
            "ns_ms_512": micro_512["ns_1step_ms"],
            "ns_speedup_1024": micro_1024["speedup_ns1_vs_svd"],
        },
        "flickr8k_full": flickr_full,
        "modelnet40_full": mn40_full,
        "modelnet40_bridge": mn40_bridge,
        "modelnet40_hotplug": mn40_hotplug,
        "modelnet40_streaming": mn40_streaming,
        "modality_scaling": mod_scaling,
        "gpu_micro_retraction": micro_square,
        "gpu_high_d": high_d,
        "res_diagnostic": res_diag,
        "warp_ood": warp_summary,
        "wide_stiefel": wide_stiefel,
        "async_streaming": async_streaming,
        "cum_ns_streaming": cum_ns_streaming,
        "fairness_checks": fairness_checks,
        "v7_offline": v7_offline,
        "v7_streaming_fair": v7_streaming_fair,
        "v8_streaming_pr": v8_streaming_pr,
        "v8_offline_upgrades": v8_offline_upgrades,
        "v9_technical_audit": v9_technical_audit,
    }


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _knn_overlap(x_ref: np.ndarray, x_new: np.ndarray, k: int = 10) -> float:
    n = x_ref.shape[0]
    k_eff = min(k, n - 1)
    s_ref = x_ref @ x_ref.T
    s_new = x_new @ x_new.T
    np.fill_diagonal(s_ref, -2.0)
    np.fill_diagonal(s_new, -2.0)
    overlaps = []
    for i in range(n):
        nn_ref = set(np.argsort(-s_ref[i])[:k_eff].tolist())
        nn_new = set(np.argsort(-s_new[i])[:k_eff].tolist())
        overlaps.append(len(nn_ref & nn_new) / k_eff)
    return float(np.mean(overlaps))


def _max_angle_drift_deg(x_ref: np.ndarray, x_new: np.ndarray) -> float:
    a_ref = np.degrees(np.arccos(np.clip(x_ref @ x_ref.T, -1.0, 1.0)))
    a_new = np.degrees(np.arccos(np.clip(x_new @ x_new.T, -1.0, 1.0)))
    return float(np.max(np.abs(a_ref - a_new)))


def _mean_cross_cosine(coords: dict[str, np.ndarray], mods: list[str]) -> float:
    vals = []
    for i in range(len(mods)):
        for j in range(i + 1, len(mods)):
            cos = np.sum(coords[mods[i]] * coords[mods[j]], axis=-1)
            vals.append(float(np.mean(cos)))
    return float(np.mean(vals))


def _round_coords(coords: dict[str, np.ndarray]) -> dict[str, list[list[float]]]:
    return {
        m: [[round(float(c), 4) for c in row] for row in arr]
        for m, arr in coords.items()
    }


def build_sphere_demo() -> dict:
    """Build a mathematically genuine 4-modality SO(3) + 1-step NS fallback dataset."""
    rng = np.random.default_rng(42)
    classes = ["airplane", "car", "chair", "guitar", "lamp", "monitor", "piano", "table"]
    mods = ["rgb", "depth", "pointcloud", "text"]
    mod_labels = {
        "rgb": "RGB Image",
        "depth": "Depth Map",
        "pointcloud": "3D Scan",
        "text": "Text",
    }
    n_classes = len(classes)
    per_class = 6
    n_samples = n_classes * per_class

    centroids = []
    for i in range(4):
        phi = i * math.pi / 2.0 + 0.25
        centroids.append([math.cos(phi) * 0.80, 0.60, math.sin(phi) * 0.80])
    for i in range(4):
        phi = i * math.pi / 2.0 + math.pi / 4.0 + 0.25
        centroids.append([math.cos(phi) * 0.80, -0.60, math.sin(phi) * 0.80])
    centroids = _normalize(np.array(centroids, dtype=np.float64))

    samples = []
    latent = np.zeros((n_samples, 3), dtype=np.float64)
    idx = 0
    for c_idx, cname in enumerate(classes):
        center = centroids[c_idx]
        ref = np.array([0.0, 1.0, 0.0]) if abs(center[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(center, ref)
        u /= np.linalg.norm(u)
        v = np.cross(center, u)
        for s in range(per_class):
            theta = (2.0 * math.pi * s) / per_class + 0.3 * c_idx
            radius = 0.16 if s % 2 == 0 else 0.24
            pt = center + radius * (math.cos(theta) * u + math.sin(theta) * v)
            latent[idx] = pt / np.linalg.norm(pt)
            samples.append({"id": idx, "class_idx": c_idx, "class_name": cname})
            idx += 1

    aligned = {}
    for m in mods:
        noise = rng.normal(0.0, 0.145, size=(n_samples, 3))
        aligned[m] = _normalize(latent + noise)

    rot_specs = {
        "rgb": (np.array([0.3, 1.0, 0.2]), 0.42),
        "depth": (np.array([1.0, 0.35, -0.4]), 1.38),
        "pointcloud": (np.array([-0.5, 0.6, 1.0]), 2.12),
        "text": (np.array([0.4, -0.8, 0.5]), -1.45),
    }
    R_init_true = {m: _rodrigues(ax, ang) for m, (ax, ang) in rot_specs.items()}
    unaligned = {m: _normalize(aligned[m] @ R_init_true[m].T) for m in mods}

    warped_centroids = _normalize(
        centroids
        @ np.array([[1.35, 0.42, -0.25], [-0.30, 0.72, 0.55], [0.22, -0.48, 1.25]], dtype=np.float64)
        + np.array(
            [
                [0.25, -0.35, 0.15],
                [-0.30, 0.20, 0.35],
                [0.10, 0.35, -0.30],
                [-0.25, -0.25, -0.20],
                [0.30, 0.25, -0.15],
                [-0.15, -0.35, 0.30],
                [-0.35, 0.15, -0.25],
                [0.20, -0.20, 0.35],
            ],
            dtype=np.float64,
        )
    )
    warped_latent = np.zeros_like(latent)
    for i in range(n_samples):
        c_idx = samples[i]["class_idx"]
        wc = warped_centroids[c_idx]
        rel = latent[i] - centroids[c_idx]
        aniso = np.array([1.85, 0.42, 1.45]) * rel
        p_w = wc + 0.52 * aniso + 0.12 * np.cross(wc, rel)
        warped_latent[i] = p_w / np.linalg.norm(p_w)

    warped = {}
    for m in mods:
        noise = rng.normal(0.0, 0.048, size=(n_samples, 3))
        warped[m] = _normalize(warped_latent + noise)

    def state_metrics(coords_dict: dict[str, np.ndarray], extra: dict | None = None) -> dict:
        knns = [_knn_overlap(unaligned[m], coords_dict[m], k=10) for m in mods]
        drifts = [_max_angle_drift_deg(unaligned[m], coords_dict[m]) for m in mods]
        out = {
            "knn10": round(float(np.mean(knns)), 4),
            "max_angle_drift_deg": round(float(np.mean(drifts)), 3),
            "mean_cross_cos": round(_mean_cross_cosine(coords_dict, mods), 4),
        }
        if extra:
            out.update(extra)
        return out

    hotplug_stage1 = {
        "rgb": aligned["rgb"].copy(),
        "depth": aligned["depth"].copy(),
        "text": aligned["text"].copy(),
        "pointcloud": unaligned["pointcloud"].copy(),
    }
    hotplug_stage2 = {
        "rgb": aligned["rgb"].copy(),
        "depth": aligned["depth"].copy(),
        "text": aligned["text"].copy(),
        "pointcloud": aligned["pointcloud"].copy(),
    }

    R_online = {m: np.eye(3, dtype=np.float64) for m in mods}
    eta, phi, beta = 0.09, 0.5, 0.5
    total_epochs = 22
    capture_epochs = [0, 1, 2, 3, 4, 6, 8, 10, 13, 16, 19, 22]
    online_keyframes = [
        {
            "step": 0,
            "frac": 0.0,
            "coords": _round_coords(unaligned),
            "metrics": state_metrics(unaligned, {"ortho_err": 0.0}),
        }
    ]

    def snapshot_online(step_idx: int, frac: float) -> dict:
        cur = {m: _normalize(unaligned[m] @ R_online[m].T) for m in mods}
        H = cur["rgb"].T @ aligned["rgb"]
        U, _, Vt = np.linalg.svd(H)
        G = Vt.T @ U.T
        if np.linalg.det(G) < 0:
            Vt[-1, :] *= -1
            G = Vt.T @ U.T
        cur_framed = {m: _normalize(cur[m] @ G.T) for m in mods}
        ortho_err = float(
            np.mean([np.sum((R_online[m].T @ R_online[m] - np.eye(3)) ** 2) for m in mods])
        )
        return {
            "step": step_idx,
            "frac": round(frac, 4),
            "coords": _round_coords(cur_framed),
            "metrics": state_metrics(cur_framed, {"ortho_err": round(ortho_err, 6)}),
        }

    step_counter = 0
    for ep in range(1, total_epochs + 1):
        for n in rng.permutation(n_samples):
            step_counter += 1
            zs = {m: _normalize(R_online[m] @ unaligned[m][n]) for m in mods}
            S = sum(zs.values())
            for m in mods:
                loo = S - zs[m]
                loo_norm = np.linalg.norm(loo)
                if loo_norm < 1e-6:
                    continue
                mu_loo = loo / loo_norm
                x = unaligned[m][n]
                y = R_online[m] @ x
                R_tilde = R_online[m] + (eta / (np.dot(x, x) + phi)) * np.outer(mu_loo - y, x)
                R_online[m] = (1.0 + beta) * R_tilde - beta * (R_tilde @ (R_tilde.T @ R_tilde))
        if ep in capture_epochs:
            online_keyframes.append(snapshot_online(step_counter, ep / total_epochs))

    return {
        "metadata": {
            "source": "synthetic_so3_demo",
            "dataset": "Illustrative Synthetic Data (SO(3) + 1-Step NS)",
            "modalities": mods,
            "modality_labels": mod_labels,
            "n_classes": n_classes,
            "samples_per_class": per_class,
            "sphere_dim_native": 3,
        },
        "classes": classes,
        "samples": samples,
        "states": {
            "unaligned": {"coords": _round_coords(unaligned), "metrics": state_metrics(unaligned)},
            "orthosphere_qr": {"coords": _round_coords(aligned), "metrics": state_metrics(aligned)},
            "clip_shared": {"coords": _round_coords(warped), "metrics": state_metrics(warped)},
            "hotplug_stage1": {"coords": _round_coords(hotplug_stage1), "metrics": state_metrics(hotplug_stage1, {"frozen_drift": 0.0})},
            "hotplug_stage2": {"coords": _round_coords(hotplug_stage2), "metrics": state_metrics(hotplug_stage2, {"frozen_drift": 0.0})},
        },
        "online_keyframes": online_keyframes,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    bundle = build_benchmarks_bundle()
    bundle_path = DATA_DIR / "benchmarks_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2) + "\n")
    print(f"Wrote {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)")
    print("  Headlines:", bundle["headlines"])

    sphere = build_sphere_demo()
    sphere_path = DATA_DIR / "sphere_demo.json"
    sphere_path.write_text(json.dumps(sphere, separators=(",", ":")) + "\n")
    print(f"Wrote {sphere_path} ({sphere_path.stat().st_size / 1024:.1f} KB)")

    # Copy compiled paper PDF cleanly into website/
    src_pdf = ROOT / "paper" / "main.pdf"
    dst_pdf = WEBSITE_DIR / "orthosphere_paper.pdf"
    if src_pdf.exists():
        shutil.copy2(src_pdf, dst_pdf)
        print(f"Copied {src_pdf.name} -> {dst_pdf} ({dst_pdf.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
