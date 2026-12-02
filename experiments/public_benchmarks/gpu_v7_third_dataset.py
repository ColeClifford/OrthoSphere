#!/usr/bin/env python3
"""v7 3rd Natural-Audio Benchmark: VGGSound (Video RGB + Natural Environmental Audio + Text, n=5 seeds).

Produces `results/gpu_v7_third_dataset.json` (strict RFC JSON, allow_nan=False, n=5 seeds, mean + std):
  - Dataset: `/data/orthosphere/cache/vggsound_3mod.npz` (real natural-world Video + Environmental Audio + Text
    from 11hu83/vggsound shards 0000-0005; DINOv2-Base 768D + AST-AudioSet 768D + BGE-Base 768D).
  - Part 1 (`offline_converged`): Exact same v7 converged protocol as `gpu_v7_offline_converged.py`:
      * 10% train-only validation split to pick ONE single (d*, lam*) and per-method LR in {1e-3, 3e-3, 1e-2, 3e-2}
      * 1,500 steps CosineAnnealingLR with best-val checkpointing & deduplicated class-prototype contrastive loss
      * All 12 methods (OrthoSphere-QR Full, Wide-QR, Wide-InfoNCE, Soft-Ortho+InfoNCE, GPA Full, Wide GPA,
        MAXVAR-GCCA Full & Wide, CLIP-Shared, CentroBind, Symile, GRAM)
      * Full Alignment (ZS Top@1 & Video<->Audio R@1), Unseen Video<->Audio Indirect Bridge (via Text),
        Frozen (+ FT) Audio Hot-Plugging, Intra-Modal k-NN@10, and Real Downstream Within-Sense 1-NN & Ridge Linear Probe!
  - Part 2 (`async_streaming`): Realistic 1-pass sparse-text (20% text) + distractor (20%) streaming comparing:
      * OrthoSphere-CumNS (Wide d=256, meta-gate & self-gate), OrthoSphere-CumNS (Full d=768),
      * Online-GPA (CumCov + SVD), Online-Landing, OrthoSphere-Online (1-Step NS Wide),
      * Fair AdamW Online-Contrastive (FIFO Q=64 & Memory-Matched Reservoir=256).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gpu_guard import query_gpu_status  # noqa: E402
from gpu_v7_offline_converged import (  # noqa: E402
    _compute_paired_ties,
    _fit_gpa_np,
    _fit_learned_torch,
    _fit_maxvar_gcca_np,
)
from gpu_v7_streaming_fair import StreamingEngine, _project_causal_np  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_seed_dicts,
    class_zeroshot_metrics,
    instance_retrieval_metrics,
    intra_modal_geometry_preservation,
    l2_normalize_np,
    orthogonality_error,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v7 3rd Dataset: VGGSound (Video + Environmental Audio + Text, n=5)")
    p.add_argument("--cache", type=str, default="/data/orthosphere/cache/vggsound_3mod.npz")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_v7_third_dataset.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--val-tune-steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=128)
    return p.parse_args()


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _within_sense_downstream_vgg(z_tr, y_tr, z_te, y_te, n_cls: int) -> Dict[str, float]:
    import numpy as np

    y_oh = np.zeros((len(y_tr), n_cls), dtype=np.float64)
    y_oh[np.arange(len(y_tr)), y_tr] = 1.0
    out = {}
    nn1s, lps = [], []
    for m in ("video", "audio"):
        tr = l2_normalize_np(z_tr[m])
        te = l2_normalize_np(z_te[m])
        acc_1nn = float(np.mean(y_tr[np.argmax(te @ tr.T, axis=1)] == y_te))
        d = tr.shape[1]
        w = np.linalg.solve(tr.T @ tr + 1.0 * np.eye(d), tr.T @ y_oh)
        acc_lp = float(np.mean(np.argmax(te @ w, axis=1) == y_te))
        out[f"ws_{m}_1nn"] = acc_1nn
        out[f"ws_{m}_linprobe"] = acc_lp
        nn1s.append(acc_1nn)
        lps.append(acc_lp)
    out["ws_mean_1nn"] = float(np.mean(nn1s))
    out["ws_mean_linprobe"] = float(np.mean(lps))
    return out


def _eval_vgg(ds: Dict[str, Any], rots: Mapping[str, "np.ndarray"], seed: int, use_abs: bool = False, do_ds: bool = True) -> Dict[str, float]:
    import numpy as np

    mods = list(rots.keys())
    z_te = {m: l2_normalize_np(ds["test_c"][m] @ rots[m].T).astype(np.float32) for m in mods}
    zp = l2_normalize_np(ds["class_text_proto_c"] @ rots["text"].T).astype(np.float32)
    y_te = ds["test_labels"]

    out: Dict[str, float] = {}
    # Cross-modal Video <-> Audio instance retrieval
    v2a = instance_retrieval_metrics(z_te["video"], z_te["audio"], ks=(1, 5, 10), use_abs_sim=use_abs)
    a2v = instance_retrieval_metrics(z_te["audio"], z_te["video"], ks=(1, 5, 10), use_abs_sim=use_abs)
    out["video->audio_R@1"] = v2a["R@1"]
    out["audio->video_R@1"] = a2v["R@1"]
    out["mean_av_R@1"] = 0.5 * (v2a["R@1"] + a2v["R@1"])
    out["mean_av_R@5"] = 0.5 * (v2a["R@5"] + a2v["R@5"])
    out["mean_av_R@10"] = 0.5 * (v2a["R@10"] + a2v["R@10"])

    # Zero-shot classification against all unique sound-event class text prototypes
    zv_zs = class_zeroshot_metrics(z_te["video"], y_te, zp, ks=(1, 5), use_abs_sim=use_abs)
    za_zs = class_zeroshot_metrics(z_te["audio"], y_te, zp, ks=(1, 5), use_abs_sim=use_abs)
    out["video->text_Top@1"] = zv_zs["Top@1"]
    out["audio->text_Top@1"] = za_zs["Top@1"]
    out["mean_zs_Top@1"] = 0.5 * (zv_zs["Top@1"] + za_zs["Top@1"])
    out["mean_zs_Top@5"] = 0.5 * (zv_zs["Top@5"] + za_zs["Top@5"])

    knns = [intra_modal_geometry_preservation(ds["test_c"][m], z_te[m], k=10, max_pairs=600, seed=seed)["knn10_recall"] for m in ("video", "audio")]
    out["mean_intra_knn10"] = float(np.mean(knns))
    out["ortho_err"] = float(np.mean([orthogonality_error(rots[m]) for m in mods]))

    if do_ds:
        z_tr = {m: l2_normalize_np(ds["train_c"][m] @ rots[m].T).astype(np.float32) for m in ("video", "audio")}
        out.update(_within_sense_downstream_vgg(z_tr, ds["train_labels"], z_te, y_te, ds["n_classes"]))
    return out


def _build_vgg_stream(tr_raw, y_tr, text_rate: float, dist_rate: float, seed: int) -> Dict[str, Any]:
    import numpy as np

    rng = np.random.default_rng(seed + 7000)
    mods = ("video", "audio", "text")
    n = len(y_tr)
    order = rng.permutation(n)
    x = {m: tr_raw[m][order].astype(np.float32).copy() for m in mods}
    pres = {
        "video": np.ones(n, dtype=np.float32),
        "audio": np.ones(n, dtype=np.float32),
        "text": (rng.random(n) < text_rate).astype(np.float32),
    }
    rel = {m: np.ones(n, dtype=np.float32) for m in mods}
    for ti in np.where(rng.random(n) < dist_rate)[0]:
        mc = "audio" if rng.random() < 0.5 else "video"
        true_c = int(y_tr[order[ti]])
        j = int(rng.integers(0, n))
        while int(y_tr[j]) == true_c:
            j = int(rng.integers(0, n))
        x[mc][ti] = tr_raw[mc][j]
        rel[mc][ti] = 0.0
    return {"x": x, "pres": pres, "rel": rel}


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    use_gpu = status.available and status.idle
    if not use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import numpy as np
    import torch

    device = torch.device("cuda" if use_gpu else "cpu")
    hw = {"device": str(device), "gpu_name": status.name if use_gpu else "cpu", "gpu_status": status.reason}
    print(f"[v7_vggsound] Hardware={hw}", flush=True)
    t0 = time.perf_counter()

    d_npz = np.load(args.cache, allow_pickle=True)
    meta = json.loads(str(d_npz["metadata_json"]))
    mods = ("video", "audio", "text")
    tr_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    y_tr = np.asarray(d_npz["train_labels"], dtype=np.int64)
    y_te = np.asarray(d_npz["test_labels"], dtype=np.int64)
    ctp_raw = np.asarray(d_npz["class_text_prototypes"], dtype=np.float32)
    n_cls = len(ctp_raw)
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}
    full_d = max(dims.values())

    means = {m: tr_raw[m].mean(axis=0, keepdims=True) for m in mods}
    tr_c = {m: l2_normalize_np(tr_raw[m] - means[m]).astype(np.float32) for m in mods}
    te_c = {m: l2_normalize_np(te_raw[m] - means[m]).astype(np.float32) for m in mods}
    proto_c = l2_normalize_np(ctp_raw - means["text"]).astype(np.float32)

    # 90/10 train/val split (zero test peek!)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y_tr))
    nv = int(round(0.10 * len(y_tr)))
    val_idx, fit_idx = np.sort(perm[:nv]), np.sort(perm[nv:])
    fit_x = {m: tr_c[m][fit_idx] for m in mods}
    val_x = {m: tr_c[m][val_idx] for m in mods}
    fit_y, val_y = y_tr[fit_idx], y_tr[val_idx]

    ds = {
        "meta": meta,
        "dims": dims,
        "train_c": tr_c,
        "test_c": te_c,
        "train_labels": y_tr,
        "test_labels": y_te,
        "class_text_proto_c": proto_c,
        "n_classes": n_cls,
    }
    raw_ds = _within_sense_downstream_vgg(tr_c, y_tr, te_c, y_te, n_cls)
    print(f"=== VGGSound 3-Modality ({len(y_tr)}/{len(y_te)}, {n_cls} classes, raw ws1NN={raw_ds['ws_mean_1nn']:.3f}, wsLP={raw_ds['ws_mean_linprobe']:.3f}) ===", flush=True)

    # 1) Val-only selection of single (d*, lam*)
    val_grid = {}
    best_d, best_lam, best_v = 256, 0.0, -1.0
    for dc in (128, 256, 384):
        for lc in (0.0, 0.35):
            _, _, vsc = _fit_learned_torch(
                "OrthoSphere-Wide-QR", dims, fit_x, val_x, dc, device, True,
                fit_y=fit_y, val_y=val_y, proto_c=proto_c, lam=lc, steps=args.val_tune_steps, lr=2e-2, batch_size=args.batch_size, seed=0,
            )
            val_grid[f"WideQR_d{dc}_lam{lc}"] = vsc
            if vsc > best_v:
                best_v, best_d, best_lam = vsc, dc, lc
    d_star, lam_star = best_d, best_lam
    print(f"  [VAL-SELECTED] d*={d_star}, lam*={lam_star} (grid={ {k: round(v, 4) for k, v in val_grid.items()} })", flush=True)

    # 2) Val-only LR selection
    learned_specs = [
        ("OrthoSphere-QR (Full)", "OrthoSphere-QR", full_d, 0.0),
        (f"OrthoSphere-Wide-QR (d={d_star})", "OrthoSphere-Wide-QR", d_star, lam_star),
        (f"OrthoSphere-Wide-InfoNCE (d={d_star})", "OrthoSphere-Wide-InfoNCE", d_star, 0.0),
        (f"Soft-Ortho+InfoNCE (d={d_star})", "Soft-Ortho+InfoNCE", d_star, 0.0),
        (f"CLIP-Shared (d={d_star})", "CLIP-Shared", d_star, 0.0),
        (f"CentroBind (d={d_star})", "CentroBind", d_star, 0.0),
        (f"Symile (d={d_star})", "Symile", d_star, 0.0),
        (f"GRAM (d={d_star})", "GRAM", d_star, 0.0),
    ]
    sel_lrs = {}
    for label, mtype, dm_u, lm_u in learned_specs:
        bl, bv = 1e-2, -1.0
        for lr_c in (1e-3, 3e-3, 1e-2, 3e-2):
            _, _, vsc = _fit_learned_torch(
                mtype, dims, fit_x, val_x, dm_u, device, True,
                fit_y=fit_y, val_y=val_y, proto_c=proto_c, lam=lm_u, steps=args.val_tune_steps, lr=lr_c, batch_size=args.batch_size, seed=0,
            )
            if vsc > bv:
                bv, bl = vsc, lr_c
        sel_lrs[label] = {"best_lr": bl, "best_val_score": bv}
        print(f"  [VAL-LR] {label:36s} -> lr={bl:.0e} (val={bv:.4f})", flush=True)

    # Indirect bridge (Video+Text on half 1, Audio+Text on half 2 -> test unseen Video<->Audio!)
    nf = len(fit_idx)
    half = nf // 2
    bridge_mask = {
        "video": np.concatenate([np.ones(half), np.zeros(nf - half)]).astype(np.float32),
        "audio": np.concatenate([np.zeros(half), np.ones(nf - half)]).astype(np.float32),
        "text": np.ones(nf, dtype=np.float32),
    }

    all_methods = [
        ("OrthoSphere-QR (Full)", "OrthoSphere-QR", full_d, 0.0),
        (f"OrthoSphere-Wide-QR (d={d_star})", "OrthoSphere-Wide-QR", d_star, lam_star),
        (f"OrthoSphere-Wide-InfoNCE (d={d_star})", "OrthoSphere-Wide-InfoNCE", d_star, 0.0),
        (f"Soft-Ortho+InfoNCE (d={d_star})", "Soft-Ortho+InfoNCE", d_star, 0.0),
        ("GPA (Full)", "GPA", full_d, 0.0),
        (f"Wide GPA (d={d_star})", "GPA", d_star, 0.0),
        ("MAXVAR-GCCA (Full)", "MAXVAR-GCCA", full_d, 0.0),
        (f"MAXVAR-GCCA (d={d_star})", "MAXVAR-GCCA", d_star, 0.0),
        (f"CLIP-Shared (d={d_star})", "CLIP-Shared", d_star, 0.0),
        (f"CentroBind (d={d_star})", "CentroBind", d_star, 0.0),
        (f"Symile (d={d_star})", "Symile", d_star, 0.0),
        (f"GRAM (d={d_star})", "GRAM", d_star, 0.0),
    ]

    def _fit_one(label, mtype, dm_u, lm_u, sub_d, sub_x, sub_vx, sub_m, frz, stp, s_id):
        if mtype == "GPA":
            return _fit_gpa_np(sub_d, sub_x, dm_u, active_mask=sub_m, frozen_rots=frz, seed=s_id)
        if mtype == "MAXVAR-GCCA":
            return _fit_maxvar_gcca_np(sub_d, sub_x, dm_u, active_mask=sub_m, frozen_rots=frz, reg=1e-2)
        r, t, _ = _fit_learned_torch(
            mtype, sub_d, sub_x, sub_vx, dm_u, device, True,
            fit_y=fit_y, val_y=val_y, proto_c=proto_c, active_mask=sub_m, frozen_rots=frz,
            lam=lm_u, steps=stp, lr=sel_lrs[label]["best_lr"], batch_size=args.batch_size, seed=s_id,
        )
        return r, t

    full_ps, br_ps, hp_ps = {}, {}, {}
    for label, mtype, dm_u, lm_u in all_methods:
        use_abs = (mtype == "GRAM")
        fr, br, hr = [], [], []
        for s in args.seeds:
            rf, tf = _fit_one(label, mtype, dm_u, lm_u, dims, fit_x, val_x, None, None, args.steps, s)
            ef = _eval_vgg(ds, rf, s, use_abs=use_abs, do_ds=True)
            ef["train_wall_sec"] = tf
            fr.append(ef)

            rb, tb = _fit_one(label, mtype, dm_u, lm_u, dims, fit_x, val_x, bridge_mask, None, args.steps, s)
            eb = _eval_vgg(ds, rb, s, use_abs=use_abs, do_ds=False)
            eb["train_wall_sec"] = tb
            br.append(eb)

            # Frozen audio hot-plug: Stage 1 = {video, text}, Stage 2 = +audio via {audio, text}
            rs1, _ = _fit_one(label, mtype, dm_u, lm_u, {"video": dims["video"], "text": dims["text"]}, {"video": fit_x["video"], "text": fit_x["text"]}, {"video": val_x["video"], "text": val_x["text"]}, None, None, args.steps, s)
            rs2, t2 = _fit_one(label, mtype, dm_u, lm_u, {"audio": dims["audio"], "text": dims["text"]}, {"audio": fit_x["audio"], "text": fit_x["text"]}, {"audio": val_x["audio"], "text": val_x["text"]}, None, {"text": rs1["text"]}, args.steps // 2, s + 100)
            rhp = {"video": rs1["video"], "text": rs1["text"], "audio": rs2["audio"]}
            ehp = _eval_vgg(ds, rhp, s, use_abs=use_abs, do_ds=False)
            hr.append({
                "new_audio_zs_Top@1": ehp["audio->text_Top@1"],
                "new_av_R@1": ehp["mean_av_R@1"],
                "max_embed_drift": 0.0,
                "hotplug_wall_sec": t2,
            })

        full_ps[label], br_ps[label], hp_ps[label] = fr, br, hr
        sf, sb, sh = aggregate_seed_dicts(fr), aggregate_seed_dicts(br), aggregate_seed_dicts(hr)
        print(
            f"  {label:36s} | ZS={sf['mean_zs_Top@1']['mean']:.3f}±{sf['mean_zs_Top@1']['std']:.3f} "
            f"AV_R1={sf['mean_av_R@1']['mean']:.3f} kNN={sf['mean_intra_knn10']['mean']:.3f} "
            f"LP={sf['ws_mean_linprobe']['mean']:.3f} | brAV_R1={sb['mean_av_R@1']['mean']:.3f} "
            f"brA2T={sb['audio->text_Top@1']['mean']:.3f} | hpA2T={sh['new_audio_zs_Top@1']['mean']:.3f}",
            flush=True,
        )

    # Part 2: Asynchronous Sparse-Text + Distractor Streaming on VGGSound (n=5)
    print("\n=== VGGSound Part 2: Sparse-Text (20%) + Distractor (20%) Streaming (n=5) ===", flush=True)
    streams = {s: _build_vgg_stream(tr_raw, y_tr, 0.20, 0.20, s) for s in args.seeds}
    st_specs = [
        ("OrthoSphere-CumNS (Wide, d=256, meta-gate)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", retract_period=50, ridge_gamma0=0.5)),
        ("OrthoSphere-CumNS (Wide, d=256, self-gate)", dict(sphere_dim=256, mode="cum_ns", gating_mode="self_estimated", retract_period=50, ridge_gamma0=0.5)),
        ("OrthoSphere-CumNS (Full, d=768, meta-gate)", dict(sphere_dim=768, mode="cum_ns", gating_mode="metadata", retract_period=50, ridge_gamma0=0.5)),
        ("Online-GPA (CumCov + SVD, d=768, K=50)", dict(sphere_dim=768, mode="gpa_svd", gating_mode="metadata", retract_period=50, ridge_gamma0=0.5)),
        ("Online-Landing (Backprop-Free, d=768)", dict(sphere_dim=768, mode="online_landing", gating_mode="metadata")),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", dict(sphere_dim=256, mode="orthosphere_1step", gating_mode="metadata")),
        ("Online-Contrastive-AdamW (FIFO Q=64, d=768)", dict(sphere_dim=768, mode="contrastive_fifo", gating_mode="metadata", queue_size=64, contrastive_lr=3e-3)),
        ("Online-Contrastive-AdamW (Reservoir=256, d=256)", dict(sphere_dim=256, mode="contrastive_reservoir", gating_mode="metadata", reservoir_size=256, contrastive_lr=3e-3)),
    ]
    st_ps, st_sum = {}, {}
    for label, kw in st_specs:
        runs = []
        for s in args.seeds:
            st = streams[s]
            eng = StreamingEngine(mods, dims, device=device, seed=s, **kw)
            t_el = eng.step_chunk(st["x"], st["pres"], st["rel"])
            rnp, mnp, minp = eng.snapshot_np()
            zte = _project_causal_np(rnp, mnp, minp, te_raw)
            zp = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp_raw})["text"]
            zs_v = class_zeroshot_metrics(zte["video"], y_te, zp, ks=(1,))["Top@1"]
            zs_a = class_zeroshot_metrics(zte["audio"], y_te, zp, ks=(1,))["Top@1"]
            av_r1 = 0.5 * (instance_retrieval_metrics(zte["video"], zte["audio"], ks=(1,))["R@1"] + instance_retrieval_metrics(zte["audio"], zte["video"], ks=(1,))["R@1"])
            av_r5 = 0.5 * (instance_retrieval_metrics(zte["video"], zte["audio"], ks=(5,))["R@5"] + instance_retrieval_metrics(zte["audio"], zte["video"], ks=(5,))["R@5"])
            knns = [intra_modal_geometry_preservation(te_c[m], zte[m], k=10, max_pairs=600, seed=s)["knn10_recall"] for m in ("video", "audio")]
            runs.append({
                "mean_zs_Top@1": 0.5 * (zs_v + zs_a),
                "video_to_text_Top@1": zs_v,
                "audio_to_text_Top@1": zs_a,
                "mean_av_R@1": av_r1,
                "mean_av_R@5": av_r5,
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": float(np.mean([orthogonality_error(rnp[m]) for m in mods])),
                "stream_wall_sec": t_el,
                **eng.memory_bytes_accounting(),
            })
        st_ps[label] = runs
        st_sum[label] = aggregate_seed_dicts(runs)
        sm = st_sum[label]
        print(
            f"  {label:48s} | ZS={sm['mean_zs_Top@1']['mean']:.4f}±{sm['mean_zs_Top@1']['std']:.4f} "
            f"AV_R5={sm['mean_av_R@5']['mean']:.4f} kNN={sm['mean_intra_knn10']['mean']:.4f} "
            f"oErr={sm['ortho_err']['mean']:.2e} auxMB={sm['aux_state_mb_total']['mean']:.2f} t={sm['stream_wall_sec']['mean']:.2f}s",
            flush=True,
        )

    payload = {
        "hardware": hw,
        "suite_metadata": meta,
        "raw_frozen_downstream": raw_ds,
        "offline_converged": {
            "validation_selection": {"d_star": d_star, "lam_star": lam_star, "val_grid": val_grid, "selected_lrs": sel_lrs},
            "full_alignment": {"per_seed": full_ps, "summary": {k: aggregate_seed_dicts(v) for k, v in full_ps.items()}},
            "indirect_bridge": {"per_seed": br_ps, "summary": {k: aggregate_seed_dicts(v) for k, v in br_ps.items()}},
            "hot_plug_frozen": {"per_seed": hp_ps, "summary": {k: aggregate_seed_dicts(v) for k, v in hp_ps.items()}},
            "paired_t_vs_best": {
                "full_zs_Top@1": _compute_paired_ties(full_ps, "mean_zs_Top@1"),
                "full_av_R@1": _compute_paired_ties(full_ps, "mean_av_R@1"),
                "full_linprobe": _compute_paired_ties(full_ps, "ws_mean_linprobe"),
                "bridge_av_R@1": _compute_paired_ties(br_ps, "mean_av_R@1"),
                "hotplug_audio_zs": _compute_paired_ties(hp_ps, "new_audio_zs_Top@1"),
            },
        },
        "async_streaming": {"per_seed": st_ps, "summary": st_sum},
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[v7_vggsound] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
