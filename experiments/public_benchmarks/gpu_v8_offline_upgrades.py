#!/usr/bin/env python3
"""v8 Converged Offline Upgrades (n=5 seeds, RTX A6000, strict RFC JSON, mean + std).

Produces `results/gpu_v8_offline_upgrades.json`:
  Part 1 (`converged_d_sweeps`):
    - Exact converged 1,500-step cosine/deduplicated Table 2 protocol swept across d:
        * Flickr8k-Large: d in {128, 256, 384, 512, 1024}
        * ModelNet40-Full: d in {128, 256, 384, 768}
        * VGGSound: d in {128, 256, 384, 768}
      for `OrthoSphere-Wide-QR`, `OrthoSphere-Wide-InfoNCE`, `Wide GPA`, and `CLIP-Shared`,
      PLUS full 10%-val selection curves (`val_selection_curves`) selecting (d*=256, lam*=0.35).
  Part 2 (`soft_ortho_1_over_d_pareto`):
    - Properly 1/d-scaled Soft-Ortho+InfoNCE penalty sweep:
        L = L_InfoNCE + (lam_orth / d) * ||R_m R_m^T - I_d||_F^2, lam_orth in {0.01, 0.1, 1.0, 10.0}
      at d*=256 on Flickr8k-Large & ModelNet40-Full vs. strict Stiefel `Wide-InfoNCE` & `CLIP-Shared`.
  Part 3 (`symile_native_mip_audit`):
    - Evaluates converged `Symile` (d=256) under BOTH pairwise cosine AND native M-way Multilinear
      Inner Product (MIP) total-correlation scoring sum_k prod_m z_{m,k} on Flickr8k & ModelNet40.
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
    _class_dedup_infonce_torch,
    _eval_full,
    _fit_gpa_np,
    _fit_learned_torch,
    _init_stiefel_np,
    _l2_norm_torch,
    _load_dataset,
    _masked_infonce_torch,
    _quick_val_score,
)
from gpu_v7_third_dataset import _eval_vgg  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_seed_dicts,
    class_zeroshot_metrics,
    instance_retrieval_metrics,
    intra_modal_geometry_preservation,
    l2_normalize_np,
    orthogonality_error,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v8 Converged Offline d-Sweeps, Soft-Ortho Pareto & Symile MIP Audit (n=5)")
    p.add_argument("--flickr-cache", type=str, default="/data/orthosphere/cache/flickr8k_large.npz")
    p.add_argument("--modelnet-cache", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--vgg-cache", type=str, default="/data/orthosphere/cache/vggsound_3mod.npz")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_v8_offline_upgrades.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=1500)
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


def _load_vgg_ds(cache_path: str) -> Dict[str, Any]:
    import numpy as np

    d_npz = np.load(cache_path, allow_pickle=True)
    meta = json.loads(str(d_npz["metadata_json"]))
    mods = ("video", "audio", "text")
    tr_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    y_tr = np.asarray(d_npz["train_labels"], dtype=np.int64)
    y_te = np.asarray(d_npz["test_labels"], dtype=np.int64)
    ctp_raw = np.asarray(d_npz["class_text_prototypes"], dtype=np.float32)
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}
    means = {m: tr_raw[m].mean(axis=0, keepdims=True) for m in mods}
    tr_c = {m: l2_normalize_np(tr_raw[m] - means[m]).astype(np.float32) for m in mods}
    te_c = {m: l2_normalize_np(te_raw[m] - means[m]).astype(np.float32) for m in mods}
    proto_c = l2_normalize_np(ctp_raw - means["text"]).astype(np.float32)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y_tr))
    nv = int(round(0.10 * len(y_tr)))
    val_idx, fit_idx = np.sort(perm[:nv]), np.sort(perm[nv:])
    return {
        "meta": meta,
        "is_mn40": True,  # uses deduplicated class-prototype loss
        "is_vgg": True,
        "modalities": mods,
        "dims": dims,
        "train_c": tr_c,
        "test_c": te_c,
        "train_labels": y_tr,
        "test_labels": y_te,
        "class_text_proto_c": proto_c,
        "n_classes": len(ctp_raw),
        "fit_idx": fit_idx,
        "val_idx": val_idx,
    }


# ---------------------------------------------------------------------------
# Part 1: Converged 1,500-Step d-Sweeps + Validation Selection Curves (3 Datasets)
# ---------------------------------------------------------------------------

def run_converged_d_sweep(
    ds: Dict[str, Any],
    name: str,
    d_list: Sequence[int],
    lr_map: Mapping[str, float],
    device: "torch.device",
    args: argparse.Namespace,
) -> Dict[str, Any]:
    import numpy as np

    dims = ds["dims"]
    mods = ds["modalities"]
    fit_idx, val_idx = ds["fit_idx"], ds["val_idx"]
    fit_x = {m: ds["train_c"][m][fit_idx] for m in mods}
    val_x = {m: ds["train_c"][m][val_idx] for m in mods}
    fit_y = ds["train_labels"][fit_idx] if ds["train_labels"] is not None else None
    val_y = ds["train_labels"][val_idx] if ds["train_labels"] is not None else None
    is_vgg = bool(ds.get("is_vgg", False))
    is_cls = bool(ds["is_mn40"])
    n_fit = len(fit_idx)
    half = n_fit // 2

    if not is_cls:
        bridge_mask = {
            "image": np.concatenate([np.ones(half), np.zeros(n_fit - half)]).astype(np.float32),
            "audio": np.concatenate([np.zeros(half), np.ones(n_fit - half)]).astype(np.float32),
            "text": np.ones(n_fit, dtype=np.float32),
        }
        base_mods, new_mod, s2_keys = ["image", "text"], "audio", ["audio", "text"]
        new_pairs = [("audio", "text"), ("audio", "image"), ("image", "audio")]
    elif is_vgg:
        bridge_mask = {
            "video": np.concatenate([np.ones(half), np.zeros(n_fit - half)]).astype(np.float32),
            "audio": np.concatenate([np.zeros(half), np.ones(n_fit - half)]).astype(np.float32),
            "text": np.ones(n_fit, dtype=np.float32),
        }
        base_mods, new_mod, s2_keys = ["video", "text"], "audio", ["audio", "text"]
        new_pairs = []
    else:
        bridge_mask = {
            "rgb": np.concatenate([np.ones(half), np.zeros(n_fit - half)]).astype(np.float32),
            "depth": np.ones(n_fit, dtype=np.float32),
            "pointcloud": np.concatenate([np.zeros(half), np.ones(n_fit - half)]).astype(np.float32),
            "text": np.concatenate([np.ones(half), np.zeros(n_fit - half)]).astype(np.float32),
        }
        base_mods, new_mod, s2_keys = ["rgb", "depth", "text"], "pointcloud", ["rgb", "depth", "pointcloud"]
        new_pairs = []

    print(f"\n=== Part 1: Converged 1,500-Step d-Sweep on {name} (d in {list(d_list)}, n={len(args.seeds)}) ===", flush=True)

    # First record clean validation selection curve across all d and lam in {0.0, 0.35}
    val_curves: Dict[str, Dict[str, float]] = {"Wide-QR (lam=0.0)": {}, "Wide-QR (lam=0.35)": {}, "Wide-InfoNCE": {}, "CLIP-Shared": {}}
    for d in d_list:
        for lam_c, vkey in [(0.0, "Wide-QR (lam=0.0)"), (0.35, "Wide-QR (lam=0.35)")]:
            _, _, vsc = _fit_learned_torch(
                "OrthoSphere-Wide-QR", dims, fit_x, val_x, d, device, is_cls,
                fit_y=fit_y, val_y=val_y, proto_c=ds["class_text_proto_c"],
                lam=lam_c, steps=600, lr=lr_map["OrthoSphere-Wide-QR"], batch_size=args.batch_size, seed=0,
            )
            val_curves[vkey][str(d)] = vsc
        for mtype, vkey in [("OrthoSphere-Wide-InfoNCE", "Wide-InfoNCE"), ("CLIP-Shared", "CLIP-Shared")]:
            _, _, vsc = _fit_learned_torch(
                mtype, dims, fit_x, val_x, d, device, is_cls,
                fit_y=fit_y, val_y=val_y, proto_c=ds["class_text_proto_c"],
                steps=600, lr=lr_map[mtype], batch_size=args.batch_size, seed=0,
            )
            val_curves[vkey][str(d)] = vsc

    by_d: Dict[str, Any] = {}
    methods = ["OrthoSphere-Wide-QR", "OrthoSphere-Wide-InfoNCE", "Wide GPA", "CLIP-Shared"]

    for d in d_list:
        full_d_flag = (d == max(dims.values()))
        d_out = {"full": {"per_seed": {}, "summary": {}}, "bridge": {"per_seed": {}, "summary": {}}, "hotplug": {"per_seed": {}, "summary": {}}}
        for mname in methods:
            f_runs, b_runs, h_runs = [], [], []
            lam_u = 0.0 if (mname == "OrthoSphere-Wide-QR" and full_d_flag) else (0.35 if mname == "OrthoSphere-Wide-QR" else 0.0)
            for s in args.seeds:
                def _fit_m(sd, sx, sv, sm, frz, stp, sid):
                    if mname == "Wide GPA":
                        return _fit_gpa_np(sd, sx, d, active_mask=sm, frozen_rots=frz, seed=sid)
                    r, t, _ = _fit_learned_torch(
                        mname, sd, sx, sv, d, device, is_cls,
                        fit_y=fit_y, val_y=val_y, proto_c=ds["class_text_proto_c"],
                        active_mask=sm, frozen_rots=frz, lam=lam_u, steps=stp,
                        lr=lr_map[mname], batch_size=args.batch_size, seed=sid,
                    )
                    return r, t

                rf, tf = _fit_m(dims, fit_x, val_x, None, None, args.steps, s)
                ef = _eval_vgg(ds, rf, s, do_ds=True) if is_vgg else _eval_full(ds, rf, s, do_downstream=True)
                ef["train_wall_sec"] = tf
                f_runs.append(ef)

                rb, tb = _fit_m(dims, fit_x, val_x, bridge_mask, None, args.steps, s)
                eb = _eval_vgg(ds, rb, s, do_ds=False) if is_vgg else _eval_full(ds, rb, s, do_downstream=False)
                eb["train_wall_sec"] = tb
                b_runs.append(eb)

                rs1, _ = _fit_m({m: dims[m] for m in base_mods}, {m: fit_x[m] for m in base_mods}, {m: val_x[m] for m in base_mods}, None, None, args.steps, s)
                frz_s2 = {m: rs1[m] for m in s2_keys if m in rs1}
                rs2, t2 = _fit_m({m: dims[m] for m in s2_keys}, {m: fit_x[m] for m in s2_keys}, {m: val_x[m] for m in s2_keys}, None, frz_s2, args.steps // 2, s + 100)
                rhp = {**rs1, new_mod: rs2[new_mod]}
                if is_vgg:
                    eh = _eval_vgg(ds, rhp, s, do_ds=False)
                    h_runs.append({"new_audio_zs_Top@1": eh["audio->text_Top@1"], "new_av_R@1": eh["mean_av_R@1"]})
                elif is_cls:
                    za = {m: l2_normalize_np(ds["test_c"][m] @ rhp[m].T).astype(np.float32) for m in mods}
                    zp = l2_normalize_np(ds["class_text_proto_c"] @ rhp["text"].T).astype(np.float32)
                    h_runs.append({"new_mod_zs_Top@1": class_zeroshot_metrics(za[new_mod], ds["test_labels"], zp, ks=(1,))["Top@1"]})
                else:
                    za = {m: l2_normalize_np(ds["test_c"][m] @ rhp[m].T).astype(np.float32) for m in mods}
                    h_runs.append({"new_mod_R@1": float(np.mean([instance_retrieval_metrics(za[a], za[b], ks=(1,))["R@1"] for a, b in new_pairs]))})

            d_out["full"]["per_seed"][mname] = f_runs
            d_out["full"]["summary"][mname] = aggregate_seed_dicts(f_runs)
            d_out["bridge"]["per_seed"][mname] = b_runs
            d_out["bridge"]["summary"][mname] = aggregate_seed_dicts(b_runs)
            d_out["hotplug"]["per_seed"][mname] = h_runs
            d_out["hotplug"]["summary"][mname] = aggregate_seed_dicts(h_runs)
            sf, sb, sh = d_out["full"]["summary"][mname], d_out["bridge"]["summary"][mname], d_out["hotplug"]["summary"][mname]
            if is_vgg:
                print(f"  [d={d:4d}] {mname:26s} | ZS={sf['mean_zs_Top@1']['mean']:.3f}±{sf['mean_zs_Top@1']['std']:.3f} kNN={sf['mean_intra_knn10']['mean']:.3f} LP={sf['ws_mean_linprobe']['mean']:.3f} | brAV={sb['mean_av_R@1']['mean']:.3f} | hpA={sh['new_audio_zs_Top@1']['mean']:.3f}", flush=True)
            elif is_cls:
                print(f"  [d={d:4d}] {mname:26s} | ZS={sf['mean_zs_Top@1']['mean']:.3f}±{sf['mean_zs_Top@1']['std']:.3f} kNN={sf['mean_intra_knn10']['mean']:.3f} LP={sf['ws_mean_linprobe']['mean']:.3f} | br3D={sb['pointcloud->text_Top@1']['mean']:.3f} | hp3D={sh['new_mod_zs_Top@1']['mean']:.3f}", flush=True)
            else:
                print(f"  [d={d:4d}] {mname:26s} | R1={sf['mean_R@1']['mean']:.3f}±{sf['mean_R@1']['std']:.3f} kNN={sf['mean_intra_knn10']['mean']:.3f} Sem5={sf['ws_mean_sem_knn5']['mean']:.3f} | brA2I={sb['audio->image_R@1']['mean']:.3f}/{sb['image->audio_R@1']['mean']:.3f} | hp={sh['new_mod_R@1']['mean']:.3f}", flush=True)
        by_d[str(d)] = d_out

    return {"val_selection_curves": val_curves, "by_d": by_d}


# ---------------------------------------------------------------------------
# Part 2: Properly (1/d)-Scaled Soft-Ortho+InfoNCE Pareto Sweep (n=5)
# ---------------------------------------------------------------------------

def _fit_soft_ortho_1_over_d(
    dims: Mapping[str, int],
    fit_x: Mapping[str, "np.ndarray"],
    val_x: Mapping[str, "np.ndarray"],
    sphere_dim: int,
    device: "torch.device",
    is_mn40: bool,
    fit_y: Optional["np.ndarray"],
    val_y: Optional["np.ndarray"],
    proto_c: Optional["np.ndarray"],
    lam_orth: float,
    steps: int,
    lr: float,
    batch_size: int,
    seed: int,
) -> Dict[str, "np.ndarray"]:
    """Train unconstrained W_m with InfoNCE + (lam_orth / d) * ||W_m W_m^T - I_d||_F^2."""
    import numpy as np
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    present = tuple(dims.keys())
    n_total = len(fit_x[present[0]])
    bs = min(batch_size, n_total)
    x_t = {m: torch.as_tensor(fit_x[m], dtype=torch.float32, device=device) for m in present}
    m_ones = torch.ones(bs, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(fit_y, dtype=torch.long, device=device) if (is_mn40 and fit_y is not None) else None
    p_t = torch.as_tensor(proto_c, dtype=torch.float32, device=device) if (is_mn40 and proto_c is not None) else None
    params = {m: torch.nn.Parameter(torch.as_tensor(_init_stiefel_np(rng, sphere_dim, dims[m]), dtype=torch.float32, device=device)) for m in present}
    log_scale = torch.nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32, device=device))
    opt_p = list(params.values()) + [log_scale]
    opt = torch.optim.AdamW(opt_p, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    pairs = [(present[i], present[j]) for i in range(len(present)) for j in range(i + 1, len(present))]
    eye_d = torch.eye(sphere_dim, device=device)
    best_v, best_r = -1.0, None

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_total, (bs,), device=device)
        opt.zero_grad(set_to_none=True)
        zs = {m: _l2_norm_torch(x_t[m][idx] @ params[m].T) for m in present}
        scale = torch.exp(torch.clamp(log_scale, -2.0, math.log(100.0)))
        zp = _l2_norm_torch(p_t @ params["text"].T) if is_mn40 else None
        yb = y_t[idx] if is_mn40 else None
        lp = zs[present[0]].new_tensor(0.0)
        for mi, mj in pairs:
            if is_mn40 and (mi == "text" or mj == "text"):
                sm = mj if mi == "text" else mi
                lp = lp + _class_dedup_infonce_torch(zs[sm], yb, zp, m_ones, scale)
            else:
                lp = lp + _masked_infonce_torch(zs[mi], zs[mj], m_ones, scale)
        loss = lp / float(len(pairs))
        if lam_orth > 0.0:
            reg = zs[present[0]].new_tensor(0.0)
            for m in present:
                rm = params[m]
                g = (rm @ rm.T - eye_d) if rm.shape[0] < rm.shape[1] else (rm.T @ rm - torch.eye(rm.shape[1], device=device))
                reg = reg + torch.sum(g * g) / float(min(rm.shape))
            loss = loss + lam_orth * (reg / float(len(present)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_p, 5.0)
        opt.step()
        sched.step()
        if step % 150 == 0 or step == steps:
            cur = {m: params[m].detach().cpu().numpy().astype(np.float32) for m in present}
            vsc = _quick_val_score(cur, val_x, is_mn40, val_y, proto_c)
            if vsc >= best_v:
                best_v, best_r = vsc, cur
    return best_r


def run_soft_ortho_pareto(flickr: Dict[str, Any], mn40: Dict[str, Any], device: "torch.device", args: argparse.Namespace) -> Dict[str, Any]:
    print("\n=== Part 2: Properly (1/d)-Scaled Soft-Ortho+InfoNCE Pareto Sweep (d=256, n=5) ===", flush=True)
    out = {}
    for sname, ds, lr_u in [("flickr8k_large", flickr, 1e-3), ("modelnet40_full", mn40, 3e-3)]:
        mods = ds["modalities"]
        fit_x = {m: ds["train_c"][m][ds["fit_idx"]] for m in mods}
        val_x = {m: ds["train_c"][m][ds["val_idx"]] for m in mods}
        fit_y = ds["train_labels"][ds["fit_idx"]] if ds["is_mn40"] else None
        val_y = ds["train_labels"][ds["val_idx"]] if ds["is_mn40"] else None
        ps, sm_d = {}, {}
        for lam_o in [0.0, 0.01, 0.1, 1.0, 10.0]:
            key = f"Soft-Ortho (lam={lam_o}/d)" if lam_o > 0 else "CLIP-Shared (lam=0)"
            runs = []
            for s in args.seeds:
                rots = _fit_soft_ortho_1_over_d(ds["dims"], fit_x, val_x, 256, device, ds["is_mn40"], fit_y, val_y, ds["class_text_proto_c"], lam_o, args.steps, lr_u, args.batch_size, s)
                runs.append(_eval_full(ds, rots, s, do_downstream=True))
            ps[key], sm_d[key] = runs, aggregate_seed_dicts(runs)
            sm = sm_d[key]
            if ds["is_mn40"]:
                print(f"  [{sname:15s}] {key:24s} | ZS={sm['mean_zs_Top@1']['mean']:.3f}±{sm['mean_zs_Top@1']['std']:.3f} R1={sm['mean_R@1']['mean']:.3f} kNN={sm['mean_intra_knn10']['mean']:.3f} LP={sm['ws_mean_linprobe']['mean']:.3f} oErr={sm['ortho_err']['mean']:.2e}", flush=True)
            else:
                print(f"  [{sname:15s}] {key:24s} | R1={sm['mean_R@1']['mean']:.3f}±{sm['mean_R@1']['std']:.3f} kNN={sm['mean_intra_knn10']['mean']:.3f} Sem5={sm['ws_mean_sem_knn5']['mean']:.3f} oErr={sm['ortho_err']['mean']:.2e}", flush=True)
        out[sname] = {"per_seed": ps, "summary": sm_d}
    return out


# ---------------------------------------------------------------------------
# Part 3: Native M-Way Multilinear Inner Product (MIP) Symile Audit (n=5)
# ---------------------------------------------------------------------------

def run_symile_native_audit(flickr: Dict[str, Any], mn40: Dict[str, Any], device: "torch.device", args: argparse.Namespace) -> Dict[str, Any]:
    import numpy as np

    print("\n=== Part 3: Native Multilinear Inner Product (MIP) Symile Scoring Audit (d=256, n=5) ===", flush=True)
    out = {}
    for sname, ds, lr_u in [("flickr8k_large", flickr, 3e-2), ("modelnet40_full", mn40, 3e-3)]:
        mods = ds["modalities"]
        fit_x = {m: ds["train_c"][m][ds["fit_idx"]] for m in mods}
        val_x = {m: ds["train_c"][m][ds["val_idx"]] for m in mods}
        fit_y = ds["train_labels"][ds["fit_idx"]] if ds["is_mn40"] else None
        val_y = ds["train_labels"][ds["val_idx"]] if ds["is_mn40"] else None
        runs = []
        for s in args.seeds:
            rots, _, _ = _fit_learned_torch(
                "Symile", ds["dims"], fit_x, val_x, 256, device, ds["is_mn40"],
                fit_y=fit_y, val_y=val_y, proto_c=ds["class_text_proto_c"],
                steps=args.steps, lr=lr_u, batch_size=args.batch_size, seed=s,
            )
            z_te = {m: l2_normalize_np(ds["test_c"][m] @ rots[m].T).astype(np.float32) for m in mods}
            row: Dict[str, float] = {}
            if not ds["is_mn40"]:
                # Pairwise cosine vs Native 3-way MIP (given 2 modalities, retrieve 3rd via elementwise product!)
                pw_r1 = [instance_retrieval_metrics(z_te[a], z_te[b], ks=(1,))["R@1"] for a in mods for b in mods if a != b]
                row["pairwise_cos_mean_R@1"] = float(np.mean(pw_r1))
                mip_r1, mip_r5 = [], []
                for target_m in mods:
                    others = [m for m in mods if m != target_m]
                    prod_q = z_te[others[0]] * z_te[others[1]]
                    mr = instance_retrieval_metrics(prod_q, z_te[target_m], ks=(1, 5))
                    row[f"mip_3way_to_{target_m}_R@1"] = mr["R@1"]
                    mip_r1.append(mr["R@1"])
                    mip_r5.append(mr["R@5"])
                row["mip_3way_mean_R@1"] = float(np.mean(mip_r1))
                row["mip_3way_mean_R@5"] = float(np.mean(mip_r5))
            else:
                zp = l2_normalize_np(ds["class_text_proto_c"] @ rots["text"].T).astype(np.float32)
                y_te = ds["test_labels"]
                sens = ("rgb", "depth", "pointcloud")
                row["pairwise_cos_mean_zs_Top@1"] = float(np.mean([class_zeroshot_metrics(z_te[m], y_te, zp, ks=(1,))["Top@1"] for m in sens]))
                row["pairwise_cos_mean_R@1"] = float(np.mean([instance_retrieval_metrics(z_te[a], z_te[b], ks=(1,))["R@1"] for a in sens for b in sens if a != b]))
                # Native 4-way MIP: (z_rgb * z_depth * z_pc) . p_c
                prod_3 = z_te["rgb"] * z_te["depth"] * z_te["pointcloud"]
                row["mip_4way_zs_Top@1"] = class_zeroshot_metrics(prod_3, y_te, zp, ks=(1,))["Top@1"]
                row["mip_4way_zs_Top@5"] = class_zeroshot_metrics(prod_3, y_te, zp, ks=(1, 5))["Top@5"]
                # Native 3-way sensory MIP retrieval: (z_a * z_b) -> z_c
                m3s = []
                for tgt in sens:
                    oth = [m for m in sens if m != tgt]
                    m3s.append(instance_retrieval_metrics(z_te[oth[0]] * z_te[oth[1]], z_te[tgt], ks=(1,))["R@1"])
                row["mip_3way_sensory_R@1"] = float(np.mean(m3s))
            runs.append(row)
        sm = aggregate_seed_dicts(runs)
        out[sname] = {"per_seed": runs, "summary": sm}
        if not ds["is_mn40"]:
            print(f"  [{sname:15s}] pairwise_cos R@1={sm['pairwise_cos_mean_R@1']['mean']:.4f}±{sm['pairwise_cos_mean_R@1']['std']:.4f} | native_3way_MIP R@1={sm['mip_3way_mean_R@1']['mean']:.4f}±{sm['mip_3way_mean_R@1']['std']:.4f} R@5={sm['mip_3way_mean_R@5']['mean']:.4f}", flush=True)
        else:
            print(f"  [{sname:15s}] pairwise_cos ZS={sm['pairwise_cos_mean_zs_Top@1']['mean']:.4f} R1={sm['pairwise_cos_mean_R@1']['mean']:.4f} | native_4way_MIP ZS={sm['mip_4way_zs_Top@1']['mean']:.4f}±{sm['mip_4way_zs_Top@1']['std']:.4f} | 3way_sens_MIP R1={sm['mip_3way_sensory_R@1']['mean']:.4f}", flush=True)
    return out


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    use_gpu = status.available and status.idle
    if not use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    if use_gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if use_gpu else "cpu")
    hw = {"device": str(device), "gpu_name": status.name if use_gpu else "cpu", "gpu_status": status.reason}
    print(f"[v8_offline] Hardware={hw}", flush=True)
    t0 = time.perf_counter()

    flickr = _load_dataset(args.flickr_cache)
    mn40 = _load_dataset(args.modelnet_cache)
    vgg = _load_vgg_ds(args.vgg_cache)

    payload = {
        "hardware": hw,
        "config": {"seeds": list(args.seeds), "steps": int(args.steps), "batch_size": int(args.batch_size)},
        "converged_d_sweeps": {
            "flickr8k_large": run_converged_d_sweep(
                flickr, "flickr8k_large", [128, 256, 384, 512, 1024],
                {"OrthoSphere-Wide-QR": 1e-2, "OrthoSphere-Wide-InfoNCE": 3e-3, "CLIP-Shared": 1e-3},
                device, args,
            ),
            "modelnet40_full": run_converged_d_sweep(
                mn40, "modelnet40_full", [128, 256, 384, 768],
                {"OrthoSphere-Wide-QR": 3e-3, "OrthoSphere-Wide-InfoNCE": 3e-3, "CLIP-Shared": 3e-3},
                device, args,
            ),
            "vggsound_3mod": run_converged_d_sweep(
                vgg, "vggsound_3mod", [128, 256, 384, 768],
                {"OrthoSphere-Wide-QR": 3e-2, "OrthoSphere-Wide-InfoNCE": 1e-3, "CLIP-Shared": 3e-3},
                device, args,
            ),
        },
        "soft_ortho_1_over_d_pareto": run_soft_ortho_pareto(flickr, mn40, device, args),
        "symile_native_mip_audit": run_symile_native_audit(flickr, mn40, device, args),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[v8_offline] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
