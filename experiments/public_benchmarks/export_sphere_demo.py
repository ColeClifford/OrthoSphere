#!/usr/bin/env python3
"""Export real ModelNet40-4Mod 3D interactive sphere demo data (<300 KB) for the project website.

Projects 8 clear ModelNet40 object classes (8 samples/class = 64 real objects x 4 modalities
= 256 3D points per state) onto the 3D unit sphere S^2 via a shared top-3 PCA basis of the
aligned OrthoSphere centroids (unit-normalized to ||p||_2 = 1).

Exports exact real native-space metrics alongside 3D coordinates across:
  - states: unaligned, orthosphere_qr, clip_shared, hotplug_stage1, hotplug_stage2
  - online_keyframes: 12 frames showing zero-backprop online delta + 1-step NS convergence
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gpu_guard import query_gpu_status  # noqa: E402
from metrics import (  # noqa: E402
    class_zeroshot_metrics,
    intra_modal_geometry_preservation,
    l2_normalize_np,
)


SELECTED_CLASSES: Sequence[str] = (
    "airplane",
    "car",
    "chair",
    "guitar",
    "lamp",
    "monitor",
    "piano",
    "table",
)

MODALITY_META = {
    "rgb": {"label": "RGB (DINOv2)", "color": "#0072B2"},
    "depth": {"label": "Depth (CNN)", "color": "#E69F00"},
    "text": {"label": "Text (BGE)", "color": "#009E73"},
    "pointcloud": {"label": "3D Scan (Uni3D)", "color": "#D55E00"},
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export compact real ModelNet40 3D sphere demo JSON")
    p.add_argument("--cache", type=str, required=True)
    p.add_argument("--orthosphere-src", type=str, default="/data/orthosphere/code/src")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/sphere_real_demo.json")
    p.add_argument("--samples-per-class", type=int, default=8)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _project_to_s2(z: "np.ndarray", basis3: "np.ndarray") -> List[List[float]]:
    import numpy as np

    p = z @ basis3  # (N, 3)
    p = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)
    return [[round(float(v), 4) for v in row] for row in p]


def _max_angle_drift_deg(x_raw: "np.ndarray", z_proj: "np.ndarray") -> float:
    import numpy as np

    xr = l2_normalize_np(x_raw)
    zp = l2_normalize_np(z_proj)
    a_raw = np.rad2deg(np.arccos(np.clip(xr @ xr.T, -1.0, 1.0)))
    a_prj = np.rad2deg(np.arccos(np.clip(zp @ zp.T, -1.0, 1.0)))
    tri = np.triu_indices(len(xr), k=1)
    return float(np.max(np.abs(a_raw[tri] - a_prj[tri])))


def _state_metrics(
    raw_sub: Mapping[str, Any],
    z_sub: Mapping[str, Any],
    z_all: Mapping[str, Any],
    z_proto: Any,
    test_labels: Any,
    seed: int = 0,
) -> Dict[str, float]:
    import numpy as np

    sens = ("rgb", "depth", "pointcloud")
    knns, drifts, zs_accs, cross_cos = [], [], [], []
    for m in sens:
        geo = intra_modal_geometry_preservation(raw_sub[m], z_sub[m], k=10, max_pairs=200, seed=seed)
        knns.append(geo["knn10_recall"])
        drifts.append(_max_angle_drift_deg(raw_sub[m], z_sub[m]))
        zs_accs.append(class_zeroshot_metrics(z_all[m], test_labels, z_proto, ks=(1,))["Top@1"])
    for i, a in enumerate(sens):
        for b in sens[i + 1 :]:
            cross_cos.append(float(np.mean(np.sum(l2_normalize_np(z_sub[a]) * l2_normalize_np(z_sub[b]), axis=-1))))
    return {
        "knn10": round(float(np.mean(knns)), 4),
        "max_angle_drift_deg": round(float(np.mean(drifts)), 3),
        "mean_cross_cos": round(float(np.mean(cross_cos)), 4),
        "zs_top1": round(float(np.mean(zs_accs)), 4),
    }


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=5.0)
    if status.available and status.idle:
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path(args.orthosphere_src).resolve()))

    import numpy as np
    from orthosphere import (
        BaselineConfig,
        OnlineLocalConfig,
        OrthoSphereConfig,
        PairwiseCLIPAligner,
        SphericalAligner,
    )
    from run_public_benchmarks import _load_suite

    suite = _load_suite(args.cache)
    z_raw = np.load(args.cache, allow_pickle=False)
    class_names = [str(c) for c in z_raw["class_names"]]
    mods = ["rgb", "depth", "text", "pointcloud"]
    dims = suite["dims"]
    sphere_dim = max(dims.values())

    # Select 8 crisp visual/geometric classes, 8 test objects per class = 64 objects
    rng = np.random.default_rng(args.seed + 7)
    chosen_class_ids = [class_names.index(c) for c in SELECTED_CLASSES]
    sub_indices: List[int] = []
    sample_records: List[Dict[str, Any]] = []
    for local_cid, global_cid in enumerate(chosen_class_ids):
        idxs = np.where(suite["test_labels"] == global_cid)[0]
        pick = rng.choice(idxs, size=min(args.samples_per_class, len(idxs)), replace=False)
        for p_idx in sorted(pick.tolist()):
            sub_indices.append(p_idx)
            sample_records.append(
                {
                    "id": len(sample_records),
                    "class_idx": local_cid,
                    "class_name": SELECTED_CLASSES[local_cid],
                }
            )
    sub_idx = np.array(sub_indices, dtype=np.int64)
    raw_sub = {m: suite["test_c"][m][sub_idx] for m in mods}

    # 1. Unaligned initial random Haar orthonormal frames
    m_init = SphericalAligner(dims, sphere_dim=sphere_dim, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=args.seed)
    z_init_all = {m: np.asarray(m_init.project(m, suite["test_c"][m]), dtype=np.float32) for m in mods}
    z_init_sub = {m: z_init_all[m][sub_idx] for m in mods}
    zp_init = np.asarray(m_init.project("text", suite["class_text_proto_c"]), dtype=np.float32)

    # 2. OrthoSphere-QR (rigid alignment)
    m_qr = SphericalAligner(dims, sphere_dim=sphere_dim, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=args.seed)
    m_qr.fit_offline(suite["train_c"], cfg=OrthoSphereConfig(steps=args.steps, lr=2e-2, uniformity_weight=0.15, batch_size=128, num_slices=64, seed=args.seed))
    z_qr_all = {m: np.asarray(m_qr.project(m, suite["test_c"][m]), dtype=np.float32) for m in mods}
    z_qr_sub = {m: z_qr_all[m][sub_idx] for m in mods}
    zp_qr = np.asarray(m_qr.project("text", suite["class_text_proto_c"]), dtype=np.float32)

    # Compute shared 3D PCA basis from aligned OrthoSphere centroids of the 64 demo objects
    # (so the 8 classes spread cleanly across S^2!)
    cent_qr = l2_normalize_np(sum(z_qr_sub[m] for m in mods))
    cent_c = cent_qr - cent_qr.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(cent_c, full_matrices=False)
    basis3 = vt[:3].T.astype(np.float32)  # (d, 3)

    # 3. Pairwise-CLIP-Shared (clay warping) — align its global frame via Procrustes to OrthoSphere's
    # shared PCA basis purely for apples-to-apples visual orientation (preserving CLIP's exact angles!)
    m_clip = PairwiseCLIPAligner(dims, sphere_dim=sphere_dim, shared_head=True, normalize_inputs=False, seed=args.seed)
    m_clip.fit(suite["train_c"], cfg=BaselineConfig(steps=args.steps, lr=1e-2, batch_size=128, weight_decay=1e-4, seed=args.seed))
    z_clip_all = {m: np.asarray(m_clip.project(m, suite["test_c"][m]), dtype=np.float32) for m in mods}
    z_clip_sub = {m: z_clip_all[m][sub_idx] for m in mods}
    zp_clip = np.asarray(m_clip.project("text", suite["class_text_proto_c"]), dtype=np.float32)
    cent_clip = l2_normalize_np(sum(z_clip_sub[m] for m in mods))
    # Rigid orthogonal gauge alignment of CLIP's global space to OrthoSphere's basis (zero distortion of CLIP!)
    u_g, _, vt_g = np.linalg.svd(cent_clip.T @ cent_qr, full_matrices=False)
    q_gauge = (u_g @ vt_g).astype(np.float32)
    z_clip_sub_oriented = {m: z_clip_sub[m] @ q_gauge for m in mods}

    # 4. Hot-Plug Stage 1 (3 frozen modalities aligned + 4th pointcloud unaligned) -> Stage 2 (4th aligned, 0 drift!)
    base_mods = ["rgb", "depth", "text"]
    m_hp = SphericalAligner({m: dims[m] for m in base_mods}, sphere_dim=sphere_dim, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=args.seed)
    m_hp.fit_offline({m: suite["train_c"][m] for m in base_mods}, cfg=OrthoSphereConfig(steps=args.steps, lr=2e-2, uniformity_weight=0.15, batch_size=128, num_slices=64, seed=args.seed))
    m_hp.add_modality("pointcloud", dims["pointcloud"])
    z_hp1_all = {m: np.asarray(m_hp.project(m, suite["test_c"][m]), dtype=np.float32) for m in mods}
    z_hp1_sub = {m: z_hp1_all[m][sub_idx] for m in mods}
    zp_hp1 = np.asarray(m_hp.project("text", suite["class_text_proto_c"]), dtype=np.float32)
    # Orient HP space cleanly to the same shared visual frame
    cent_hp1 = l2_normalize_np(sum(z_hp1_sub[m] for m in base_mods))
    cent_qr3 = l2_normalize_np(sum(z_qr_sub[m] for m in base_mods))
    u_h, _, vt_h = np.linalg.svd(cent_hp1.T @ cent_qr3, full_matrices=False)
    q_hp = (u_h @ vt_h).astype(np.float32)

    # Stage 2: hot-plug pointcloud onto frozen {rgb, depth, text} using {rgb, depth, pointcloud} ONLY (zero text!)
    m_hp.fit_offline(
        {m: suite["train_c"][m] for m in ("rgb", "depth", "pointcloud")},
        frozen_modalities=tuple(base_mods),
        cfg=OrthoSphereConfig(steps=150, lr=2e-2, uniformity_weight=0.15, batch_size=128, num_slices=64, seed=args.seed + 100),
    )
    z_hp2_all = {m: np.asarray(m_hp.project(m, suite["test_c"][m]), dtype=np.float32) for m in mods}
    z_hp2_sub = {m: z_hp2_all[m][sub_idx] for m in mods}
    zp_hp2 = np.asarray(m_hp.project("text", suite["class_text_proto_c"]), dtype=np.float32)
    frozen_drift = float(max(np.max(np.abs(z_hp2_all[m] - z_hp1_all[m])) for m in base_mods))
    new_zs_top1 = class_zeroshot_metrics(z_hp2_all["pointcloud"], suite["test_labels"], zp_hp2, ks=(1,))["Top@1"]

    # 5. Online Zero-Backprop Keyframes (12 frames: step 0 .. 11 chunks across 2 passes of train)
    m_on = SphericalAligner(dims, sphere_dim=sphere_dim, parameterization="soft", init_mode="haar", normalize_inputs=False, seed=args.seed)
    rots = {m: np.asarray(m_on.rotation_matrix(m), dtype=np.float32).copy() for m in mods}
    x_tr = {m: suite["train_c"][m] for m in mods}
    n_tr = len(x_tr["rgb"])
    n_keyframes = 12
    total_ticks = min(4000, n_tr * 2)
    rng_on = np.random.default_rng(args.seed + 33)
    tick_order = rng_on.integers(0, n_tr, size=total_ticks)
    checkpoints = set(np.linspace(0, total_ticks, n_keyframes, dtype=int).tolist())

    raw_frames: List[Dict[str, Any]] = []
    lr_on, beta_on, floor_on = 0.06, 0.5, 0.5

    def _capture_frame(step_idx: int) -> None:
        z_a = {m: l2_normalize_np(suite["test_c"][m] @ rots[m].T).astype(np.float32) for m in mods}
        z_s = {m: z_a[m][sub_idx] for m in mods}
        zp = l2_normalize_np(suite["class_text_proto_c"] @ rots["text"].T).astype(np.float32)
        oerr = float(np.mean([np.sum((rots[m].T @ rots[m] - np.eye(dims[m])) ** 2) for m in mods]))
        met = _state_metrics(raw_sub, z_s, z_a, zp, suite["test_labels"], seed=args.seed)
        met["ortho_err"] = float(f"{oerr:.2e}")
        raw_frames.append({"step": int(step_idx), "frac": round(step_idx / float(total_ticks), 3), "z_sub": z_s, "metrics": met})

    _capture_frame(0)
    for t in range(1, total_ticks + 1):
        idx = int(tick_order[t - 1])
        ys = {m: rots[m] @ x_tr[m][idx] for m in mods}
        zs = {m: ys[m] / float(np.sqrt(np.dot(ys[m], ys[m]) + 1e-16)) for m in mods}
        z_sum = sum(zs.values())
        for m in mods:
            loo = z_sum - zs[m]
            ln = float(np.sqrt(np.dot(loo, loo) + 1e-16))
            target = loo / ln
            xm = x_tr[m][idx]
            rm = rots[m] + (lr_on / (float(np.dot(xm, xm)) + floor_on)) * np.outer(target - ys[m], xm)
            rm = rm + beta_on * (rm - rm @ (rm.T @ rm))
            rots[m] = rm
        if t in checkpoints:
            _capture_frame(t)

    # Orient online trajectory gauge to final frame's alignment with OrthoSphere PCA basis
    cent_on_end = l2_normalize_np(sum(raw_frames[-1]["z_sub"][m] for m in mods))
    u_o, _, vt_o = np.linalg.svd(cent_on_end.T @ cent_qr, full_matrices=False)
    q_on = (u_o @ vt_o).astype(np.float32)

    online_keyframes = []
    for fr in raw_frames:
        coords = {m: _project_to_s2(fr["z_sub"][m] @ q_on, basis3) for m in mods}
        online_keyframes.append(
            {
                "step": fr["step"],
                "frac": fr["frac"],
                "progress": fr["frac"],
                "coords": coords,
                "metrics": fr["metrics"],
            }
        )

    m_unaligned = _state_metrics(raw_sub, z_init_sub, z_init_all, zp_init, suite["test_labels"], seed=args.seed)
    m_ortho = _state_metrics(raw_sub, z_qr_sub, z_qr_all, zp_qr, suite["test_labels"], seed=args.seed)
    m_clip_met = _state_metrics(raw_sub, z_clip_sub, z_clip_all, zp_clip, suite["test_labels"], seed=args.seed)
    m_hp1 = _state_metrics(raw_sub, z_hp1_sub, z_hp1_all, zp_hp1, suite["test_labels"], seed=args.seed)
    m_hp1["frozen_drift"] = 0.0
    m_hp2 = _state_metrics(raw_sub, z_hp2_sub, z_hp2_all, zp_hp2, suite["test_labels"], seed=args.seed)
    m_hp2["frozen_drift"] = round(frozen_drift, 8)
    m_hp2["new_zs_top1"] = round(float(new_zs_top1), 4)

    payload = {
        "metadata": {
            "dataset": "ModelNet40-4Mod",
            "source": suite["meta"].get("variant", "modelnet40_4mod"),
            "modalities": mods,
            "modality_labels": {m: MODALITY_META[m]["label"] for m in mods},
            "modality_colors": {m: MODALITY_META[m]["color"] for m in mods},
            "n_classes": len(SELECTED_CLASSES),
            "samples_per_class": args.samples_per_class,
            "n_samples": len(sample_records),
            "sphere_dim_native": int(sphere_dim),
            "encoders": suite["meta"]["encoders"],
        },
        "classes": list(SELECTED_CLASSES),
        "samples": sample_records,
        "states": {
            "unaligned": {
                "coords": {m: _project_to_s2(z_init_sub[m], basis3) for m in mods},
                "metrics": m_unaligned,
            },
            "orthosphere_qr": {
                "coords": {m: _project_to_s2(z_qr_sub[m], basis3) for m in mods},
                "metrics": m_ortho,
            },
            "clip_shared": {
                "coords": {m: _project_to_s2(z_clip_sub_oriented[m], basis3) for m in mods},
                "metrics": m_clip_met,
            },
            "hotplug_stage1": {
                "coords": {m: _project_to_s2(z_hp1_sub[m] @ q_hp, basis3) for m in mods},
                "metrics": m_hp1,
            },
            "hotplug_stage2": {
                "coords": {m: _project_to_s2(z_hp2_sub[m] @ q_hp, basis3) for m in mods},
                "metrics": m_hp2,
            },
        },
        "online_keyframes": online_keyframes,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_txt = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    out_path.write_text(raw_txt)
    print(f"[sphere_demo] Saved {out_path} ({len(raw_txt) / 1024.0:.1f} KB, {len(online_keyframes)} keyframes)", flush=True)
    print("  States summary:", {k: v["metrics"] for k, v in payload["states"].items()}, flush=True)


if __name__ == "__main__":
    main()
