#!/usr/bin/env python3
"""GPU-accelerated FULL official-split extraction for Suite B Scale-Up: ModelNet40-4Mod Full (M=4).

Dataset: `jxie/modelnet40-2048` — 100% FULL official ModelNet40 split (9,840 train / 2,468 test, 40 classes).

4 physically distinct modalities with 4 large frozen pretrained foundation backbones on RTX A6000:
  1. rgb        : 3-view Lambertian-shaded renders -> facebook/dinov2-base          (768D, ViT SSL)
  2. depth      : 3-view orthogonal z-buffer depth -> timm/convnext_tiny.fb_in22k   (768D, modern CNN)
  3. pointcloud : 2,048 raw 3D XYZ surface points  -> BAAI/Uni3D uni3d-s backbone   (384D, 3D ViT)
  4. text       : 8-template 3D class prompt ens.  -> BAAI/bge-base-en-v1.5         (768D, text retrieval)

All 4 native dimensions (768, 768, 384, 768) embed directly onto S^{767} (d=768) with zero PCA.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_modelnet40 import MODELNET40_CLASSES, TEXT_TEMPLATES, _normalize_pc, _render_views_rgb_and_depth  # noqa: E402
from gpu_guard import query_gpu_status  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract FULL official ModelNet40 (9840/2468) 4-mod embeddings on GPU")
    p.add_argument("--hf-cache", type=str, default="/data/orthosphere/hf_cache")
    p.add_argument("--out", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--render-workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _render_one(args_tuple: Tuple["np.ndarray", int]):
    pts, size = args_tuple
    return _render_views_rgb_and_depth(pts, size=size)


def _build_pure_pytorch_uni3d_s(ckpt_path: str, device: str):
    """Self-contained pure-PyTorch BAAI/Uni3D-S point cloud encoder (384D pre-projection backbone)."""
    import timm
    import torch
    import torch.nn as nn

    def fps_pure(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
        B, N, _ = xyz.shape
        dev = xyz.device
        centroids = torch.zeros(B, npoint, dtype=torch.long, device=dev)
        distance = torch.full((B, N), 1e10, device=dev)
        farthest = torch.zeros(B, dtype=torch.long, device=dev)
        batch_idx = torch.arange(B, dtype=torch.long, device=dev)
        for i in range(npoint):
            centroids[:, i] = farthest
            centroid = xyz[batch_idx, farthest, :].unsqueeze(1)
            dist = torch.sum((xyz - centroid) ** 2, dim=-1)
            distance = torch.minimum(distance, dist)
            farthest = torch.argmax(distance, dim=-1)
        return centroids

    def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        B = points.shape[0]
        view_shape = list(idx.shape)
        view_shape[1:] = [1] * (len(view_shape) - 1)
        repeat_shape = list(idx.shape)
        repeat_shape[0] = 1
        batch_indices = torch.arange(B, dtype=torch.long, device=points.device).view(view_shape).repeat(repeat_shape)
        return points[batch_indices, idx, :]

    class Group(nn.Module):
        def __init__(self, num_group: int = 512, group_size: int = 64):
            super().__init__()
            self.num_group = num_group
            self.group_size = group_size

        def forward(self, xyz: torch.Tensor, color: torch.Tensor):
            fps_idx = fps_pure(xyz, self.num_group)
            center = index_points(xyz, fps_idx)
            dists = torch.cdist(center, xyz)
            _, idx = torch.topk(dists, k=self.group_size, dim=-1, largest=False, sorted=False)
            neighborhood_xyz = index_points(xyz, idx) - center.unsqueeze(2)
            neighborhood_col = index_points(color, idx)
            return torch.cat([neighborhood_xyz, neighborhood_col], dim=-1), center

    class MiniPointNet(nn.Module):
        def __init__(self, encoder_channel: int = 512):
            super().__init__()
            self.first_conv = nn.Sequential(
                nn.Conv1d(6, 128, 1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 256, 1),
            )
            self.second_conv = nn.Sequential(
                nn.Conv1d(512, 512, 1),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Conv1d(512, encoder_channel, 1),
            )

        def forward(self, point_groups: torch.Tensor) -> torch.Tensor:
            B, G, K, C = point_groups.shape
            x = point_groups.reshape(B * G, K, C).transpose(2, 1)
            feat = self.first_conv(x)
            feat_global = torch.max(feat, dim=2, keepdim=True)[0]
            feat = torch.cat([feat_global.expand(-1, -1, K), feat], dim=1)
            feat = self.second_conv(feat)
            feat_global = torch.max(feat, dim=2)[0]
            return feat_global.reshape(B, G, -1)

    class Uni3DSPointBackbone(nn.Module):
        def __init__(self, embed_dim: int = 384, timm_name: str = "eva02_small_patch14_224", num_group: int = 512, group_size: int = 64):
            super().__init__()
            self.group_divider = Group(num_group=num_group, group_size=group_size)
            self.encoder = MiniPointNet(encoder_channel=512)
            self.encoder2trans = nn.Linear(512, embed_dim)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.cls_pos = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Sequential(
                nn.Linear(3, 128),
                nn.GELU(),
                nn.Linear(128, embed_dim),
            )
            self.visual = timm.create_model(timm_name, pretrained=False, num_classes=0)

        def forward(self, xyz: torch.Tensor) -> torch.Tensor:
            color = torch.full_like(xyz, 0.4)
            neighborhood, center = self.group_divider(xyz, color)
            group_tokens = self.encoder2trans(self.encoder(neighborhood))
            pos = self.pos_embed(center)
            B = xyz.shape[0]
            x = torch.cat([self.cls_token.expand(B, -1, -1), group_tokens], dim=1)
            pos = torch.cat([self.cls_pos.expand(B, -1, -1), pos], dim=1)
            x = x + pos
            for blk in self.visual.blocks:
                x = blk(x)
            return self.visual.fc_norm(x[:, 0])

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt["module"]
    embed_dim = int(raw_sd["point_encoder.cls_token"].shape[-1])
    timm_name = "eva02_small_patch14_224" if embed_dim == 384 else "eva02_tiny_patch14_224"
    model = Uni3DSPointBackbone(embed_dim=embed_dim, timm_name=timm_name, num_group=512, group_size=64)
    pe_sd = {
        k[len("point_encoder.") :]: v
        for k, v in raw_sd.items()
        if k.startswith("point_encoder.") and not k.startswith("point_encoder.trans2embed")
    }
    missing, unexpected = model.load_state_dict(pe_sd, strict=False)
    real_missing = [k for k in missing if not k.startswith("visual.rope")]
    if real_missing:
        print(f"[Uni3D-S] Warning missing keys: {real_missing[:10]}", flush=True)
    return model.to(device).eval(), embed_dim


def main() -> None:
    args = _parse_args()
    os.environ["HF_HOME"] = args.hf_cache
    os.environ["TORCH_HOME"] = str(Path(args.hf_cache) / "torch")
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=5.0)
    if not (status.available and status.idle):
        raise RuntimeError(f"GPU safety abort: {status.reason}")

    import numpy as np
    import timm
    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from torchvision import transforms
    from tqdm import tqdm
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    device = "cuda"
    print(f"[modelnet40_full] Using GPU: {status.name}", flush=True)
    t0 = time.time()

    ds = load_dataset("jxie/modelnet40-2048")
    train_pts = np.asarray(ds["train"]["inputs"], dtype=np.float32)
    test_pts = np.asarray(ds["test"]["inputs"], dtype=np.float32)
    train_labels = np.asarray(ds["train"]["label"], dtype=np.int64)
    test_labels = np.asarray(ds["test"]["label"], dtype=np.int64)
    n_train, n_test = len(train_labels), len(test_labels)
    all_pts = np.concatenate([train_pts, test_pts], axis=0)
    all_labels = np.concatenate([train_labels, test_labels], axis=0)
    n_total = n_train + n_test
    print(f"[modelnet40_full] Loaded FULL official split: n_train={n_train}, n_test={n_test}, classes=40", flush=True)

    # 1. Parallel CPU multi-view rendering (16 workers -> 12,308 objects in ~15 seconds!)
    print(f"[modelnet40_full] Rendering 3-view RGB & Depth ({args.render_workers} workers) ...", flush=True)
    rgb_all: List[List[np.ndarray]] = []
    dep_all: List[List[np.ndarray]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.render_workers) as ex:
        for rgbs, deps in tqdm(
            ex.map(_render_one, ((all_pts[i], args.img_size) for i in range(n_total)), chunksize=32),
            total=n_total,
            desc="Render RGB+Depth",
        ):
            rgb_all.append(rgbs)
            dep_all.append(deps)
    n_views = len(rgb_all[0])

    # 2. RGB via facebook/dinov2-base (768D) on RTX A6000 fp16
    vision_id = "facebook/dinov2-base"
    print(f"[modelnet40_full] Extracting RGB embeddings ({vision_id}) on GPU ...", flush=True)
    img_proc = AutoImageProcessor.from_pretrained(vision_id)
    img_model = AutoModel.from_pretrained(vision_id).to(device).eval()
    rgb_embs: List[np.ndarray] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in tqdm(range(0, n_total, args.batch_size), desc="DINOv2-B-RGB"):
            chunk = rgb_all[i : i + args.batch_size]
            flat_imgs = [Image.fromarray(im) for views in chunk for im in views]
            inputs = img_proc(images=flat_imgs, return_tensors="pt").to(device)
            feats = img_model(**inputs).last_hidden_state[:, 0, :].float().cpu().numpy()
            rgb_embs.append(feats.reshape(len(chunk), n_views, -1).mean(axis=1).astype(np.float32))
    X_rgb = np.concatenate(rgb_embs, axis=0)
    del img_model, rgb_all
    torch.cuda.empty_cache()

    # 3. Depth via timm/convnext_tiny.fb_in22k (768D) on RTX A6000 fp16
    depth_id = "convnext_tiny.fb_in22k"
    print(f"[modelnet40_full] Extracting Depth embeddings (timm/{depth_id}) on GPU ...", flush=True)
    depth_model = timm.create_model(depth_id, pretrained=True, num_classes=0).to(device).eval()
    depth_tf = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dep_embs: List[np.ndarray] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in tqdm(range(0, n_total, args.batch_size), desc="ConvNeXt-T-Depth"):
            chunk = dep_all[i : i + args.batch_size]
            flat_t = torch.stack([depth_tf(Image.fromarray(im)) for views in chunk for im in views], dim=0).to(device)
            feats = depth_model(flat_t).float().cpu().numpy()
            dep_embs.append(feats.reshape(len(chunk), n_views, -1).mean(axis=1).astype(np.float32))
    X_depth = np.concatenate(dep_embs, axis=0)
    del depth_model, dep_all
    torch.cuda.empty_cache()

    # 4. 3D Point Cloud via BAAI/Uni3D uni3d-s (384D pre-projection backbone) on RTX A6000
    print("[modelnet40_full] Extracting 3D point cloud embeddings (BAAI/Uni3D uni3d-s) on GPU ...", flush=True)
    ckpt_path = hf_hub_download("BAAI/Uni3D", "modelzoo/uni3d-s/model.pt")
    pc_model, pc_dim = _build_pure_pytorch_uni3d_s(ckpt_path, device=device)
    pc_id = f"BAAI/Uni3D (modelzoo/uni3d-s/model.pt, {pc_dim}D pre-proj)"
    pc_embs: List[np.ndarray] = []
    with torch.no_grad():
        for i in tqdm(range(0, n_total, args.batch_size), desc="Uni3D-S-PC"):
            batch_np = np.stack([_normalize_pc(p) for p in all_pts[i : i + args.batch_size]], axis=0)
            batch_t = torch.from_numpy(batch_np).to(device)
            feats = pc_model(batch_t).float().cpu().numpy().astype(np.float32)
            pc_embs.append(feats)
    X_pc = np.concatenate(pc_embs, axis=0)
    del pc_model
    torch.cuda.empty_cache()

    # 5. Text via BAAI/bge-base-en-v1.5 (768D)
    text_id = "BAAI/bge-base-en-v1.5"
    print(f"[modelnet40_full] Extracting class text embeddings ({text_id}) ...", flush=True)
    txt_tok = AutoTokenizer.from_pretrained(text_id)
    txt_model = AutoModel.from_pretrained(text_id).to(device).eval()
    class_template_embs = np.zeros((len(MODELNET40_CLASSES), len(TEXT_TEMPLATES), 768), dtype=np.float32)
    with torch.no_grad():
        for c_idx, cname in enumerate(MODELNET40_CLASSES):
            prompts = [tpl.format(cname) for tpl in TEXT_TEMPLATES]
            enc = txt_tok(prompts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = txt_model(**enc).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
            out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8
            class_template_embs[c_idx] = out
    del txt_model
    class_text_prototypes = class_template_embs.mean(axis=1)
    class_text_prototypes /= np.linalg.norm(class_text_prototypes, axis=-1, keepdims=True) + 1e-8

    rng = np.random.default_rng(args.seed)
    tpl_idx = rng.integers(0, len(TEXT_TEMPLATES), size=n_total)
    X_text = np.zeros((n_total, class_template_embs.shape[-1]), dtype=np.float32)
    for i in range(n_train):
        X_text[i] = class_template_embs[all_labels[i], tpl_idx[i]]
    for i in range(n_train, n_total):
        X_text[i] = class_text_prototypes[all_labels[i]]

    def _nn1_acc(Xtr, ytr, Xte, yte) -> float:
        tr = Xtr / (np.linalg.norm(Xtr, axis=-1, keepdims=True) + 1e-8)
        te = Xte / (np.linalg.norm(Xte, axis=-1, keepdims=True) + 1e-8)
        pred = ytr[np.argmax(te @ tr.T, axis=1)]
        return float(np.mean(pred == yte))

    raw_nn1 = {
        "rgb": round(_nn1_acc(X_rgb[:n_train], train_labels, X_rgb[n_train:], test_labels), 4),
        "depth": round(_nn1_acc(X_depth[:n_train], train_labels, X_depth[n_train:], test_labels), 4),
        "pointcloud": round(_nn1_acc(X_pc[:n_train], train_labels, X_pc[n_train:], test_labels), 4),
    }
    print(f"[modelnet40_full] Raw frozen 1-NN test accuracy: {raw_nn1}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "suite": "modelnet40_4mod",
        "variant": "full_official_768_gpu",
        "dataset_id": "jxie/modelnet40-2048",
        "task_type": "4mod_retrieval_and_classification",
        "modalities": ["rgb", "depth", "pointcloud", "text"],
        "encoders": {
            "rgb": vision_id,
            "depth": f"timm/{depth_id}",
            "pointcloud": pc_id,
            "text": text_id,
        },
        "dims": {
            "rgb": int(X_rgb.shape[1]),
            "depth": int(X_depth.shape[1]),
            "pointcloud": int(X_pc.shape[1]),
            "text": int(X_text.shape[1]),
        },
        "n_classes": len(MODELNET40_CLASSES),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "raw_frozen_1nn_test_acc": raw_nn1,
        "seed": int(args.seed),
        "device": device,
        "gpu_name": status.name,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    np.savez_compressed(
        out_path,
        train_rgb=X_rgb[:n_train],
        test_rgb=X_rgb[n_train:],
        train_depth=X_depth[:n_train],
        test_depth=X_depth[n_train:],
        train_pointcloud=X_pc[:n_train],
        test_pointcloud=X_pc[n_train:],
        train_text=X_text[:n_train],
        test_text=X_text[n_train:],
        class_text_prototypes=class_text_prototypes,
        class_names=np.array(MODELNET40_CLASSES),
        train_labels=train_labels,
        test_labels=test_labels,
        metadata_json=np.array(json.dumps(metadata)),
    )
    print(f"[modelnet40_full] Saved {out_path} in {metadata['elapsed_sec']}s", flush=True)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
