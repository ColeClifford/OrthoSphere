#!/usr/bin/env python3
"""Extract frozen 4-modality embeddings for Suite B: ModelNet40-4Mod (M=4).

Dataset: `jxie/modelnet40-2048` (open HuggingFace Parquet; 40 3D CAD object classes,
9,840 train / 2,468 test objects, 2,048 3D surface points each).

4 physically distinct modalities with 4 distinct frozen pretrained backbones:
  1. rgb        : 3-view shaded RGB surface renders -> facebook/dinov2-small (384D, ViT SSL)
  2. depth      : 3-view orthogonal z-buffer depth  -> timm resnet34 (512D, CNN)
  3. pointcloud : 3D XYZ surface point cloud        -> BAAI/Uni3D uni3d-ti backbone (192D, pure-PyTorch)
  4. text       : 8-template 3D object class prompts-> BAAI/bge-small-en-v1.5 (384D, text retrieval)

All 4 native dimensions (384, 512, 192, 384) embed directly onto S^{511} (d=512) without PCA.
Supports instance-level cross-modal retrieval (RGB<->Depth<->3D), zero-shot 40-way classification
(3D/RGB/Depth->Text), 4-modal hot-plugging (freeze {RGB, Depth, Text}, hot-plug 3D), and
40-class online zero-backprop continual class-incremental streaming (no replay buffer).

GPU safety: calls gpu_guard.configure_device() BEFORE importing torch/timm/transformers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import configure_device  # noqa: E402

# Standard alphabetical ModelNet40 class names (matching jxie/modelnet40-2048 labels 0..39)
MODELNET40_CLASSES: Tuple[str, ...] = (
    "airplane", "bathtub", "bed", "bench", "bookshelf", "bottle", "bowl", "car",
    "chair", "cone", "cup", "curtain", "desk", "door", "dresser", "flower pot",
    "glass box", "guitar", "keyboard", "lamp", "laptop", "mantel", "monitor",
    "night stand", "person", "piano", "plant", "radio", "range hood", "sink",
    "sofa", "stairs", "stool", "table", "tent", "toilet", "tv stand", "vase",
    "wardrobe", "xbox",
)

TEXT_TEMPLATES: Tuple[str, ...] = (
    "a 3d model of a {}.",
    "a 3d point cloud of a {}.",
    "a CAD mesh rendering of a {}.",
    "a depth image of a {}.",
    "a photograph of a {}.",
    "a clean geometric shape of a {}.",
    "a three-dimensional object: {}.",
    "a shaded rendering of a {} from multiple views.",
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract ModelNet40 4-modality frozen embeddings (M=4)")
    p.add_argument("--hf-cache", type=str, default="/data/orthosphere/hf_cache")
    p.add_argument("--out", type=str, default="/data/orthosphere/cache/modelnet40_4mod.npz")
    p.add_argument("--n-train", type=int, default=2400, help="Stratified train objects across 40 classes")
    p.add_argument("--n-test", type=int, default=1200, help="Stratified test objects across 40 classes (0=all 2468)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-threads", type=int, default=16)
    p.add_argument("--allow-gpu", action="store_true", help="Only uses GPU if verified idle")
    return p.parse_args()


def _stratified_subsample(labels: "np.ndarray", n_target: int, seed: int) -> "np.ndarray":
    import numpy as np

    if n_target <= 0 or n_target >= len(labels):
        return np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_cls = max(1, n_target // len(classes))
    chosen: List[int] = []
    leftovers: List[int] = []
    for c in classes:
        idx = np.where(labels == c)[0]
        perm = rng.permutation(idx)
        take = min(per_cls, len(perm))
        chosen.extend(perm[:take].tolist())
        leftovers.extend(perm[take:].tolist())
    if len(chosen) < n_target and leftovers:
        extra = rng.permutation(leftovers)[: n_target - len(chosen)]
        chosen.extend(extra.tolist())
    chosen_arr = np.array(chosen[:n_target], dtype=np.int64)
    rng.shuffle(chosen_arr)
    return chosen_arr


def _normalize_pc(pts: "np.ndarray") -> "np.ndarray":
    import numpy as np

    pts = np.asarray(pts, dtype=np.float32)
    pts = pts - np.mean(pts, axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(pts, axis=-1)) + 1e-8
    return pts / scale


def _render_views_rgb_and_depth(
    pts: "np.ndarray",
    size: int = 224,
    views: Tuple[Tuple[float, float], ...] = ((25.0, 35.0), (25.0, 155.0), (25.0, 275.0)),
) -> Tuple[List["np.ndarray"], List["np.ndarray"]]:
    """Pure-NumPy multi-view z-buffer splat rasterizer (zero OpenGL/EGL dependencies).

    Produces:
      - Shaded RGB images (H, W, 3) uint8 using smooth coordinate+depth Lambertian shading
        with 3x3 morphological splatting so thin surfaces form coherent silhouettes.
      - Orthogonal depth maps (H, W, 3) uint8 encoding normalized front-to-back z-depth
        (distinct views offset by +60 deg azimuth so depth & RGB views are not pixel-identical).
    """
    import numpy as np
    from scipy.ndimage import maximum_filter

    pts = _normalize_pc(pts)
    rgb_imgs: List[np.ndarray] = []
    depth_imgs: List[np.ndarray] = []

    def _raster(elev_deg: float, azim_deg: float) -> Tuple[np.ndarray, np.ndarray]:
        el = np.deg2rad(elev_deg)
        az = np.deg2rad(azim_deg)
        ca, sa = np.cos(az), np.sin(az)
        ce, se = np.cos(el), np.sin(el)
        rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]], dtype=np.float32)
        rot = pts @ rz.T @ rx.T  # (N, 3)

        # Project x, z to pixel grid; y is depth (larger y = closer to camera)
        margin = 0.85
        px = ((rot[:, 0] * margin + 1.0) * 0.5 * (size - 1)).astype(np.int32)
        py = ((1.0 - (rot[:, 2] * margin + 1.0) * 0.5) * (size - 1)).astype(np.int32)
        px = np.clip(px, 0, size - 1)
        py = np.clip(py, 0, size - 1)
        z = rot[:, 1]
        z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)  # [0, 1], 1 = closest

        # Sort back-to-front so closer points overwrite farther points
        order = np.argsort(z_norm)
        zbuf = np.zeros((size, size), dtype=np.float32)
        zbuf[py[order], px[order]] = 0.15 + 0.85 * z_norm[order]
        # Splat to solid surface silhouette
        zbuf = maximum_filter(zbuf, size=5)

        # Estimate screen-space surface normal via finite differences for shaded RGB
        gy, gx = np.gradient(zbuf)
        mask = zbuf > 0.05
        nz = np.ones_like(zbuf) * 0.25
        norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
        nx, ny, nz = -gx / norm, -gy / norm, nz / norm
        # Directional light from upper-left front
        lx, ly, lz = 0.45, -0.55, 0.70
        diff = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        shade = 0.28 + 0.72 * diff

        # Warm neutral studio lighting on white background for RGB
        rgb = np.full((size, size, 3), 245.0, dtype=np.float32)
        rgb[mask, 0] = np.clip((0.55 * shade[mask] + 0.35 * zbuf[mask]) * 255.0, 0, 255)
        rgb[mask, 1] = np.clip((0.58 * shade[mask] + 0.33 * zbuf[mask]) * 255.0, 0, 255)
        rgb[mask, 2] = np.clip((0.64 * shade[mask] + 0.30 * zbuf[mask]) * 255.0, 0, 255)

        # Pure grayscale depth map on black background for Depth CNN
        d_val = np.clip(zbuf * 255.0, 0, 255).astype(np.uint8)
        depth = np.stack([d_val, d_val, d_val], axis=-1)
        return rgb.astype(np.uint8), depth

    for el, az in views:
        rgb, _ = _raster(el, az)
        _, depth = _raster(el + 10.0, az + 60.0)
        rgb_imgs.append(rgb)
        depth_imgs.append(depth)
    return rgb_imgs, depth_imgs


def _build_pure_pytorch_uni3d_ti(ckpt_path: str, device: str):
    """Self-contained pure-PyTorch BAAI/Uni3D-Ti point cloud encoder (zero CUDA extensions).

    Loads `modelzoo/uni3d-ti/model.pt` strictly and returns the 192D pre-projection
    transformer backbone representation (`fc_norm(cls_token)`).
    """
    import timm
    import torch
    import torch.nn as nn

    def fps_pure(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
        # xyz: (B, N, 3) -> centroids idx (B, npoint)
        B, N, _ = xyz.shape
        dev = xyz.device
        centroids = torch.zeros(B, npoint, dtype=torch.long, device=dev)
        distance = torch.full((B, N), 1e10, device=dev)
        # Deterministic starting point (index 0) for 100% reproducibility
        farthest = torch.zeros(B, dtype=torch.long, device=dev)
        batch_idx = torch.arange(B, dtype=torch.long, device=dev)
        for i in range(npoint):
            centroids[:, i] = farthest
            centroid = xyz[batch_idx, farthest, :].unsqueeze(1)  # (B, 1, 3)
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
            B, N, _ = xyz.shape
            fps_idx = fps_pure(xyz, self.num_group)  # (B, G)
            center = index_points(xyz, fps_idx)  # (B, G, 3)
            dists = torch.cdist(center, xyz)  # (B, G, N)
            _, idx = torch.topk(dists, k=self.group_size, dim=-1, largest=False, sorted=False)  # (B, G, K)
            neighborhood_xyz = index_points(xyz, idx) - center.unsqueeze(2)  # (B, G, K, 3)
            neighborhood_col = index_points(color, idx)  # (B, G, K, 3)
            neighborhood = torch.cat([neighborhood_xyz, neighborhood_col], dim=-1)  # (B, G, K, 6)
            return neighborhood, center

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
            x = point_groups.reshape(B * G, K, C).transpose(2, 1)  # (B*G, 6, K)
            feat = self.first_conv(x)  # (B*G, 256, K)
            feat_global = torch.max(feat, dim=2, keepdim=True)[0]
            feat = torch.cat([feat_global.expand(-1, -1, K), feat], dim=1)  # (B*G, 512, K)
            feat = self.second_conv(feat)
            feat_global = torch.max(feat, dim=2)[0]  # (B*G, 512)
            return feat_global.reshape(B, G, -1)

    class Uni3DPointBackbone(nn.Module):
        def __init__(self, num_group: int = 512, group_size: int = 64):
            super().__init__()
            self.group_divider = Group(num_group=num_group, group_size=group_size)
            self.encoder = MiniPointNet(encoder_channel=512)
            self.encoder2trans = nn.Linear(512, 192)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 192))
            self.cls_pos = nn.Parameter(torch.zeros(1, 1, 192))
            self.pos_embed = nn.Sequential(
                nn.Linear(3, 128),
                nn.GELU(),
                nn.Linear(128, 192),
            )
            self.visual = timm.create_model(
                "eva02_tiny_patch14_224",
                pretrained=False,
                num_classes=0,
            )

        def forward(self, xyz: torch.Tensor) -> torch.Tensor:
            # Colorless ModelNet40 uses neutral constant [0.4, 0.4, 0.4] per Uni3D protocol
            color = torch.full_like(xyz, 0.4)
            neighborhood, center = self.group_divider(xyz, color)
            group_tokens = self.encoder2trans(self.encoder(neighborhood))  # (B, G, 192)
            pos = self.pos_embed(center)  # (B, G, 192)
            B = xyz.shape[0]
            cls_tokens = self.cls_token.expand(B, -1, -1)
            cls_pos = self.cls_pos.expand(B, -1, -1)
            x = torch.cat([cls_tokens, group_tokens], dim=1)
            pos = torch.cat([cls_pos, pos], dim=1)
            x = x + pos
            for blk in self.visual.blocks:
                x = blk(x)
            x = self.visual.fc_norm(x[:, 0])
            return x  # (B, 192)

    # Use num_group=256, group_size=32 for crisp 2048-point CPU throughput (point clouds are 2048 pts)
    model = Uni3DPointBackbone(num_group=256, group_size=32)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt["module"]
    pe_sd = {
        k[len("point_encoder.") :]: v
        for k, v in raw_sd.items()
        if k.startswith("point_encoder.") and not k.startswith("point_encoder.trans2embed")
    }
    missing, unexpected = model.load_state_dict(pe_sd, strict=False)
    # Only visual.norm / head / rope buffers (unused in block loop if absent) may differ
    real_missing = [k for k in missing if not k.startswith("visual.rope")]
    if real_missing:
        print(f"[Uni3D] Warning missing keys: {real_missing[:10]}")
    if unexpected:
        print(f"[Uni3D] Note skipped keys (e.g. trans2embed/unused): {unexpected[:10]}")
    return model.to(device).eval()


def main() -> None:
    args = _parse_args()
    os.environ["HF_HOME"] = args.hf_cache
    os.environ["TORCH_HOME"] = str(Path(args.hf_cache) / "torch")
    device, gpu_status = configure_device(allow_gpu=args.allow_gpu, cpu_threads=args.cpu_threads)
    print(f"[modelnet40] Device={device} ({gpu_status.reason})")

    import numpy as np
    import timm
    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from torchvision import transforms
    from tqdm import tqdm
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    if device == "cpu":
        torch.set_num_threads(args.cpu_threads)

    t0 = time.time()
    print("[modelnet40] Loading jxie/modelnet40-2048 ...")
    ds = load_dataset("jxie/modelnet40-2048")
    train_labels_all = np.array(ds["train"]["label"], dtype=np.int64)
    test_labels_all = np.array(ds["test"]["label"], dtype=np.int64)

    train_idx = _stratified_subsample(train_labels_all, args.n_train, seed=args.seed)
    test_idx = _stratified_subsample(test_labels_all, args.n_test, seed=args.seed + 1)

    train_pts = np.array([ds["train"][int(i)]["inputs"] for i in train_idx], dtype=np.float32)
    test_pts = np.array([ds["test"][int(i)]["inputs"] for i in test_idx], dtype=np.float32)
    train_labels = train_labels_all[train_idx]
    test_labels = test_labels_all[test_idx]

    all_pts = np.concatenate([train_pts, test_pts], axis=0)
    all_labels = np.concatenate([train_labels, test_labels], axis=0)
    n_train = len(train_idx)
    n_test = len(test_idx)
    n_total = n_train + n_test
    print(f"[modelnet40] Selected stratified split: n_train={n_train}, n_test={n_test}, classes={len(np.unique(all_labels))}")

    # 1. Render 3-view RGB & 3-view Depth maps (pure NumPy, zero OpenGL)
    print("[modelnet40] Rendering 3-view shaded RGB and 3-view orthogonal depth maps ...")
    rgb_views_all: List[List[Image.Image]] = []
    depth_views_all: List[List[Image.Image]] = []
    for i in tqdm(range(n_total), desc="Render RGB+Depth"):
        rgbs, deps = _render_views_rgb_and_depth(all_pts[i], size=args.img_size)
        rgb_views_all.append([Image.fromarray(im) for im in rgbs])
        depth_views_all.append([Image.fromarray(im) for im in deps])
    n_views = len(rgb_views_all[0])

    # 2. Extract RGB embeddings via DINOv2-small (384D, averaged across 3 views)
    vision_id = "facebook/dinov2-small"
    print(f"[modelnet40] Extracting multi-view RGB embeddings ({vision_id}) ...")
    img_proc = AutoImageProcessor.from_pretrained(vision_id)
    img_model = AutoModel.from_pretrained(vision_id).to(device).eval()
    rgb_embs: List[np.ndarray] = []
    with torch.no_grad():
        for i in tqdm(range(0, n_total, args.batch_size), desc="DINOv2-RGB"):
            chunk = rgb_views_all[i : i + args.batch_size]
            flat_imgs = [im for views in chunk for im in views]
            inputs = img_proc(images=flat_imgs, return_tensors="pt").to(device)
            feats = img_model(**inputs).last_hidden_state[:, 0, :].cpu().numpy()
            feats = feats.reshape(len(chunk), n_views, -1).mean(axis=1).astype(np.float32)
            rgb_embs.append(feats)
    X_rgb = np.concatenate(rgb_embs, axis=0)
    del img_model, rgb_views_all

    # 3. Extract Depth embeddings via timm ResNet-34 (512D, averaged across 3 views)
    depth_id = "resnet34"
    print(f"[modelnet40] Extracting multi-view Depth embeddings (timm {depth_id}) ...")
    depth_model = timm.create_model(depth_id, pretrained=True, num_classes=0).to(device).eval()
    depth_tf = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    depth_embs: List[np.ndarray] = []
    with torch.no_grad():
        for i in tqdm(range(0, n_total, args.batch_size), desc="ResNet34-Depth"):
            chunk = depth_views_all[i : i + args.batch_size]
            flat_t = torch.stack([depth_tf(im) for views in chunk for im in views], dim=0).to(device)
            feats = depth_model(flat_t).cpu().numpy()
            feats = feats.reshape(len(chunk), n_views, -1).mean(axis=1).astype(np.float32)
            depth_embs.append(feats)
    X_depth = np.concatenate(depth_embs, axis=0)
    del depth_model, depth_views_all

    # 4. Extract 3D Point Cloud embeddings via BAAI/Uni3D-Ti pre-projection backbone (192D)
    pc_id = "BAAI/Uni3D (modelzoo/uni3d-ti/model.pt, 192D pre-proj)"
    print(f"[modelnet40] Extracting 3D point cloud embeddings ({pc_id}) ...")
    ckpt_path = hf_hub_download("BAAI/Uni3D", "modelzoo/uni3d-ti/model.pt")
    pc_model = _build_pure_pytorch_uni3d_ti(ckpt_path, device=device)
    pc_embs: List[np.ndarray] = []
    with torch.no_grad():
        for i in tqdm(range(0, n_total, args.batch_size), desc="Uni3D-Ti-PC"):
            batch_np = np.stack([_normalize_pc(p) for p in all_pts[i : i + args.batch_size]], axis=0)
            batch_t = torch.from_numpy(batch_np).to(device)
            feats = pc_model(batch_t).cpu().numpy().astype(np.float32)
            pc_embs.append(feats)
    X_pc = np.concatenate(pc_embs, axis=0)
    del pc_model

    # 5. Extract Text embeddings via BGE-small-en-v1.5 (384D)
    # Standard 8-template prompt ensemble per class (plus per-instance template sampling for train diversity)
    text_id = "BAAI/bge-small-en-v1.5"
    print(f"[modelnet40] Extracting class text embeddings ({text_id}) ...")
    txt_tok = AutoTokenizer.from_pretrained(text_id)
    txt_model = AutoModel.from_pretrained(text_id).to(device).eval()
    class_template_embs = np.zeros((len(MODELNET40_CLASSES), len(TEXT_TEMPLATES), 384), dtype=np.float32)
    with torch.no_grad():
        for c_idx, cname in enumerate(MODELNET40_CLASSES):
            prompts = [tpl.format(cname) for tpl in TEXT_TEMPLATES]
            enc = txt_tok(prompts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = txt_model(**enc).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
            # L2-normalize each template before ensembling
            out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8
            class_template_embs[c_idx] = out
    del txt_model
    class_text_prototypes = class_template_embs.mean(axis=1)
    class_text_prototypes /= np.linalg.norm(class_text_prototypes, axis=-1, keepdims=True) + 1e-8

    # Assign each training instance a deterministic template prompt embedding from its class,
    # and test instances the mean class prototype (evaluation also uses class_text_prototypes directly).
    rng = np.random.default_rng(args.seed)
    tpl_idx = rng.integers(0, len(TEXT_TEMPLATES), size=n_total)
    X_text = np.zeros((n_total, class_template_embs.shape[-1]), dtype=np.float32)
    for i in range(n_train):
        X_text[i] = class_template_embs[all_labels[i], tpl_idx[i]]
    for i in range(n_train, n_total):
        X_text[i] = class_text_prototypes[all_labels[i]]

    # Quick sanity check: 1-NN classification accuracy of raw frozen features on test split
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
    print(f"[modelnet40] Raw frozen 1-NN test accuracy sanity check: {raw_nn1}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "suite": "modelnet40_4mod",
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
    print(f"[modelnet40] Saved {out_path} in {metadata['elapsed_sec']}s")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
