#!/usr/bin/env python3
"""Extract frozen 3-modality embeddings for VGGSound (Video RGB + Natural Environmental Audio + Text).

Produces `/data/orthosphere/cache/vggsound_3mod.npz` from open HuggingFace `11hu83/vggsound` shards:
  - Video (768D): `facebook/dinov2-base` mean-pooled over 3 evenly spaced RGB frames per clip
  - Audio (768D): `MIT/ast-finetuned-audioset-10-10-0.4593` (Audio Spectrogram Transformer, AudioSet-pretrained)
  - Text  (768D): `BAAI/bge-base-en-v1.5` on `"a video and sound of {class_name}"` + unique class prototypes

Stratified 80/20 train/test split over all clips belonging to classes with >= 4 clips in the shards.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gpu_guard import query_gpu_status  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract frozen DINOv2-B + AST-AudioSet + BGE-B embeddings on VGGSound")
    p.add_argument("--data-dir", type=str, default="/data/orthosphere/datasets/vggsound")
    p.add_argument("--out", type=str, default="/data/orthosphere/cache/vggsound_3mod.npz")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--min-per-class", type=int, default=4)
    return p.parse_args()


def _decode_video_3frames(video_bytes: bytes) -> List["Image.Image"]:
    import av
    from PIL import Image

    with av.open(io.BytesIO(video_bytes)) as container:
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"
        frames = [f.to_image().convert("RGB").resize((224, 224)) for f in container.decode(stream)]
    if not frames:
        with av.open(io.BytesIO(video_bytes)) as container:
            stream = container.streams.video[0]
            frames = []
            for idx, f in enumerate(container.decode(stream)):
                if idx % 30 == 0:
                    frames.append(f.to_image().convert("RGB").resize((224, 224)))
                if len(frames) >= 5:
                    break
    if not frames:
        raise ValueError("Empty video stream")
    n = len(frames)
    idxs = [0, n // 2, n - 1]
    return [frames[min(max(i, 0), n - 1)] for i in idxs]


def _decode_audio_16k(audio_bytes: bytes) -> "np.ndarray":
    import librosa
    import numpy as np
    import soundfile as sf

    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    # Trim/pad cleanly to <= 10.0 seconds (160,000 samples)
    max_len = 160000
    if len(wav) > max_len:
        wav = wav[:max_len]
    elif len(wav) < 16000:
        wav = np.pad(wav, (0, 16000 - len(wav)))
    return wav.astype(np.float32)


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    use_gpu = status.available and status.idle
    if not use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from transformers import ASTFeatureExtractor, ASTModel, AutoImageProcessor, AutoModel, AutoTokenizer

    device = torch.device("cuda" if use_gpu else "cpu")
    print(f"[extract_vggsound] device={device} ({status.reason})", flush=True)
    t0 = time.perf_counter()

    data_dir = Path(args.data_dir)
    label_map: Dict[str, str] = {}
    with open(data_dir / "metadata.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            # file_name looks like "video/glLQrEijrKg_000300/video.mp4"
            parts = row["file_name"].split("/")
            vid_id = parts[1] if len(parts) >= 2 else Path(row["file_name"]).stem
            label_map[vid_id] = row["text"].strip()

    shards = sorted(data_dir.glob("vggsound_test_*.parquet"))
    print(f"[extract_vggsound] Found {len(shards)} parquet shards, {len(label_map)} metadata rows", flush=True)

    # First pass: collect valid clips & decode keyframes + audio in parallel (PyAV releases GIL!)
    from concurrent.futures import ThreadPoolExecutor

    def _decode_one(args_tuple):
        vid, vb, ab = args_tuple
        lbl = label_map.get(vid)
        if not lbl or not vb or not ab:
            return None
        try:
            frames = _decode_video_3frames(vb)
            wav = _decode_audio_16k(ab)
            if float(np.max(np.abs(wav))) < 1e-5:
                return None
            return (vid, lbl, frames, wav)
        except Exception:
            return None

    raw_items: List[Tuple[str, str, List, np.ndarray]] = []
    skipped = 0
    for sp in shards:
        tbl = pq.read_table(sp, columns=["video_id", "video", "audio"])
        rows = list(zip(tbl["video_id"].to_pylist(), tbl["video"].to_pylist(), tbl["audio"].to_pylist()))
        with ThreadPoolExecutor(max_workers=12) as ex:
            for res in ex.map(_decode_one, rows):
                if res is None:
                    skipped += 1
                else:
                    raw_items.append(res)
        print(f"[extract_vggsound] Decoded shard {sp.name} -> total valid={len(raw_items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Filter to classes with >= min_per_class clips so stratified 80/20 split is clean
    counts = Counter(x[1] for x in raw_items)
    valid_classes = sorted(c for c, cnt in counts.items() if cnt >= args.min_per_class)
    cls_to_id = {c: i for i, c in enumerate(valid_classes)}
    items = [x for x in raw_items if x[1] in cls_to_id]
    n_clips = len(items)
    n_classes = len(valid_classes)
    print(f"[extract_vggsound] Decoded {n_clips} valid clips across {n_classes} natural sound-event classes (skipped={skipped}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1) Extract Video embeddings via frozen facebook/dinov2-base (768D, 3-frame mean)
    print("[extract_vggsound] Extracting DINOv2-Base (768D) video features...", flush=True)
    v_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    v_model = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    vid_embs = np.zeros((n_clips, 768), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_clips, args.batch_size):
            batch = items[i : i + args.batch_size]
            flat_imgs = [im for x in batch for im in x[2]]
            inp = v_proc(images=flat_imgs, return_tensors="pt").to(device)
            out = v_model(**inp).last_hidden_state[:, 0, :]  # (3*B, 768)
            out = out.view(len(batch), 3, 768).mean(dim=1)
            vid_embs[i : i + len(batch)] = out.cpu().numpy().astype(np.float32)
    del v_model, v_proc
    if use_gpu:
        torch.cuda.empty_cache()

    # 2) Extract Environmental Audio embeddings via frozen MIT/ast-finetuned-audioset-10-10-0.4593 (768D)
    print("[extract_vggsound] Extracting AST-AudioSet (768D) natural environmental audio features...", flush=True)
    ast_id = "MIT/ast-finetuned-audioset-10-10-0.4593"
    a_proc = ASTFeatureExtractor.from_pretrained(ast_id)
    a_model = ASTModel.from_pretrained(ast_id).to(device).eval()
    aud_embs = np.zeros((n_clips, 768), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_clips, args.batch_size):
            batch = items[i : i + args.batch_size]
            wavs = [x[3] for x in batch]
            inp = a_proc(wavs, sampling_rate=16000, return_tensors="pt").to(device)
            out = a_model(**inp).pooler_output  # (B, 768)
            aud_embs[i : i + len(batch)] = out.cpu().numpy().astype(np.float32)
    del a_model, a_proc
    if use_gpu:
        torch.cuda.empty_cache()

    # 3) Extract Text embeddings via frozen BAAI/bge-base-en-v1.5 (768D)
    print("[extract_vggsound] Extracting BGE-Base (768D) text embeddings...", flush=True)
    bge_id = "BAAI/bge-base-en-v1.5"
    t_tok = AutoTokenizer.from_pretrained(bge_id)
    t_model = AutoModel.from_pretrained(bge_id).to(device).eval()
    prompts = [f"a video and sound of {c}" for c in valid_classes]
    proto_embs = np.zeros((n_classes, 768), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_classes, 64):
            inp = t_tok(prompts[i : i + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            out = t_model(**inp).last_hidden_state[:, 0, :]
            proto_embs[i : i + len(out)] = out.cpu().numpy().astype(np.float32)
    del t_model, t_tok
    if use_gpu:
        torch.cuda.empty_cache()

    labels = np.array([cls_to_id[x[1]] for x in items], dtype=np.int64)
    txt_embs = proto_embs[labels].astype(np.float32)

    # Stratified 80/20 train/test split
    rng = np.random.default_rng(42)
    tr_idx_l, te_idx_l = [], []
    for c_id in range(n_classes):
        ci = np.where(labels == c_id)[0]
        rng.shuffle(ci)
        n_te = max(1, int(round(0.20 * len(ci))))
        te_idx_l.append(ci[:n_te])
        tr_idx_l.append(ci[n_te:])
    tr_idx = np.sort(np.concatenate(tr_idx_l))
    te_idx = np.sort(np.concatenate(te_idx_l))

    meta = {
        "suite": "vggsound_3mod",
        "source": "11hu83/vggsound (Chen et al., ICASSP 2020; shards 0000-0005)",
        "task_type": "3mod_audiovisual_classification_and_retrieval",
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "n_classes": int(n_classes),
        "modalities": ["video", "audio", "text"],
        "encoders": {
            "video": "facebook/dinov2-base (768D, 3-frame mean)",
            "audio": "MIT/ast-finetuned-audioset-10-10-0.4593 (768D, AudioSet AST)",
            "text": "BAAI/bge-base-en-v1.5 (768D)",
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        train_video=vid_embs[tr_idx],
        test_video=vid_embs[te_idx],
        train_audio=aud_embs[tr_idx],
        test_audio=aud_embs[te_idx],
        train_text=txt_embs[tr_idx],
        test_text=txt_embs[te_idx],
        train_labels=labels[tr_idx],
        test_labels=labels[te_idx],
        class_text_prototypes=proto_embs,
        class_names=np.array(valid_classes),
        metadata_json=json.dumps(meta),
    )
    print(f"[extract_vggsound] Saved {out_path} (train={len(tr_idx)}, test={len(te_idx)}, classes={n_classes}) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
