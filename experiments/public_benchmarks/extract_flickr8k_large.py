#!/usr/bin/env python3
"""GPU-accelerated large-backbone extraction for Suite A Scale-Up: Flickr8k-Audio Large (M=3).

Extracts up to 7,000 unique 1-to-1 paired (image, spoken_audio, written_text) triplets
(6,000 train / 1,000 test — standard Karpathy Flickr8k scale!) using large single-modality
foundation backbones on RTX A6000:
  1. image : facebook/dinov2-large       (1024D, pure vision SSL)
  2. audio : openai/whisper-small        (768D, encoder-only masked mean pool over speech frames)
  3. text  : BAAI/bge-large-en-v1.5      (1024D, pure text retrieval)

All three backbones were trained independently on single-modality data and embed natively
onto S^{1023} (d=1024, heterogeneous dims 1024/768/1024, zero PCA).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import query_gpu_status  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract Flickr8k-Audio Large (1024D/768D/1024D) on GPU")
    p.add_argument("--hf-cache", type=str, default="/data/orthosphere/hf_cache")
    p.add_argument("--out", type=str, default="/data/orthosphere/cache/flickr8k_large.npz")
    p.add_argument("--n-train", type=int, default=6000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _load_pil_image(obj: Any):
    from PIL import Image

    if isinstance(obj, Image.Image):
        return obj.convert("RGB")
    if isinstance(obj, dict):
        if obj.get("bytes") is not None:
            return Image.open(io.BytesIO(obj["bytes"])).convert("RGB")
        if obj.get("path"):
            return Image.open(obj["path"]).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(obj)}")


def _load_audio_16k(obj: Any) -> Tuple["np.ndarray", int]:
    import librosa
    import numpy as np
    import soundfile as sf

    if isinstance(obj, dict):
        if obj.get("bytes") is not None:
            wav, sr = sf.read(io.BytesIO(obj["bytes"]), dtype="float32")
        elif obj.get("array") is not None:
            wav = np.asarray(obj["array"], dtype=np.float32)
            sr = int(obj.get("sampling_rate", 16000))
        elif obj.get("path"):
            wav, sr = sf.read(obj["path"], dtype="float32")
        else:
            raise ValueError(f"Empty audio dict: {list(obj.keys())}")
    else:
        raise TypeError(f"Unsupported audio type: {type(obj)}")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        sr = 16000
    return wav.astype(np.float32), sr


def _load_paired_triplets(n_total: int, seed: int) -> List[Dict[str, Any]]:
    import numpy as np
    from datasets import Audio, Image as HFImage, load_dataset

    repo = "deep9539/flickr-audio-image"
    ds_qrels = load_dataset(repo, "qrels", split="train")
    ds_img = load_dataset(repo, "images", split="train").cast_column("image", HFImage(decode=False))

    img_map: Dict[str, int] = {}
    for idx, img_id in enumerate(ds_img["id"]):
        key = str(img_id).strip()
        if key not in img_map:
            img_map[key] = idx

    audio_to_img: Dict[str, str] = {}
    for img_id, aud_id in zip(ds_qrels["image_id"], ds_qrels["audio_id"]):
        ik = str(img_id).strip()
        ak = str(aud_id).strip()
        if ik in img_map:
            audio_to_img[ak] = ik

    print(f"[flickr8k_large] Streaming audio shards to collect {n_total} unique paired images ...", flush=True)
    ds_aud = load_dataset(repo, "audio", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    records: List[Dict[str, Any]] = []
    seen_imgs = set()
    for row in ds_aud:
        ak = str(row["id"]).strip()
        ik = audio_to_img.get(ak)
        if ik is None or ik in seen_imgs:
            continue
        img_row = ds_img[img_map[ik]]
        caption = str(img_row["text"]).strip()
        if not caption:
            continue
        seen_imgs.add(ik)
        records.append(
            {
                "id": ik,
                "audio_id": ak,
                "image": img_row["image"],
                "audio": row["audio"],
                "text": caption,
            }
        )
        if len(records) % 1000 == 0:
            print(f"[flickr8k_large]   collected {len(records)}/{n_total} ...", flush=True)
        if len(records) >= n_total:
            break

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    records = [records[int(i)] for i in order]
    print(f"[flickr8k_large] Collected {len(records)} unique paired triplets.", flush=True)
    return records


def main() -> None:
    args = _parse_args()
    os.environ["HF_HOME"] = args.hf_cache
    os.environ["TORCH_HOME"] = str(Path(args.hf_cache) / "torch")
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=5.0)
    if not (status.available and status.idle):
        raise RuntimeError(f"GPU safety abort: {status.reason}")

    import numpy as np
    import torch
    from tqdm import tqdm
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        AutoTokenizer,
        WhisperFeatureExtractor,
        WhisperModel,
    )

    device = "cuda"
    print(f"[flickr8k_large] Using GPU: {status.name}", flush=True)

    vision_id = "facebook/dinov2-large"
    audio_id = "openai/whisper-small"
    text_id = "BAAI/bge-large-en-v1.5"

    t0 = time.time()
    n_total = args.n_train + args.n_test
    records = _load_paired_triplets(n_total=n_total, seed=args.seed)
    n_test = min(args.n_test, len(records) // 5) if len(records) < n_total else args.n_test
    n_train = min(args.n_train, len(records) - n_test)
    records = records[: n_train + n_test]

    # 1. Image embeddings (DINOv2-Large, 1024D, fp16 autocast on A6000)
    print(f"[flickr8k_large] Extracting {len(records)} images via {vision_id} ...", flush=True)
    img_proc = AutoImageProcessor.from_pretrained(vision_id)
    img_model = AutoModel.from_pretrained(vision_id).to(device).eval()
    img_embs: List[np.ndarray] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in tqdm(range(0, len(records), args.batch_size), desc="DINOv2-L"):
            batch_imgs = [_load_pil_image(r["image"]) for r in records[i : i + args.batch_size]]
            inputs = img_proc(images=batch_imgs, return_tensors="pt").to(device)
            out = img_model(**inputs)
            img_embs.append(out.last_hidden_state[:, 0, :].float().cpu().numpy().astype(np.float32))
    X_image = np.concatenate(img_embs, axis=0)
    del img_model
    torch.cuda.empty_cache()

    # 2. Spoken audio embeddings (Whisper-Small encoder, 768D, fp16 autocast on A6000)
    print(f"[flickr8k_large] Extracting {len(records)} spoken captions via {audio_id} encoder ...", flush=True)
    aud_fe = WhisperFeatureExtractor.from_pretrained(audio_id)
    aud_model = WhisperModel.from_pretrained(audio_id).encoder.to(device).eval()
    aud_embs: List[np.ndarray] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in tqdm(range(0, len(records), args.batch_size), desc="Whisper-S"):
            batch_wavs, batch_lens = [], []
            for r in records[i : i + args.batch_size]:
                wav, sr = _load_audio_16k(r["audio"])
                wav = wav[: 30 * sr]
                batch_wavs.append(wav)
                batch_lens.append(max(1, min(1500, int(np.ceil(len(wav) / 320.0)))))
            feats = aud_fe(batch_wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            hidden = aud_model(input_features=feats).last_hidden_state.float()
            pooled = [hidden[b, :nf, :].mean(dim=0).cpu().numpy() for b, nf in enumerate(batch_lens)]
            aud_embs.append(np.stack(pooled, axis=0).astype(np.float32))
    X_audio = np.concatenate(aud_embs, axis=0)
    del aud_model
    torch.cuda.empty_cache()

    # 3. Text embeddings (BGE-Large, 1024D)
    print(f"[flickr8k_large] Extracting {len(records)} texts via {text_id} ...", flush=True)
    txt_tok = AutoTokenizer.from_pretrained(text_id)
    txt_model = AutoModel.from_pretrained(text_id).to(device).eval()
    txt_embs: List[np.ndarray] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in tqdm(range(0, len(records), args.batch_size * 2), desc="BGE-L"):
            batch_txt = [r["text"] for r in records[i : i + args.batch_size * 2]]
            enc = txt_tok(batch_txt, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out = txt_model(**enc)
            txt_embs.append(out.last_hidden_state[:, 0, :].float().cpu().numpy().astype(np.float32))
    X_text = np.concatenate(txt_embs, axis=0)
    del txt_model
    torch.cuda.empty_cache()

    ids = np.array([r["id"] for r in records])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "suite": "flickr8k_audio",
        "variant": "large_gpu_full",
        "dataset_id": "deep9539/flickr-audio-image",
        "task_type": "instance_retrieval",
        "modalities": ["image", "audio", "text"],
        "encoders": {
            "image": vision_id,
            "audio": f"{audio_id} (encoder-only)",
            "text": text_id,
        },
        "dims": {
            "image": int(X_image.shape[1]),
            "audio": int(X_audio.shape[1]),
            "text": int(X_text.shape[1]),
        },
        "n_train": int(n_train),
        "n_test": int(n_test),
        "seed": int(args.seed),
        "device": device,
        "gpu_name": status.name,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    np.savez_compressed(
        out_path,
        train_image=X_image[:n_train],
        test_image=X_image[n_train : n_train + n_test],
        train_audio=X_audio[:n_train],
        test_audio=X_audio[n_train : n_train + n_test],
        train_text=X_text[:n_train],
        test_text=X_text[n_train : n_train + n_test],
        train_ids=ids[:n_train],
        test_ids=ids[n_train : n_train + n_test],
        train_labels=np.full(n_train, -1, dtype=np.int64),
        test_labels=np.full(n_test, -1, dtype=np.int64),
        metadata_json=np.array(json.dumps(metadata)),
    )
    print(f"[flickr8k_large] Saved {out_path} in {metadata['elapsed_sec']}s", flush=True)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
