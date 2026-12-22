"""Round 9 multi-family, four-view feature extraction.

The extractor is resumable.  Every family writes one compressed NPZ under
outputs/round9_hetero/cache and a status record, including unavailable gated
models and the fallback actually used.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ZIP = Path("/Users/czh/Downloads/全球特色美食图像分类.zip")
OUT = ROOT / "outputs" / "round9_hetero"
CACHE = OUT / "cache"
SEED = 42

FAMILIES = {
    "dino": {
        "primary": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "fallback": "local_dinov2_base",
        "kind": "transformers",
        "local": ROOT / ".cache/dinov2-base",
    },
    "convnext": {
        "primary": "convnext_large.dinov3_lvd1689m",
        "fallback": "convnextv2_base.fcmae_ft_in22k_in1k",
        "kind": "timm",
        "local": ROOT / ".cache/convnextv2-base/model.safetensors",
    },
    "siglip": {
        "primary": "naflexvit_so400m_patch16_siglip.v2_webli",
        "fallback": "vit_so400m_patch14_siglip_224.v2_webli",
        "kind": "timm",
        "local": ROOT / ".cache/siglip2-so400m/model.safetensors",
    },
    "eva": {
        "primary": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        "fallback": "eva02_large_patch14_448.mim_in22k_ft_in1k",
        "kind": "timm",
        "local": None,
    },
}


def read_csv(z: ZipFile, name: str, fields: list[str]) -> list[dict[str, str]]:
    import csv
    import io as _io
    with z.open(name) as raw:
        rows = list(csv.DictReader(_io.TextIOWrapper(raw, encoding="utf-8-sig")))
    if rows and list(rows[0]) != fields:
        raise ValueError(f"{name}: expected {fields}, got {list(rows[0])}")
    return rows


def image(z: ZipFile, split: str, image_id: str) -> Image.Image:
    with Image.open(io.BytesIO(z.read(f"{split}_images/{image_id}"))) as im:
        return im.convert("RGB")


def views(im: Image.Image) -> list[Image.Image]:
    short = min(im.size)
    crop = int(round(short * 0.85))
    left, top = (im.width - crop) // 2, (im.height - crop) // 2
    center = im.crop((left, top, left + crop, top + crop))
    return [im, ImageOps.mirror(im), center, ImageOps.mirror(center)]


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1)


def timm_load(name: str, local: Path | None, allow_download: bool):
    checkpoint = None
    if local and local.exists():
        checkpoint = str(local)
    try:
        model = timm.create_model(
            name, pretrained=checkpoint is None and allow_download,
            checkpoint_path=checkpoint, num_classes=0, global_pool="avg",
        )
    except Exception as exc:
        raise RuntimeError(f"timm model {name} unavailable: {exc}") from exc
    cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**cfg, is_training=False)
    return model.eval(), transform


def transformers_load(source: str | Path, allow_download: bool):
    kwargs = {} if allow_download else {"local_files_only": True}
    processor = AutoImageProcessor.from_pretrained(str(source), **kwargs)
    model = AutoModel.from_pretrained(str(source), use_safetensors=True, **kwargs)
    return model.eval(), processor


def embed_timm(model, transform, batch: list[Image.Image], device):
    x = torch.stack([transform(im) for im in batch]).to(device)
    with torch.inference_mode():
        out = model.forward_features(x)
        if isinstance(out, (tuple, list)):
            out = out[-1]
        if out.ndim == 4:
            patch = out.flatten(2).transpose(1, 2)
            pooled = out.mean(dim=(2, 3))
        else:
            patch = out[:, 1:] if out.shape[1] > 1 else out
            pooled = out[:, 0] if out.shape[1] > 1 else out.mean(1)
        return norm(torch.cat([pooled, patch.mean(1)], dim=1)).cpu().numpy()


def embed_transformers(model, processor, batch: list[Image.Image], device):
    inputs = processor(images=batch, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        out = model(**inputs)
        tokens = out.last_hidden_state
        pooled = tokens[:, 0]
        patch = tokens[:, 1:].mean(1)
        return norm(torch.cat([pooled, patch], dim=1)).cpu().numpy()


def resolve_family(key: str, allow_download: bool):
    spec = FAMILIES[key]
    errors = []
    if spec["kind"] == "transformers":
        candidates = [(spec["primary"], True), (spec["fallback"], False)]
        for name, primary in candidates:
            source = name if primary else spec["local"]
            try:
                return (*transformers_load(source, allow_download and primary), name, errors)
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
    else:
        candidates = [(spec["primary"], True), (spec["fallback"], False)]
        for name, primary in candidates:
            try:
                local = spec["local"] if not primary else None
                return (*timm_load(name, local, allow_download and primary), name, errors)
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError(" | ".join(errors))


def extract_family(key: str, split: str, ids: np.ndarray, z: ZipFile,
                   device: torch.device, allow_download: bool, batch_size: int):
    path = CACHE / f"{key}_{split}_4view.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if np.array_equal(saved["ids"], ids):
                print(f"{key}/{split}: loaded {saved['features'].shape}")
                return {"status": "cached", "path": str(path),
                        "shape": list(saved["features"].shape)}
    try:
        model, prep, used, errors = resolve_family(key, allow_download)
    except Exception as exc:
        status = {"status": "unavailable", "error": str(exc)}
        (OUT / "reports" / f"{key}_status.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2))
        print(f"{key}: unavailable: {exc}")
        return status
    model.to(device)
    rows = []
    started = time.monotonic()
    for start in range(0, len(ids), batch_size):
        current = ids[start:start + batch_size]
        expanded = []
        for item in current:
            expanded.extend(views(image(z, split, str(item))))
        chunks = []
        for j in range(0, len(expanded), batch_size):
            batch = expanded[j:j + batch_size]
            if key == "dino":
                chunks.append(embed_transformers(model, prep, batch, device))
            else:
                chunks.append(embed_timm(model, prep, batch, device))
        arr = np.concatenate(chunks).reshape(len(current), 4, -1).mean(1)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True).clip(1e-8)
        rows.append(arr.astype(np.float32))
        done = min(start + batch_size, len(ids))
        print(f"{key}/{split}: {done}/{len(ids)} ({time.monotonic()-started:.1f}s)", flush=True)
    features = np.concatenate(rows)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, ids=ids, features=features, model=used,
                            views=np.asarray(["original", "flip", "crop85", "crop85_flip"]))
    tmp.replace(path)
    status = {"status": "extracted", "model": used, "fallback_errors": errors,
              "path": str(path), "shape": list(features.shape)}
    (OUT / "reports" / f"{key}_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2))
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--families", nargs="+", default=list(FAMILIES))
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else
                          ("mps" if torch.backends.mps.is_available() else
                           "cuda" if torch.cuda.is_available() else "cpu"))
    with ZipFile(args.data_zip) as z:
        train = read_csv(z, "train.csv", ["id", "label"])
        test = read_csv(z, "test.csv", ["id"])
        for key in args.families:
            for split, rows in [("train", train), ("test", test)]:
                extract_family(key, split, np.asarray([r["id"] for r in rows]),
                               z, device, args.allow_download, args.batch_size)
    summary = {"device": str(device), "families": args.families, "seed": SEED}
    (OUT / "reports/extraction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
