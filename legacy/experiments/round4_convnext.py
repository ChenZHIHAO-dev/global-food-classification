"""Complement transformer features with a pretrained convolutional encoder."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import timm
from PIL import Image, ImageOps
from safetensors.torch import load_file
from timm.data import create_transform, resolve_model_data_config

from train_dinov2_svm import ROOT, choose_device, read_csv
from optimize_food_svm import CLIP_LARGE_SHA256, combine, evaluate_family, get_image, save_cache, similarities, unit
from round3_food import SIGLIP_SHA256
from round4_highres import MODEL_SHA as HIGHRES_SHA


OUT = ROOT / "outputs" / "round4"
ROUND3 = ROOT / "outputs" / "round3"
MODEL_NAME = "convnextv2_base.fcmae_ft_in22k_in1k"
MODEL_REVISION = "9e250ed8f88b436472d2b24af26f82a8aa8c719d"
MODEL_SHA = "3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81"


def get_fields(path, fields):
    with np.load(path, allow_pickle=False) as saved:
        return tuple(saved[field] for field in fields)


def extract(archive, split, ids, device, model, transform, key):
    path = OUT / f"convnext_{split}_{key}.npz"
    if path.exists():
        return get_fields(path, ("pooled", "local"))
    pooled, local = [], []
    started = time.monotonic()
    for offset in range(0, len(ids), 16):
        part = ids[offset:offset + 16]
        images = [get_image(archive, split, item) for item in part]
        pooled_views, local_views = [], []
        for pad in (True, False):
            prepared = [
                ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC, color=(124, 116, 104))
                if pad else ImageOps.mirror(image.resize((224, 224), Image.Resampling.BICUBIC))
                for image in images
            ]
            pixels = torch.stack([transform(im) for im in prepared]).to(device)
            with torch.inference_mode():
                feature_map = model.forward_features(pixels)
                vector = model.forward_head(feature_map, pre_logits=True)
                # Mean and maximum local responses capture texture and ingredient evidence.
                spatial_mean = feature_map.mean(dim=(2, 3))
                spatial_max = feature_map.amax(dim=(2, 3))
                local_vec = torch.cat([
                    torch.nn.functional.normalize(spatial_mean, dim=1),
                    torch.nn.functional.normalize(spatial_max, dim=1),
                ], dim=1)
                pooled_views.append(unit(vector.cpu().numpy()))
                local_views.append(unit(local_vec.cpu().numpy()))
        pooled.append(unit(np.mean(pooled_views, axis=0)))
        local.append(unit(np.mean(local_views, axis=0)))
        done = min(offset + 16, len(ids))
        if offset == 0 or done % 160 == 0 or done == len(ids):
            print(f"ConvNeXt {split}: {done}/{len(ids)} ({time.monotonic() - started:.1f}s)", flush=True)
    pooled, local = np.concatenate(pooled), np.concatenate(local)
    save_cache(path, ids=ids, pooled=pooled, local=local)
    return pooled, local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    device = choose_device(args.device)
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    key = hashlib.sha256(f"{data_hash}:{MODEL_SHA}:two-view-v1".encode()).hexdigest()[:16]
    siglip_key = hashlib.sha256(f"{data_hash}:{SIGLIP_SHA256}:pool-patch-v1".encode()).hexdigest()[:16]
    high_key = hashlib.sha256(f"{data_hash}:{HIGHRES_SHA}:two-view-v1".encode()).hexdigest()[:16]
    clip_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:prompts-v1:fp16".encode()).hexdigest()[:16]
    extra_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:stretch-flip-v1".encode()).hexdigest()[:16]
    with ZipFile(args.data_zip) as archive:
        tr = read_csv(archive, "train.csv", ["id", "label"])
        te = read_csv(archive, "test.csv", ["id"])
        ids = np.array([row["id"] for row in tr])
        test_ids = np.array([row["id"] for row in te])
        y = np.array([row["label"] for row in tr])
        model = timm.create_model(MODEL_NAME, pretrained=False)
        model.load_state_dict(load_file(ROOT / ".cache" / "convnextv2-base" / "model.safetensors"), strict=True)
        config = resolve_model_data_config(model)
        config["crop_pct"] = 1.0
        transform = create_transform(**config, is_training=False)
        model.requires_grad_(False).eval().to(device)
        tr_pool, tr_local = extract(archive, "train", ids, device, model, transform, key)
        te_pool, te_local = extract(archive, "test", test_ids, device, model, transform, key)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    low_tr, = get_fields(ROUND3 / "features" / f"siglip2_train_{siglip_key}.npz", ["pooled"])
    low_te, = get_fields(ROUND3 / "features" / f"siglip2_test_{siglip_key}.npz", ["pooled"])
    high_tr, = get_fields(OUT / f"siglip384_train_{high_key}.npz", ["pooled"])
    high_te, = get_fields(OUT / f"siglip384_test_{high_key}.npz", ["pooled"])
    old = ROOT / "outputs" / "optimization" / "features"
    clip_tr, = get_fields(old / f"clip_train_{clip_key}.npz", ["image"])
    clip_te, = get_fields(old / f"clip_test_{clip_key}.npz", ["image"])
    ext_tr, = get_fields(ROUND3 / "features" / f"clip_large_extra_train_{extra_key}.npz", ["image"])
    ext_te, = get_fields(ROUND3 / "features" / f"clip_large_extra_test_{extra_key}.npz", ["image"])
    conv = combine([similarities(tr_pool, te_pool), similarities(tr_local, te_local)], [0.7, 0.3])
    sig = combine([similarities(low_tr, low_te), similarities(high_tr, high_te)], [0.5, 0.5])
    clip = similarities(unit(2 * clip_tr + ext_tr), unit(2 * clip_te + ext_te))
    families = {
        "convnext": conv,
        "convnext_siglip": combine([conv, sig], [0.4, 0.6]),
        "convnext_clip_siglip": combine([conv, sig, clip], [0.25, 0.4, 0.35]),
    }
    results, oof, preds = {}, {}, {}
    for name, similarity in families.items():
        result, validation, prediction = evaluate_family(name, similarity, y)
        results[name], oof[name], preds[name] = result, validation, prediction
    with (OUT / "convnext_oof.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", *results])
        writer.writerows(zip(ids, y, *(oof[name] for name in results)))
    with (OUT / "convnext_test.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", *results])
        writer.writerows(zip(test_ids, *(preds[name] for name in results)))
    (OUT / "convnext_metrics.json").write_text(json.dumps({
        "model": f"timm/{MODEL_NAME}", "revision": MODEL_REVISION, "sha256": MODEL_SHA, "models": results,
    }, indent=2))


if __name__ == "__main__":
    main()
