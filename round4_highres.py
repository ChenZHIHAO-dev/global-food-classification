"""Evaluate a higher-resolution SigLIP 2 encoder and fusion classifiers."""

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
from optimize_food_svm import CLIP_LARGE_SHA256, calibrated_probabilities, combine, evaluate_family, get_image, save_cache, similarities, unit
from round3_food import SIGLIP_SHA256


OUT = ROOT / "outputs" / "round4"
ROUND3 = ROOT / "outputs" / "round3"
MODEL_NAME = "vit_base_patch16_siglip_384.v2_webli"
MODEL_REVISION = "748b797aa2da9351ccdf9858fdb99c754da0dad0"
MODEL_SHA = "92db1d58d0e06c2b4b788ee4ce7dc42de3264d51b08707511c2aa66737f75503"


def load_fields(path, fields):
    with np.load(path, allow_pickle=False) as saved:
        return tuple(saved[key] for key in fields)


def extract(archive, split, ids, device, model, transform, key):
    path = OUT / f"siglip384_{split}_{key}.npz"
    if path.exists():
        return load_fields(path, ["pooled", "patch"])
    pooled, patch = [], []
    start = time.monotonic()
    batch_size = 8
    for offset in range(0, len(ids), batch_size):
        batch = ids[offset:offset + batch_size]
        images = [get_image(archive, split, item) for item in batch]
        view_pooled, view_patch = [], []
        for padded in (True, False):
            if padded:
                prepared = [ImageOps.pad(im, (384, 384), method=Image.Resampling.BICUBIC, color=(128, 128, 128)) for im in images]
            else:
                prepared = [ImageOps.mirror(im.resize((384, 384), Image.Resampling.BICUBIC)) for im in images]
            pixels = torch.stack([transform(im) for im in prepared]).to(device)
            with torch.inference_mode():
                tokens = model.forward_features(pixels)
                features = model.forward_head(tokens, pre_logits=True)
                view_pooled.append(torch.nn.functional.normalize(features.float(), dim=1).cpu().numpy())
                mean_patch = tokens[:, model.num_prefix_tokens:].mean(dim=1)
                view_patch.append(torch.nn.functional.normalize(mean_patch.float(), dim=1).cpu().numpy())
        pooled.append(unit(np.mean(view_pooled, axis=0)))
        patch.append(unit(np.mean(view_patch, axis=0)))
        done = min(offset + batch_size, len(ids))
        if offset == 0 or done % 160 == 0 or done == len(ids):
            print(f"SigLIP 384 {split}: {done}/{len(ids)} ({time.monotonic() - start:.1f}s)", flush=True)
    pooled, patch = np.concatenate(pooled), np.concatenate(patch)
    if not np.isfinite(pooled).all() or not np.isfinite(patch).all():
        raise ValueError("Nonfinite high-resolution features")
    save_cache(path, ids=ids, pooled=pooled, patch=patch)
    return pooled, patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    device = choose_device(args.device)
    OUT.mkdir(exist_ok=True)
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    key = hashlib.sha256(f"{data_hash}:{MODEL_SHA}:two-view-v1".encode()).hexdigest()[:16]
    siglip_key = hashlib.sha256(f"{data_hash}:{SIGLIP_SHA256}:pool-patch-v1".encode()).hexdigest()[:16]
    large_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:prompts-v1:fp16".encode()).hexdigest()[:16]
    extra_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:stretch-flip-v1".encode()).hexdigest()[:16]
    with ZipFile(args.data_zip) as archive:
        rows = read_csv(archive, "train.csv", ["id", "label"])
        test = read_csv(archive, "test.csv", ["id"])
        ids = np.array([row["id"] for row in rows])
        test_ids = np.array([row["id"] for row in test])
        y = np.array([row["label"] for row in rows])
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
        model.load_state_dict(load_file(ROOT / ".cache" / "siglip2-384" / "model.safetensors"), strict=True)
        config = resolve_model_data_config(model)
        config["crop_pct"] = 1.0
        transform = create_transform(**config, is_training=False)
        model.requires_grad_(False).eval().to(device)
        high_train, high_patch_train = extract(archive, "train", ids, device, model, transform, key)
        high_test, high_patch_test = extract(archive, "test", test_ids, device, model, transform, key)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()

    low_train, low_patch_train = load_fields(ROUND3 / "features" / f"siglip2_train_{siglip_key}.npz", ["pooled", "patch"])
    low_test, low_patch_test = load_fields(ROUND3 / "features" / f"siglip2_test_{siglip_key}.npz", ["pooled", "patch"])
    old = ROOT / "outputs" / "optimization" / "features"
    clip_train, text_train = load_fields(old / f"clip_train_{large_key}.npz", ["image", "similarity"])
    clip_test, text_test = load_fields(old / f"clip_test_{large_key}.npz", ["image", "similarity"])
    extra_train, extra_text_train = load_fields(ROUND3 / "features" / f"clip_large_extra_train_{extra_key}.npz", ["image", "similarity"])
    extra_test, extra_text_test = load_fields(ROUND3 / "features" / f"clip_large_extra_test_{extra_key}.npz", ["image", "similarity"])
    large_train, large_test = unit(2 * clip_train + extra_train), unit(2 * clip_test + extra_test)
    high = combine([similarities(high_train, high_test), similarities(high_patch_train, high_patch_test)], [0.8, 0.2])
    low = combine([similarities(low_train, low_test), similarities(low_patch_train, low_patch_test)], [0.7, 0.3])
    large = similarities(large_train, large_test)
    families = {
        "siglip384": high,
        "siglip_dual_resolution": combine([high, low], [0.55, 0.45]),
        "siglip384_clip": combine([high, large], [0.55, 0.45]),
        "siglip_dual_clip": combine([high, low, large], [0.45, 0.25, 0.3]),
    }
    results, train_predictions, test_predictions = {}, {}, {}
    for name, sim in families.items():
        result, oof, pred = evaluate_family(name, sim, y)
        results[name], train_predictions[name], test_predictions[name] = result, oof, pred
    calibrated = [calibrated_probabilities(name, sim, y) for name, sim in families.items()]
    oof_prob, test_prob = combine(calibrated, [0.25] * 4)
    classes = np.array(sorted(set(y)))
    name = "highres_soft"
    train_predictions[name], test_predictions[name] = classes[oof_prob.argmax(axis=1)], classes[test_prob.argmax(axis=1)]
    results[name] = {"accuracy": float(np.mean(train_predictions[name] == y)), "correct": int(np.sum(train_predictions[name] == y))}
    print(f"{name}: {results[name]['accuracy']:.4%}", flush=True)
    best = max(results, key=lambda name: results[name]["accuracy"])
    with (OUT / "highres_oof.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", *results])
        writer.writerows(zip(ids, y, *(train_predictions[name] for name in results)))
    with (OUT / "highres_test.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", *results])
        writer.writerows(zip(test_ids, *(test_predictions[name] for name in results)))
    (OUT / "highres_metrics.json").write_text(json.dumps({
        "model": f"timm/{MODEL_NAME}", "revision": MODEL_REVISION, "sha256": MODEL_SHA,
        "selected_model": best, "models": results,
    }, indent=2), encoding="utf-8")
    print(f"Best high-resolution model: {best}", flush=True)


if __name__ == "__main__":
    main()
