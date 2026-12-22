"""Use region and texture descriptors from the cached SigLIP patch tokens."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from train_dinov2_svm import ROOT, read_csv
from optimize_food_svm import CLIP_LARGE_SHA256, combine, evaluate_family, similarities, unit
from round3_food import SIGLIP_SHA256


OUT = ROOT / "outputs" / "round4"
ROUND3 = ROOT / "outputs" / "round3"
DATA_ZIP = Path("/Users/czh/Downloads/全球特色美食图像分类.zip")


def descriptors(tokens):
    regional, texture = [], []
    for offset in range(0, len(tokens), 16):
        batch = np.asarray(tokens[offset:offset + 16], dtype=np.float32)
        batch = unit(batch).reshape(len(batch), 2, 14, 14, 768)
        batch[:, 1] = batch[:, 1, :, ::-1]
        regions = [
            batch[:, :, :7, :7], batch[:, :, :7, 7:],
            batch[:, :, 7:, :7], batch[:, :, 7:, 7:],
            batch[:, :, 3:11, 3:11],
        ]
        vectors = [unit(unit(region.mean(axis=(2, 3))).mean(axis=1)) for region in regions]
        regional.append(unit(np.concatenate(vectors, axis=1)))
        flattened = batch.reshape(len(batch), 2, 196, 768)
        deviation = unit(flattened.std(axis=2).mean(axis=1))
        local_peak = unit((flattened.max(axis=2) - flattened.mean(axis=2)).mean(axis=1))
        texture.append(unit(np.concatenate([deviation, local_peak], axis=1)))
    return np.concatenate(regional), np.concatenate(texture)


def load_npz(path, fields):
    with np.load(path, allow_pickle=False) as saved:
        return tuple(saved[key] for key in fields)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, default=DATA_ZIP)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    token_key = hashlib.sha256(f"{data_hash}:{SIGLIP_SHA256}:penultimate-v1".encode()).hexdigest()[:16]
    siglip_key = hashlib.sha256(f"{data_hash}:{SIGLIP_SHA256}:pool-patch-v1".encode()).hexdigest()[:16]
    clip_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:prompts-v1:fp16".encode()).hexdigest()[:16]
    extra_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:stretch-flip-v1".encode()).hexdigest()[:16]
    with ZipFile(args.data_zip) as archive:
        rows = read_csv(archive, "train.csv", ["id", "label"])
        test = read_csv(archive, "test.csv", ["id"])
    ids = np.array([row["id"] for row in rows])
    test_ids = np.array([row["id"] for row in test])
    y = np.array([row["label"] for row in rows])
    train_tokens = np.load(ROUND3 / "features" / f"siglip_penultimate_train_{token_key}.npy", mmap_mode="r")
    test_tokens = np.load(ROUND3 / "features" / f"siglip_penultimate_test_{token_key}.npy", mmap_mode="r")
    cache = OUT / f"spatial_{token_key}.npz"
    if cache.exists():
        tr_region, tr_texture, te_region, te_texture = load_npz(cache, ["tr_region", "tr_texture", "te_region", "te_texture"])
    else:
        tr_region, tr_texture = descriptors(train_tokens)
        te_region, te_texture = descriptors(test_tokens)
        np.savez_compressed(cache, tr_region=tr_region, tr_texture=tr_texture, te_region=te_region, te_texture=te_texture)
    print("Spatial and texture descriptors ready", flush=True)
    sig_train, sig_patch_train = load_npz(ROUND3 / "features" / f"siglip2_train_{siglip_key}.npz", ["pooled", "patch"])
    sig_test, sig_patch_test = load_npz(ROUND3 / "features" / f"siglip2_test_{siglip_key}.npz", ["pooled", "patch"])
    prior = ROOT / "outputs" / "optimization" / "features"
    clip_train, text_train = load_npz(prior / f"clip_train_{clip_key}.npz", ["image", "similarity"])
    clip_test, text_test = load_npz(prior / f"clip_test_{clip_key}.npz", ["image", "similarity"])
    ext_train, ext_text_train = load_npz(ROUND3 / "features" / f"clip_large_extra_train_{extra_key}.npz", ["image", "similarity"])
    ext_test, ext_text_test = load_npz(ROUND3 / "features" / f"clip_large_extra_test_{extra_key}.npz", ["image", "similarity"])
    large_train, large_test = unit(2 * clip_train + ext_train), unit(2 * clip_test + ext_test)
    regional = similarities(tr_region, te_region)
    texture = similarities(tr_texture, te_texture)
    siglip = combine([similarities(sig_train, sig_test), similarities(sig_patch_train, sig_patch_test)], [0.7, 0.3])
    large = similarities(large_train, large_test)
    spatial = combine([regional, texture], [0.7, 0.3])
    families = {
        "local_spatial": spatial,
        "spatial_siglip": combine([spatial, siglip], [0.35, 0.65]),
        "spatial_siglip_clip": combine([spatial, siglip, large], [0.25, 0.4, 0.35]),
    }
    results, oof, preds = {}, {}, {}
    for name, sim in families.items():
        result, validation, prediction = evaluate_family(name, sim, y)
        results[name], oof[name], preds[name] = result, validation, prediction
    selected = max(results, key=lambda name: results[name]["accuracy"])
    (OUT / "spatial_metrics.json").write_text(json.dumps({"selected_model": selected, "models": results}, indent=2))
    with (OUT / "spatial_oof.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", *results])
        writer.writerows(zip(ids, y, *(oof[name] for name in results)))
    with (OUT / "spatial_test.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", *results])
        writer.writerows(zip(test_ids, *(preds[name] for name in results)))
    print(f"Selected spatial model: {selected}", flush=True)


if __name__ == "__main__":
    main()
