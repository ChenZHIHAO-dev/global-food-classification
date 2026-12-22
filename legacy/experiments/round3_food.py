"""Round three: complementary vision features, augmentation, and supervised fusion."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from train_dinov2_svm import MODEL_REVISION, PADDING_COLOR, ROOT, SEED, choose_device, read_csv
from optimize_food_svm import (
    CLIP_DESCRIPTIONS, CLIP_LARGE_SHA256, CLIP_SHA256, CLIP_TEMPLATES,
    calibrated_probabilities, clip_features, combine, dino_features, evaluate_family,
    evaluate_specialist, get_image, save_cache, similarities, unit,
)


SIGLIP_ID = "timm/vit_base_patch16_siglip_224.v2_webli"
SIGLIP_REVISION = "4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82"
SIGLIP_SHA256 = "9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494"
OUT = ROOT / "outputs" / "round3"
PREVIOUS = ROOT / "outputs" / "optimization"


def load_cache(path, ids, fields):
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as saved:
        if not np.array_equal(saved["ids"], ids):
            raise ValueError(f"Image IDs do not match feature cache {path}")
        return tuple(saved[field] for field in fields)


def model_missing():
    raise FileNotFoundError("Prior experiment feature cache is missing. Run the earlier experiment first.")


def clip_extra(archive, split, ids, classes, device, cache_dir, key, get_model):
    path = cache_dir / f"clip_large_extra_{split}_{key}.npz"
    cached = load_cache(path, ids, ("image", "similarity"))
    if cached is not None:
        print(f"Loaded additional CLIP {split} features", flush=True)
        return cached
    import clip

    model, preprocess = get_model()
    with torch.inference_mode():
        text_vectors = []
        for label in classes:
            prompts = [template.format(description) for description in CLIP_DESCRIPTIONS[label] for template in CLIP_TEMPLATES]
            encoded = model.encode_text(clip.tokenize(prompts).to(device)).float()
            text_vectors.append(nn.functional.normalize(nn.functional.normalize(encoded, dim=-1).mean(dim=0), dim=0))
        text_features = torch.stack(text_vectors)
    all_images, all_text = [], []
    start = time.monotonic()
    for offset in range(0, len(ids), 8):
        batch = ids[offset : offset + 8]
        images = [
            ImageOps.mirror(get_image(archive, split, item).resize((336, 336), Image.Resampling.BICUBIC))
            for item in batch
        ]
        pixel_values = torch.stack([preprocess(image) for image in images]).to(device)
        with torch.inference_mode():
            encoded = nn.functional.normalize(model.encode_image(pixel_values).float(), dim=-1)
            all_images.append(encoded.cpu().numpy())
            all_text.append((encoded @ text_features.T).cpu().numpy())
        done = min(offset + 8, len(ids))
        if offset == 0 or done % 160 == 0 or done == len(ids):
            print(f"CLIP extra {split}: {done}/{len(ids)} ({time.monotonic() - start:.1f}s)", flush=True)
    image, text = np.concatenate(all_images), np.concatenate(all_text)
    if not np.isfinite(image).all():
        raise ValueError("Nonfinite CLIP feature")
    save_cache(path, ids=ids, image=image, similarity=text)
    return image, text


def prepare_siglip(image, pad):
    if pad:
        mask = ImageOps.pad(Image.new("L", image.size, 255), (224, 224), color=0)
        image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC, color=(128, 128, 128))
        mask = np.asarray(mask.resize((14, 14), Image.Resampling.BOX), dtype=np.float32).reshape(-1) / 255
    else:
        image = ImageOps.mirror(image.resize((224, 224), Image.Resampling.BICUBIC))
        mask = np.ones(14 * 14, dtype=np.float32)
    return image, mask


def siglip_features(archive, split, ids, device, cache_dir, key, get_model):
    path = cache_dir / f"siglip2_{split}_{key}.npz"
    cached = load_cache(path, ids, ("pooled", "patch"))
    if cached is not None:
        print(f"Loaded SigLIP 2 {split} features", flush=True)
        return cached
    model, transform = get_model()
    pooled_parts, patch_parts = [], []
    start = time.monotonic()
    batch_size = 16
    for offset in range(0, len(ids), batch_size):
        batch = ids[offset : offset + batch_size]
        images = [get_image(archive, split, item) for item in batch]
        pooled_views, patch_views = [], []
        for pad in (True, False):
            prepared = [prepare_siglip(image, pad) for image in images]
            pixels = torch.stack([transform(image) for image, _ in prepared]).to(device)
            mask = torch.from_numpy(np.stack([mask for _, mask in prepared])).to(device)
            with torch.inference_mode():
                tokens = model.forward_features(pixels)
                pooled = model.forward_head(tokens, pre_logits=True)
                patches = tokens[:, model.num_prefix_tokens:, :]
                if patches.shape[1] != mask.shape[1]:
                    raise ValueError(f"Unexpected SigLIP token shape {patches.shape}")
                patch_mean = (patches * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
                pooled_views.append(nn.functional.normalize(pooled.float(), dim=-1))
                patch_views.append(nn.functional.normalize(patch_mean.float(), dim=-1))
        pooled_parts.append(nn.functional.normalize(torch.stack(pooled_views).mean(dim=0), dim=-1).cpu().numpy())
        patch_parts.append(nn.functional.normalize(torch.stack(patch_views).mean(dim=0), dim=-1).cpu().numpy())
        done = min(offset + batch_size, len(ids))
        if offset == 0 or done % 160 == 0 or done == len(ids):
            print(f"SigLIP 2 {split}: {done}/{len(ids)} ({time.monotonic() - start:.1f}s)", flush=True)
    pooled, patch = np.concatenate(pooled_parts), np.concatenate(patch_parts)
    if not np.isfinite(pooled).all() or not np.isfinite(patch).all():
        raise ValueError("Nonfinite SigLIP 2 feature")
    save_cache(path, ids=ids, pooled=pooled, patch=patch)
    return pooled, patch


def mlp_probabilities(train, test, y, classes, device):
    """Train a regularized dense classifier using fixed hyperparameters and split by image."""
    scale = np.sqrt(train.shape[1])
    x = torch.from_numpy((unit(train) * scale).astype(np.float32)).to(device)
    xt = torch.from_numpy((unit(test) * scale).astype(np.float32)).to(device)
    target = torch.tensor(np.searchsorted(classes, y), device=device)
    oof = np.zeros((len(y), len(classes)), dtype=np.float32)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def fit(indices, inputs):
        result = []
        indices = torch.as_tensor(indices, device=device)
        for seed in (42, 43):
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(x.shape[1], 256), nn.LayerNorm(256), nn.GELU(),
                nn.Dropout(0.3), nn.Linear(256, len(classes)),
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
            loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
            model.train()
            for _ in range(50):
                order = indices[torch.randperm(len(indices), device=device)]
                for batch in order.split(256):
                    loss = loss_fn(model(x[batch]), target[batch])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            with torch.inference_mode():
                model.eval()
                result.append(model(inputs).softmax(dim=1).cpu().numpy())
        return np.mean(result, axis=0)

    for fold, (train_indices, val_indices) in enumerate(outer.split(train, y), start=1):
        oof[val_indices] = fit(train_indices, x[torch.as_tensor(val_indices, device=device)])
        print(f"MLP fold {fold}: {accuracy_score(y[val_indices], classes[oof[val_indices].argmax(axis=1)]):.4%}", flush=True)
    return oof, fit(np.arange(len(y)), xt)


def prior_predictions(train_ids, test_ids, y):
    """Reconstruct the submitted round-two model from its saved fold predictions."""
    train_votes, test_votes, scores = {}, {}, {}
    for family in ("dino", "ensemble", "large_ensemble", "soft_ensemble"):
        directory = PREVIOUS / family
        metrics = json.loads((directory / "metrics.json").read_text())
        best = metrics["selected_model"]
        with (directory / "oof_predictions.csv").open() as file:
            training = {row["id"]: row for row in csv.DictReader(file)}
        with (directory / "candidate_predictions.csv").open() as file:
            testing = {row["id"]: row for row in csv.DictReader(file)}
        train_votes[family] = np.array([training[item][best] for item in train_ids])
        test_votes[family] = np.array([testing[item][best] for item in test_ids])
        scores[family] = float(np.mean(train_votes[family] == y))
    ordered = sorted(scores, key=scores.get, reverse=True)
    return choose_vote([train_votes[name] for name in ordered]), choose_vote([test_votes[name] for name in ordered])


def choose_vote(predictions):
    return np.array([Counter(labels).most_common(1)[0][0] for labels in zip(*predictions)])


def write_submission(path, template, ids, predictions):
    by_id = dict(zip(ids, predictions))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "label"])
        writer.writeheader()
        writer.writerows({"id": row["id"], "label": by_id[row["id"]]} for row in template)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--clip-only", action="store_true")
    args = parser.parse_args()
    device = choose_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(exist_ok=True)
    cache_dir = OUT / "features"
    cache_dir.mkdir(exist_ok=True)
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    previous_cache = PREVIOUS / "features"
    dino_key = hashlib.sha256(f"{data_hash}:{MODEL_REVISION}:multiview-v1".encode()).hexdigest()[:16]
    base_key = hashlib.sha256(f"{data_hash}:{CLIP_SHA256}:prompts-v1".encode()).hexdigest()[:16]
    large_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:prompts-v1:fp16".encode()).hexdigest()[:16]
    extra_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:stretch-flip-v1".encode()).hexdigest()[:16]
    siglip_key = hashlib.sha256(f"{data_hash}:{SIGLIP_SHA256}:pool-patch-v1".encode()).hexdigest()[:16]
    clip_loaded = None
    siglip_loaded = None

    def get_clip():
        nonlocal clip_loaded
        if clip_loaded is None:
            import clip
            model, preprocess = clip.load(
                "ViT-L/14@336px", device="cpu", jit=False, download_root=str(ROOT / ".cache" / "clip")
            )
            model.float().requires_grad_(False).eval().to(device)
            if device.type != "cpu":
                clip.model.convert_weights(model)
            clip_loaded = model, preprocess
        return clip_loaded

    def get_siglip():
        nonlocal siglip_loaded
        if siglip_loaded is None:
            import timm
            from safetensors.torch import load_file
            from timm.data import create_transform, resolve_model_data_config

            model = timm.create_model("vit_base_patch16_siglip_224.v2_webli", pretrained=False, num_classes=0)
            checkpoint = ROOT / ".cache" / "siglip2-base" / "model.safetensors"
            model.load_state_dict(load_file(checkpoint), strict=True)
            model.requires_grad_(False).eval().to(device)
            data_config = resolve_model_data_config(model)
            data_config["crop_pct"] = 1.0
            transform = create_transform(**data_config, is_training=False)
            siglip_loaded = model, transform
        return siglip_loaded

    with ZipFile(args.data_zip) as archive:
        train_rows = read_csv(archive, "train.csv", ["id", "label"])
        test_rows = read_csv(archive, "test.csv", ["id"])
        template = read_csv(archive, "submission_example.csv", ["id", "label"])
        ids = np.array([row["id"] for row in train_rows])
        test_ids = np.array([row["id"] for row in test_rows])
        y = np.array([row["label"] for row in train_rows])
        classes = np.array(sorted(set(y)))
        if set(ids) & set(test_ids) or set(test_ids) != {row["id"] for row in template}:
            raise ValueError("Invalid train/test identities")
        extra_train, extra_text_train = clip_extra(archive, "train", ids, classes, device, cache_dir, extra_key, get_clip)
        extra_test, extra_text_test = clip_extra(archive, "test", test_ids, classes, device, cache_dir, extra_key, get_clip)
        if args.clip_only:
            return
        clip_loaded = None
        if device.type == "mps":
            torch.mps.empty_cache()
        sig_train, sig_patch_train = siglip_features(archive, "train", ids, device, cache_dir, siglip_key, get_siglip)
        sig_test, sig_patch_test = siglip_features(archive, "test", test_ids, device, cache_dir, siglip_key, get_siglip)
        siglip_loaded = None
        if device.type == "mps":
            torch.mps.empty_cache()
        dino_train = dino_features(archive, "train", ids, previous_cache, dino_key, model_missing)
        dino_test = dino_features(archive, "test", test_ids, previous_cache, dino_key, model_missing)
        clip_base_train, _ = clip_features(archive, "train", ids, classes, previous_cache, base_key, model_missing)
        clip_base_test, _ = clip_features(archive, "test", test_ids, classes, previous_cache, base_key, model_missing)
        clip_large_train, text_train = clip_features(archive, "train", ids, classes, previous_cache, large_key, model_missing, size=336)
        clip_large_test, text_test = clip_features(archive, "test", test_ids, classes, previous_cache, large_key, model_missing, size=336)

    # Average the existing two-view representation and the new full-frame mirrored view.
    tta_train = 2 * clip_large_train + extra_train
    tta_test = 2 * clip_large_test + extra_test
    semantic_train = (2 * text_train + extra_text_train) / np.linalg.norm(tta_train, axis=1, keepdims=True)
    semantic_test = (2 * text_test + extra_text_test) / np.linalg.norm(tta_test, axis=1, keepdims=True)
    tta_train, tta_test = unit(tta_train), unit(tta_test)
    dino = combine([similarities(dino_train[k], dino_test[k]) for k in ("cls", "patch")], [0.5, 0.5])
    base = similarities(clip_base_train, clip_base_test)
    large = similarities(tta_train, tta_test)
    siglip = combine([similarities(sig_train, sig_test), similarities(sig_patch_train, sig_patch_test)], [0.7, 0.3])
    semantics = similarities(
        semantic_train - semantic_train.mean(axis=1, keepdims=True),
        semantic_test - semantic_test.mean(axis=1, keepdims=True),
    )
    families = {
        "siglip2": siglip,
        "clip_large_tta": combine([large, semantics], [0.7, 0.3]),
        "siglip_clip_large": combine([siglip, large, semantics], [0.45, 0.45, 0.1]),
        "four_model_fusion": combine([dino, base, large, siglip, semantics], [0.2, 0.1, 0.3, 0.3, 0.1]),
    }
    results, train_predictions, test_predictions = {}, {}, {}
    for name, similarity in families.items():
        result, oof, pred = evaluate_family(name, similarity, y)
        results[name], train_predictions[name], test_predictions[name] = result, oof, pred
    group = ["crepes", "falafel", "shawarma", "tacos"]
    result, oof, pred = evaluate_specialist("four_model_specialist", families["four_model_fusion"], families["siglip_clip_large"], y, group)
    results["four_model_specialist"], train_predictions["four_model_specialist"], test_predictions["four_model_specialist"] = result, oof, pred

    calibrated = {name: calibrated_probabilities(name, similarity, y) for name, similarity in families.items()}
    blocks_train = [dino_train["cls"], dino_train["patch"], clip_base_train, tta_train, sig_train, sig_patch_train]
    blocks_test = [dino_test["cls"], dino_test["patch"], clip_base_test, tta_test, sig_test, sig_patch_test]
    mlp = mlp_probabilities(
        np.concatenate([unit(block) for block in blocks_train], axis=1),
        np.concatenate([unit(block) for block in blocks_test], axis=1), y, classes, device,
    )
    probabilities = {
        "regularized_mlp": mlp,
        "round3_soft_vote": combine(list(calibrated.values()), [0.25] * 4),
        "round3_mlp_soft_vote": combine([calibrated["four_model_fusion"], calibrated["siglip_clip_large"], mlp], [0.4, 0.3, 0.3]),
    }
    for name, (train_prob, test_prob) in probabilities.items():
        oof, pred = classes[train_prob.argmax(axis=1)], classes[test_prob.argmax(axis=1)]
        results[name] = {"accuracy": float(accuracy_score(y, oof)), "correct": int(np.sum(y == oof))}
        train_predictions[name], test_predictions[name] = oof, pred
        print(f"{name}: {results[name]['accuracy']:.4%}", flush=True)

    prior_oof, prior_test = prior_predictions(ids, test_ids, y)
    with (PREVIOUS / "submission_optimized.csv").open() as file:
        submitted = {row["id"]: row["label"] for row in csv.DictReader(file)}
    if not np.array_equal(prior_test, np.array([submitted[item] for item in test_ids])):
        raise ValueError("Reconstructed incumbent does not match the submitted round-two file")
    results["round2_incumbent"] = {"accuracy": float(accuracy_score(y, prior_oof)), "correct": int(np.sum(y == prior_oof))}
    train_predictions["round2_incumbent"], test_predictions["round2_incumbent"] = prior_oof, prior_test
    best_new = max((name for name in results if name != "round2_incumbent"), key=lambda name: results[name]["accuracy"])
    vote_members = [
        "round2_incumbent", best_new, "siglip_clip_large", "four_model_fusion", "round3_mlp_soft_vote",
    ]
    vote_members = sorted(set(vote_members), key=lambda name: results[name]["accuracy"], reverse=True)
    if len(vote_members) >= 3:
        name = "diverse_round3_vote"
        oof = choose_vote([train_predictions[member] for member in vote_members])
        pred = choose_vote([test_predictions[member] for member in vote_members])
        results[name] = {"accuracy": float(accuracy_score(y, oof)), "correct": int(np.sum(y == oof)), "members": vote_members}
        train_predictions[name], test_predictions[name] = oof, pred
        print(f"{name}: {results[name]['accuracy']:.4%}", flush=True)

    for name, result in results.items():
        result["test_changes_from_round2"] = int(np.sum(test_predictions[name] != prior_test))
    new_models = [name for name in results if name != "round2_incumbent" and results[name]["test_changes_from_round2"] > 0]
    selected = max(new_models, key=lambda name: results[name]["accuracy"])
    write_submission(OUT / "submission_round3.csv", template, test_ids, test_predictions[selected])
    with (OUT / "oof_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", *results])
        writer.writerows(zip(ids, y, *(train_predictions[name] for name in results)))
    with (OUT / "candidate_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", *results])
        writer.writerows(zip(test_ids, *(test_predictions[name] for name in results)))
    report = {
        "data_sha256": data_hash, "siglip_model": SIGLIP_ID, "siglip_revision": SIGLIP_REVISION,
        "siglip_weight_sha256": SIGLIP_SHA256, "models": results, "selected_model": selected,
        "classes": classes.tolist(), "validation": "stratified outer five-fold CV, SVM inner three-fold CV",
        "selected_confusion_matrix": confusion_matrix(y, train_predictions[selected], labels=classes).tolist(),
        "mlp": {"hidden": 256, "dropout": 0.3, "epochs": 50, "seeds": [42, 43], "label_smoothing": 0.05},
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, result in sorted(results.items(), key=lambda item: item[1]["accuracy"], reverse=True):
        print(f"{name}: {result['accuracy']:.4%} ({result['correct']}/{len(y)}), changes from 99.013% version={result['test_changes_from_round2']}")
    print(f"Selected new candidate: {selected}", flush=True)


if __name__ == "__main__":
    main()
