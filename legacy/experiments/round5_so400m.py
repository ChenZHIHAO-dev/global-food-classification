"""Evaluate the larger SigLIP 2 SO400M encoder with grouped multiview training."""

import argparse
import copy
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
import timm
from PIL import Image, ImageOps
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from timm.data import create_transform, resolve_model_data_config

from train_dinov2_svm import MODEL_REVISION, ROOT, SEED, choose_device, read_csv
from optimize_food_svm import (
    CLIP_LARGE_SHA256, calibrated_probabilities, combine, evaluate_family,
    get_image, save_cache, similarities, to_kernel, unit,
)
from round3_food import SIGLIP_SHA256, mlp_probabilities
from round4_highres import MODEL_SHA as SIGLIP384_SHA


OUT = ROOT / "outputs" / "round5"
R3 = ROOT / "outputs" / "round3"
R4 = ROOT / "outputs" / "round4"
MODEL_NAME = "vit_so400m_patch14_siglip_224.v2_webli"
MODEL_REVISION_SO = "897c2e2e04a678247ec4d1c12cd267c5f9073395"
WEIGHT_SHA = "1c079ddc4d7fc5875c3e0dcc8f7f33bdd00453d7e1c6362a3787e5c24121b454"
VIEWS = ("pad", "mirrored_stretch", "native_crop")


def load_fields(path, fields):
    with np.load(path, allow_pickle=False) as saved:
        return tuple(saved[key] for key in fields)


def view_input(image, view, transforms):
    if view == "pad":
        mask = ImageOps.pad(Image.new("L", image.size, 255), (224, 224), color=0)
        mask = np.asarray(mask.resize((16, 16), Image.Resampling.BOX), dtype=np.float32).reshape(-1) / 255
        image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC, color=(128, 128, 128))
    else:
        mask = np.ones(256, dtype=np.float32)
        if view == "mirrored_stretch":
            image = ImageOps.mirror(image.resize((224, 224), Image.Resampling.BICUBIC))
    transform = transforms[1] if view == "native_crop" else transforms[0]
    return transform(image), mask


def extract(archive, split, ids, device, model, transforms, key):
    feature_path = OUT / f"features_{split}_{key}.npz"
    token_path = OUT / f"penultimate_{split}_{key}.npy"
    final_path = OUT / f"final_tokens_{split}_{key}.npy"
    if feature_path.exists() and token_path.exists() and final_path.exists():
        with np.load(feature_path, allow_pickle=False) as saved:
            if not np.array_equal(ids, saved["ids"]):
                raise ValueError(f"Image identities differ in {feature_path}")
            return saved["pooled"], saved["patch"]

    token_temp = token_path.with_suffix(".tmp")
    final_temp = final_path.with_suffix(".tmp")
    token_cache = np.lib.format.open_memmap(
        token_temp, mode="w+", dtype=np.float16, shape=(len(ids), 2, 256, 1152)
    )
    final_cache = np.lib.format.open_memmap(
        final_temp, mode="w+", dtype=np.float16, shape=(len(ids), 2, 256, 1152)
    )
    pooled_batches, patch_batches = [], []
    start = time.monotonic()
    dtype = next(model.parameters()).dtype
    batch_size = 16
    for offset in range(0, len(ids), batch_size):
        batch = ids[offset:offset + batch_size]
        images = [get_image(archive, split, item) for item in batch]
        pooled_views, patch_views = [], []
        for index, view in enumerate(VIEWS):
            prepared = [view_input(image, view, transforms) for image in images]
            pixels = torch.stack([pixel for pixel, _ in prepared]).to(device, dtype=dtype)
            mask = torch.from_numpy(np.stack([mask for _, mask in prepared])).to(device)
            with torch.inference_mode():
                features = model.patch_embed(pixels)
                features = model._pos_embed(features)
                features = model.patch_drop(features)
                features = model.norm_pre(features)
                features = model.blocks[:-1](features)
                if features.shape[1:] != (256, 1152):
                    raise ValueError(f"Unexpected intermediate feature dimensions {features.shape}")
                if index < 2:
                    token_cache[offset:offset + len(batch), index] = features.cpu().numpy().astype(np.float16)
                tokens = model.norm(model.blocks[-1](features))
                if index < 2:
                    final_cache[offset:offset + len(batch), index] = tokens.cpu().numpy().astype(np.float16)
                pooled = model.forward_head(tokens, pre_logits=True).float()
                patch = tokens[:, model.num_prefix_tokens:].float()
                patch = (patch * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
                pooled_views.append(nn_normalize(pooled))
                patch_views.append(nn_normalize(patch))
        pooled_batches.append(np.stack(pooled_views, axis=1))
        patch_batches.append(np.stack(patch_views, axis=1))
        done = min(offset + batch_size, len(ids))
        if offset == 0 or done % 160 == 0 or done == len(ids):
            print(f"SO400M {split}: {done}/{len(ids)} ({time.monotonic() - start:.1f}s)", flush=True)
    pooled, patch = np.concatenate(pooled_batches), np.concatenate(patch_batches)
    if not np.isfinite(pooled).all() or not np.isfinite(patch).all():
        raise ValueError("SO400M features are not finite; rerun with --fp32")
    token_cache.flush()
    final_cache.flush()
    del token_cache
    del final_cache
    token_temp.replace(token_path)
    final_temp.replace(final_path)
    save_cache(feature_path, ids=ids, pooled=pooled, patch=patch)
    print(f"Feature shapes {pooled.shape}, {patch.shape}", flush=True)
    return pooled, patch


def nn_normalize(x):
    return torch.nn.functional.normalize(x, dim=1).cpu().numpy()


def average_views(x):
    return unit(unit(x).mean(axis=1))


class AttentionHead(nn.Module):
    def __init__(self, pool, norm, classes):
        super().__init__()
        self.pool = copy.deepcopy(pool)
        self.norm = copy.deepcopy(norm)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(1152, len(classes))

    def forward(self, tokens):
        return self.head(self.dropout(self.norm(self.pool(tokens))))


def tune_attention_pool(pool, norm, key, y, classes, device):
    """Learn region pooling from the cached frozen SO400M patch tokens."""
    train = np.load(OUT / f"final_tokens_train_{key}.npy", mmap_mode="r")
    test = np.load(OUT / f"final_tokens_test_{key}.npy", mmap_mode="r")
    targets = np.searchsorted(classes, y).astype(np.int64)
    batch_size, epochs = 64, 8

    def batch_tokens(tokens, indices, views):
        return torch.from_numpy(np.array(tokens[indices, views], dtype=np.float32)).to(device)

    def predict(model, tokens, indices):
        model.eval()
        parts = []
        with torch.inference_mode():
            for start in range(0, len(indices), batch_size):
                batch = indices[start:start + batch_size]
                views = [model(batch_tokens(tokens, batch, view)).softmax(dim=1) for view in (0, 1)]
                parts.append(torch.stack(views).mean(dim=0).cpu().numpy())
        return np.concatenate(parts)

    def fit(indices, validation, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = AttentionHead(pool, norm, classes).to(device)
        optimizer = torch.optim.AdamW([
            {"params": list(model.pool.parameters()) + list(model.norm.parameters()), "lr": 5e-5},
            {"params": model.head.parameters(), "lr": 1e-3},
        ], weight_decay=0.01)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        for _ in range(epochs):
            order = rng.permutation(indices)
            model.train()
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                views = rng.integers(0, 2, len(batch))
                loss = loss_fn(model(batch_tokens(train, batch, views)), torch.from_numpy(targets[batch]).to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        val_prob = None if validation is None else predict(model, train, validation)
        test_prob = predict(model, test, np.arange(len(test)))
        return val_prob, test_prob, model

    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros((len(y), len(classes)), dtype=np.float32)
    test_parts = []
    for fold, (indices, validation) in enumerate(outer.split(np.arange(len(y)), y), start=1):
        val_prob, test_prob, model = fit(indices, validation, SEED + fold)
        oof[validation] = val_prob
        test_parts.append(test_prob)
        print(f"Attention pooling fold {fold}: {accuracy_score(y[validation], classes[val_prob.argmax(axis=1)]):.4%}", flush=True)
        del model
    _, full_test, full_model = fit(np.arange(len(y)), None, SEED)
    torch.save(full_model.cpu().state_dict(), OUT / "attention_tuned_head.pt")
    return oof, 0.5 * np.mean(test_parts, axis=0) + 0.5 * full_test


def evaluate_augmented(train, test, y):
    """All views of an image stay together in each validation fold."""
    n_views = train.shape[1]
    classes = np.array(sorted(set(y)))
    tr = unit(train.reshape(-1, train.shape[-1]))
    te = unit(test.reshape(-1, test.shape[-1]))
    train_sim, test_sim = tr @ tr.T, te @ tr.T
    kernels = {gamma: to_kernel(train_sim, gamma) for gamma in (None, 0.1, 0.5, 2.0)}
    y_augmented = np.repeat(y, n_views)

    def expand(indices):
        return (np.asarray(indices)[:, None] * n_views + np.arange(n_views)[None, :]).reshape(-1)

    def predicted(model, kernel, val_size):
        scores = model.decision_function(kernel).reshape(val_size, n_views, len(classes)).mean(axis=1)
        return classes[scores.argmax(axis=1)]

    def select(indices, folds):
        best_score, best = -1, None
        splits = [(indices[ref], indices[val]) for ref, val in folds.split(indices, y[indices])]
        for gamma, kernel in kernels.items():
            for c in (0.1, 1.0, 10.0) if gamma is None else (1.0, 10.0):
                correct = 0
                for ref, val in splits:
                    train_idx, val_idx = expand(ref), expand(val)
                    model = SVC(C=c, kernel="precomputed", break_ties=True)
                    model.fit(kernel[np.ix_(train_idx, train_idx)], y_augmented[train_idx])
                    pred = predicted(model, kernel[np.ix_(val_idx, train_idx)], len(val))
                    correct += np.sum(pred == y[val])
                if correct > best_score:
                    best_score, best = correct, (gamma, c)
        return best

    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    oof = np.empty_like(y)
    fold_accuracies = []
    for fold, (ref, val) in enumerate(outer.split(train, y), start=1):
        gamma, c = select(ref, inner)
        train_idx, val_idx = expand(ref), expand(val)
        model = SVC(C=c, kernel="precomputed", break_ties=True)
        model.fit(kernels[gamma][np.ix_(train_idx, train_idx)], y_augmented[train_idx])
        oof[val] = predicted(model, kernels[gamma][np.ix_(val_idx, train_idx)], len(val))
        fold_accuracies.append(float(accuracy_score(y[val], oof[val])))
        print(f"Grouped multiview fold {fold}: {fold_accuracies[-1]:.4%}", flush=True)
    gamma, c = select(np.arange(len(y)), outer)
    model = SVC(C=c, kernel="precomputed", break_ties=True)
    model.fit(kernels[gamma], y_augmented)
    prediction = predicted(model, to_kernel(test_sim, gamma), len(test))
    return {
        "accuracy": float(accuracy_score(y, oof)), "correct": int(np.sum(oof == y)),
        "fold_accuracies": fold_accuracies, "params": {"gamma": gamma, "C": c},
    }, oof, prediction


def vote(members, predictions, scores):
    ordered = sorted(set(members), key=lambda name: scores[name]["accuracy"], reverse=True)
    return np.array([
        Counter(labels).most_common(1)[0][0] for labels in zip(*(predictions[name] for name in ordered))
    ])


def read_previous():
    gate = json.loads((R4 / "gate.json").read_text())["rows"]
    return {
        split: {row["id"]: row["incumbent"] for row in gate if row["split"] == split}
        for split in ("train", "test")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    device = choose_device(args.device)
    fp16 = device.type != "cpu" and not args.fp32
    precision = "fp16" if fp16 else "fp32"
    print(f"Device: {device}; encoder precision: {precision}", flush=True)
    OUT.mkdir(exist_ok=True)
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    key = hashlib.sha256(f"{data_hash}:{WEIGHT_SHA}:three-view-v1:{precision}".encode()).hexdigest()[:16]
    low_key = hashlib.sha256(f"{data_hash}:{SIGLIP_SHA256}:pool-patch-v1".encode()).hexdigest()[:16]
    high_key = hashlib.sha256(f"{data_hash}:{SIGLIP384_SHA}:two-view-v1".encode()).hexdigest()[:16]
    clip_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:prompts-v1:fp16".encode()).hexdigest()[:16]
    extra_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:stretch-flip-v1".encode()).hexdigest()[:16]
    dino_key = hashlib.sha256(f"{data_hash}:{MODEL_REVISION}:multiview-v1".encode()).hexdigest()[:16]
    with ZipFile(args.data_zip) as archive:
        train_rows = read_csv(archive, "train.csv", ["id", "label"])
        test_rows = read_csv(archive, "test.csv", ["id"])
        template = read_csv(archive, "submission_example.csv", ["id", "label"])
        ids = np.array([row["id"] for row in train_rows])
        test_ids = np.array([row["id"] for row in test_rows])
        y = np.array([row["label"] for row in train_rows])
        classes = np.array(sorted(set(y)))
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
        model.load_state_dict(load_file(ROOT / ".cache" / "siglip2-so400m" / "model.safetensors"), strict=True)
        config = resolve_model_data_config(model)
        native_transform = create_transform(**config, is_training=False)
        config["crop_pct"] = 1.0
        square_transform = create_transform(**config, is_training=False)
        model.requires_grad_(False).eval().to(device, dtype=torch.float16 if fp16 else torch.float32)
        tr_pooled_views, tr_patch_views = extract(
            archive, "train", ids, device, model, (square_transform, native_transform), key
        )
        te_pooled_views, te_patch_views = extract(
            archive, "test", test_ids, device, model, (square_transform, native_transform), key
        )
    attention_pool = copy.deepcopy(model.attn_pool).float().cpu()
    attention_norm = copy.deepcopy(model.fc_norm).float().cpu()
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    pooled_train, pooled_test = average_views(tr_pooled_views), average_views(te_pooled_views)
    patch_train, patch_test = average_views(tr_patch_views), average_views(te_patch_views)
    low_train, low_patch_train = load_fields(R3 / "features" / f"siglip2_train_{low_key}.npz", ["pooled", "patch"])
    low_test, low_patch_test = load_fields(R3 / "features" / f"siglip2_test_{low_key}.npz", ["pooled", "patch"])
    high_train, = load_fields(R4 / f"siglip384_train_{high_key}.npz", ["pooled"])
    high_test, = load_fields(R4 / f"siglip384_test_{high_key}.npz", ["pooled"])
    old = ROOT / "outputs" / "optimization" / "features"
    dino_train, = load_fields(old / f"dino_train_224_pad_flip0_{dino_key}.npz", ["cls"])
    dino_test, = load_fields(old / f"dino_test_224_pad_flip0_{dino_key}.npz", ["cls"])
    large_train, text_train = load_fields(old / f"clip_train_{clip_key}.npz", ["image", "similarity"])
    large_test, text_test = load_fields(old / f"clip_test_{clip_key}.npz", ["image", "similarity"])
    extra_train, extra_text_train = load_fields(R3 / "features" / f"clip_large_extra_train_{extra_key}.npz", ["image", "similarity"])
    extra_test, extra_text_test = load_fields(R3 / "features" / f"clip_large_extra_test_{extra_key}.npz", ["image", "similarity"])
    clip_train, clip_test = 2 * large_train + extra_train, 2 * large_test + extra_test
    texts_train = (2 * text_train + extra_text_train) / np.linalg.norm(clip_train, axis=1, keepdims=True)
    texts_test = (2 * text_test + extra_text_test) / np.linalg.norm(clip_test, axis=1, keepdims=True)
    clip_train, clip_test = unit(clip_train), unit(clip_test)
    pooled = similarities(pooled_train, pooled_test)
    patch = similarities(patch_train, patch_test)
    so = combine([pooled, patch], [0.8, 0.2])
    siglip = combine([similarities(low_train, low_test), similarities(low_patch_train, low_patch_test), similarities(high_train, high_test)], [0.4, 0.2, 0.4])
    clip = similarities(clip_train, clip_test)
    text = similarities(texts_train - texts_train.mean(axis=1, keepdims=True), texts_test - texts_test.mean(axis=1, keepdims=True))
    dino = similarities(dino_train, dino_test)
    families = {
        "so400m_pooled": pooled,
        "so400m_pooled_patch": so,
        "so400m_siglip": combine([so, siglip], [0.65, 0.35]),
        "so400m_clip": combine([so, clip, text], [0.55, 0.35, 0.1]),
        "so400m_multimodel": combine([so, siglip, clip, dino], [0.5, 0.15, 0.25, 0.1]),
    }
    results, oof, predictions = {}, {}, {}
    for name, sim in families.items():
        results[name], oof[name], predictions[name] = evaluate_family(name, sim, y)
    augmented_train = np.concatenate([unit(tr_pooled_views), 0.5 * unit(tr_patch_views)], axis=-1)
    augmented_test = np.concatenate([unit(te_pooled_views), 0.5 * unit(te_patch_views)], axis=-1)
    results["so400m_augmented"], oof["so400m_augmented"], predictions["so400m_augmented"] = evaluate_augmented(
        augmented_train, augmented_test, y
    )
    print(f"so400m_augmented: {results['so400m_augmented']['accuracy']:.4%}", flush=True)
    probability_groups = [
        calibrated_probabilities(name, families[name], y)
        for name in ("so400m_pooled_patch", "so400m_clip", "so400m_multimodel")
    ]
    soft = combine(probability_groups, [0.4, 0.3, 0.3])
    mlp = mlp_probabilities(
        np.concatenate([unit(block) for block in (pooled_train, patch_train, low_train, high_train, clip_train, dino_train)], axis=1),
        np.concatenate([unit(block) for block in (pooled_test, patch_test, low_test, high_test, clip_test, dino_test)], axis=1),
        y, classes, device,
    )
    attention = tune_attention_pool(attention_pool, attention_norm, key, y, classes, device)
    for name, (tr, te) in {
        "so400m_soft": soft, "so400m_mlp": mlp, "so400m_mlp_soft": combine([soft, mlp], [0.6, 0.4]),
        "so400m_attention_tuned": attention,
        "so400m_attention_soft": combine([soft, attention], [0.5, 0.5]),
    }.items():
        oof[name], predictions[name] = classes[tr.argmax(axis=1)], classes[te.argmax(axis=1)]
        results[name] = {"accuracy": float(accuracy_score(y, oof[name])), "correct": int(np.sum(y == oof[name]))}
        print(f"{name}: {results[name]['accuracy']:.4%}", flush=True)

    previous = read_previous()
    oof["incumbent"] = np.array([previous["train"][item] for item in ids])
    predictions["incumbent"] = np.array([previous["test"][item] for item in test_ids])
    results["incumbent"] = {"accuracy": float(accuracy_score(y, oof["incumbent"])), "correct": int(np.sum(y == oof["incumbent"]))}
    best_new = max((name for name in results if name != "incumbent"), key=lambda name: results[name]["accuracy"])
    vote_sets = {
        "so400m_independent_vote": ["incumbent", "so400m_augmented", "so400m_mlp"],
        "so400m_diverse_vote": ["incumbent", "so400m_pooled_patch", "so400m_clip", "so400m_augmented", "so400m_mlp"],
        "so400m_best_vote": ["incumbent", best_new, "so400m_mlp_soft"],
        "so400m_attention_vote": ["incumbent", "so400m_attention_tuned", "so400m_mlp", "so400m_augmented", "so400m_clip"],
    }
    for name, members in vote_sets.items():
        oof[name], predictions[name] = vote(members, oof, results), vote(members, predictions, results)
        results[name] = {"accuracy": float(accuracy_score(y, oof[name])), "correct": int(np.sum(y == oof[name]))}
    for name, result in results.items():
        result["test_changes_from_incumbent"] = int(np.sum(predictions[name] != predictions["incumbent"]))
    ordered = sorted(results, key=lambda name: results[name]["accuracy"], reverse=True)
    selected = []
    for name in ordered:
        if name == "incumbent" or not results[name]["test_changes_from_incumbent"]:
            continue
        if any(np.array_equal(predictions[name], predictions[item]) for item in selected):
            continue
        selected.append(name)
        if len(selected) == 2:
            break
    for index, name in enumerate(selected):
        filename = "submission_so400m.csv" if index == 0 else "submission_so400m_alt.csv"
        pred_by_id = dict(zip(test_ids, predictions[name]))
        with (OUT / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows({"id": row["id"], "label": pred_by_id[row["id"]]} for row in template)
    with (OUT / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", *results])
        writer.writerows(zip(ids, y, *(oof[name] for name in results)))
    with (OUT / "candidate_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", *results])
        writer.writerows(zip(test_ids, *(predictions[name] for name in results)))
    report = {
        "model": f"timm/{MODEL_NAME}", "model_revision": MODEL_REVISION_SO, "weight_sha256": WEIGHT_SHA,
        "feature_key": key, "precision": precision, "views": VIEWS, "models": results, "selected": selected,
        "attention_tuning": {"epochs": 8, "pool_lr": 5e-5, "head_lr": 1e-3, "batch_size": 64, "label_smoothing": 0.05},
        "classes": classes.tolist(), "primary_confusion_matrix": confusion_matrix(y, oof[selected[0]], labels=classes).tolist(),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ordered:
        r = results[name]
        print(f"{name}: {r['accuracy']:.4%} ({r['correct']}/{len(y)}), changes={r['test_changes_from_incumbent']}")
    print("Selected", selected, flush=True)


if __name__ == "__main__":
    main()
