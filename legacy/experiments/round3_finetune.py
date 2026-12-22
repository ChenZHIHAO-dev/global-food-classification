"""Fine-tune the final SigLIP 2 transformer block on the official labels."""

import argparse
import copy
import csv
import hashlib
import json
import time
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn as nn
import timm
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from timm.data import create_transform, resolve_model_data_config

from train_dinov2_svm import ROOT, SEED, choose_device, read_csv
from round3_food import OUT, SIGLIP_SHA256, get_image, prepare_siglip, write_submission


EPOCHS = 8
BATCH_SIZE = 32
MODEL_NAME = "vit_base_patch16_siglip_224.v2_webli"


def cached_tokens(archive, split, ids, model, transform, device, key):
    path = OUT / "features" / f"siglip_penultimate_{split}_{key}.npy"
    if path.exists():
        tokens = np.load(path, mmap_mode="r")
        if tokens.shape != (len(ids), 2, 196, 768):
            raise ValueError(f"Unexpected cached tensor shape {tokens.shape}")
        print(f"Loaded {split} frozen tokens: {tokens.shape}", flush=True)
        return tokens
    temp = path.with_suffix(".tmp")
    tokens = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=(len(ids), 2, 196, 768))
    model.eval().to(device)
    started = time.monotonic()
    for offset in range(0, len(ids), 16):
        batch = ids[offset : offset + 16]
        images = [get_image(archive, split, item) for item in batch]
        for view, pad in enumerate((True, False)):
            pixels = torch.stack([transform(prepare_siglip(image, pad)[0]) for image in images]).to(device)
            with torch.inference_mode():
                features = model.patch_embed(pixels)
                features = model._pos_embed(features)
                features = model.patch_drop(features)
                features = model.norm_pre(features)
                features = model.blocks[:-1](features)
            tokens[offset : offset + len(batch), view] = features.cpu().numpy().astype(np.float16)
        done = min(offset + 16, len(ids))
        if offset == 0 or done % 160 == 0 or done == len(ids):
            print(f"Frozen {split}: {done}/{len(ids)} ({time.monotonic() - started:.1f}s)", flush=True)
    tokens.flush()
    del tokens
    temp.replace(path)
    return np.load(path, mmap_mode="r")


class TunedHead(nn.Module):
    def __init__(self, pretrained, num_classes):
        super().__init__()
        self.block = copy.deepcopy(pretrained.blocks[-1])
        self.norm = copy.deepcopy(pretrained.norm)
        self.pool = copy.deepcopy(pretrained.attn_pool)
        self.fc_norm = copy.deepcopy(pretrained.fc_norm)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(pretrained.num_features, num_classes)

    def forward(self, tokens):
        tokens = self.norm(self.block(tokens))
        pooled = self.fc_norm(self.pool(tokens))
        return self.head(self.dropout(pooled))


def tensor_batch(tokens, indices, views, device):
    return torch.from_numpy(np.array(tokens[indices, views], dtype=np.float32)).to(device)


def predict(model, tokens, indices, device, batch_size=BATCH_SIZE):
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            views = [model(tensor_batch(tokens, batch, view, device)).softmax(dim=1) for view in (0, 1)]
            parts.append(torch.stack(views).mean(dim=0).cpu().numpy())
    return np.concatenate(parts)


def fit(pretrained, tokens, labels, train_indices, validation_indices, test_tokens, num_classes, device, seed,
        epochs=EPOCHS, batch_size=BATCH_SIZE, pretrained_lr=2e-5):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TunedHead(pretrained, num_classes).to(device)
    head_parameters = list(model.head.parameters())
    head_ids = {id(parameter) for parameter in head_parameters}
    base_parameters = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": base_parameters, "lr": pretrained_lr},
        {"params": head_parameters, "lr": 1e-3},
    ], weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_indices)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start+batch_size]
            views = rng.integers(0, 2, size=len(batch))
            input_tokens = tensor_batch(tokens, batch, views, device)
            target = torch.from_numpy(labels[batch]).to(device)
            loss = criterion(model(input_tokens), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(batch)
        if epoch in (1, epochs):
            print(f"Epoch {epoch}/{epochs}, loss={total_loss / len(order):.4f} ({time.monotonic() - started:.1f}s)", flush=True)
    validation = None if validation_indices is None else predict(model, tokens, validation_indices, device, batch_size)
    test_pred = predict(model, test_tokens, np.arange(len(test_tokens)), device, batch_size)
    return validation, test_pred, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    from pathlib import Path

    data_zip = Path(args.data_zip)
    device = choose_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    OUT.mkdir(exist_ok=True)
    (OUT / "features").mkdir(exist_ok=True)
    key = hashlib.sha256(f"{hashlib.sha256(data_zip.read_bytes()).hexdigest()}:{SIGLIP_SHA256}:penultimate-v1".encode()).hexdigest()[:16]
    pretrained = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
    pretrained.load_state_dict(load_file(ROOT / ".cache" / "siglip2-base" / "model.safetensors"), strict=True)
    config = resolve_model_data_config(pretrained)
    config["crop_pct"] = 1.0
    transform = create_transform(**config, is_training=False)
    with ZipFile(data_zip) as archive:
        train_rows = read_csv(archive, "train.csv", ["id", "label"])
        test_rows = read_csv(archive, "test.csv", ["id"])
        template = read_csv(archive, "submission_example.csv", ["id", "label"])
        ids = np.array([row["id"] for row in train_rows])
        test_ids = np.array([row["id"] for row in test_rows])
        y = np.array([row["label"] for row in train_rows])
        classes = np.array(sorted(set(y)))
        encoded_y = np.searchsorted(classes, y).astype(np.int64)
        train_tokens = cached_tokens(archive, "train", ids, pretrained, transform, device, key)
        test_tokens = cached_tokens(archive, "test", test_ids, pretrained, transform, device, key)
    pretrained.cpu()
    if device.type == "mps":
        torch.mps.empty_cache()

    oof = np.zeros((len(y), len(classes)), dtype=np.float32)
    fold_test = []
    accuracies = []
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train, validation) in enumerate(outer.split(ids, y), start=1):
        print(f"Fine-tuning fold {fold}", flush=True)
        val_prob, test_prob, model = fit(
            pretrained, train_tokens, encoded_y, train, validation, test_tokens, len(classes), device, SEED + fold
        )
        oof[validation] = val_prob
        fold_test.append(test_prob)
        accuracies.append(float(accuracy_score(y[validation], classes[val_prob.argmax(axis=1)])))
        print(f"Fold {fold} accuracy: {accuracies[-1]:.4%}", flush=True)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    _, full_test, full_model = fit(
        pretrained, train_tokens, encoded_y, np.arange(len(y)), None, test_tokens, len(classes), device, SEED
    )
    final_prob = 0.5 * np.mean(fold_test, axis=0) + 0.5 * full_test
    predictions = classes[final_prob.argmax(axis=1)]
    oof_labels = classes[oof.argmax(axis=1)]
    accuracy = float(accuracy_score(y, oof_labels))
    print(f"Fine-tuned SigLIP 2: {accuracy:.4%} ({np.sum(oof_labels == y)}/{len(y)})", flush=True)
    write_submission(OUT / "submission_siglip_finetuned.csv", template, test_ids, predictions)
    with (OUT / "finetune_oof.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", "siglip_finetuned"])
        writer.writerows(zip(ids, y, oof_labels))
    with (OUT / "finetune_test.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "siglip_finetuned"])
        writer.writerows(zip(test_ids, predictions))
    (OUT / "finetune_metrics.json").write_text(json.dumps({
        "accuracy": accuracy, "correct": int(np.sum(oof_labels == y)), "fold_accuracies": accuracies,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "pretrained_learning_rate": 2e-5,
        "head_learning_rate": 1e-3, "label_smoothing": 0.05,
    }, indent=2), encoding="utf-8")
    torch.save(full_model.cpu().state_dict(), OUT / "siglip_finetuned_head.pt")


if __name__ == "__main__":
    main()
