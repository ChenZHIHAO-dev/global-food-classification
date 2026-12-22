"""Identify ambiguous predictions using model agreement and labeled-neighbor margins."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedKFold

from train_dinov2_svm import ROOT, SEED, read_csv
from optimize_food_svm import CLIP_LARGE_SHA256, combine, similarities, unit
from round3_food import SIGLIP_SHA256

OUT = ROOT / "outputs" / "round4"


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def predictions():
    base = ROOT / "outputs"
    train = {r["id"]: dict(r) for r in read(base / "round3" / "oof_predictions.csv")}
    test = {r["id"]: dict(r) for r in read(base / "round3" / "candidate_predictions.csv")}
    for family in ("dino", "ensemble", "large_ensemble", "soft_ensemble"):
        for records, filename in ((train, "oof_predictions.csv"), (test, "candidate_predictions.csv")):
            for row in read(base / "optimization" / family / filename):
                records[row["id"]].update({f"{family}/{k}": v for k, v in row.items() if k not in ("id", "true_label")})
    for records, filename in ((train, "finetune_oof.csv"), (test, "finetune_test.csv")):
        for row in read(base / "round3" / filename):
            records[row["id"]]["siglip_finetuned"] = row["siglip_finetuned"]
    for records, filename in ((train, "spatial_oof.csv"), (test, "spatial_test.csv")):
        for row in read(OUT / filename):
            records[row["id"]].update({k: v for k, v in row.items() if k not in ("id", "true_label")})
    submitted = {row["id"]: row["label"] for row in read(base / "round3" / "submission_round3.csv")}
    for row in train.values():
        # Ties are resolved by the previously validated MLP model.
        row["incumbent"] = Counter([row["regularized_mlp"], row["round2_incumbent"], row["siglip_finetuned"]]).most_common(1)[0][0]
    for row in test.values():
        row["incumbent"] = submitted[row["id"]]
    return train, test


def load_fields(path, fields):
    with np.load(path, allow_pickle=False) as saved:
        return tuple(saved[key] for key in fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    siglip_key = hashlib.sha256(f"{data_hash}:{SIGLIP_SHA256}:pool-patch-v1".encode()).hexdigest()[:16]
    clip_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:prompts-v1:fp16".encode()).hexdigest()[:16]
    extra_key = hashlib.sha256(f"{data_hash}:{CLIP_LARGE_SHA256}:stretch-flip-v1".encode()).hexdigest()[:16]
    with ZipFile(args.data_zip) as archive:
        train_rows = read_csv(archive, "train.csv", ["id", "label"])
        test_rows = read_csv(archive, "test.csv", ["id"])
    ids = np.array([row["id"] for row in train_rows])
    test_ids = np.array([row["id"] for row in test_rows])
    y = np.array([row["label"] for row in train_rows])
    classes = np.array(sorted(set(y)))
    train, test = predictions()
    if sum(train[item]["incumbent"] == label for item, label in zip(ids, y)) != 893:
        raise ValueError("Current validation predictions do not reproduce the submitted model's recorded result")
    r3 = ROOT / "outputs" / "round3" / "features"
    old = ROOT / "outputs" / "optimization" / "features"
    sigtr, = load_fields(r3 / f"siglip2_train_{siglip_key}.npz", ["pooled"])
    sigte, = load_fields(r3 / f"siglip2_test_{siglip_key}.npz", ["pooled"])
    cltr, = load_fields(old / f"clip_train_{clip_key}.npz", ["image"])
    clte, = load_fields(old / f"clip_test_{clip_key}.npz", ["image"])
    extr, = load_fields(r3 / f"clip_large_extra_train_{extra_key}.npz", ["image"])
    exte, = load_fields(r3 / f"clip_large_extra_test_{extra_key}.npz", ["image"])
    similarity_tr, similarity_te = combine(
        [similarities(sigtr, sigte), similarities(unit(2 * cltr + extr), unit(2 * clte + exte))],
        [0.5, 0.5],
    )

    def neighbor_scores(sim, ref_labels):
        result = []
        for label in classes:
            subset = sim[:, ref_labels == label]
            top = np.partition(subset, -3, axis=1)[:, -3:]
            result.append(top.mean(axis=1))
        return np.stack(result, axis=1)

    oof_scores = np.zeros((len(y), len(classes)), dtype=np.float32)
    reference_sets = [None] * len(y)
    for ref, val in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(ids, y):
        oof_scores[val] = neighbor_scores(similarity_tr[np.ix_(val, ref)], y[ref])
        for index in val:
            reference_sets[index] = ref
    test_scores = neighbor_scores(similarity_te, y)
    oof_gap = np.sort(oof_scores, axis=1)[:, -1] - np.sort(oof_scores, axis=1)[:, -2]
    threshold = float(np.quantile(oof_gap, 0.15))
    independent = [
        "dino/dino_cls_patch", "ensemble/clip_visual", "large_ensemble/clip_large_visual",
        "large_ensemble/clip_large_zero_shot", "siglip2", "siglip_clip_large",
        "regularized_mlp", "siglip_finetuned", "spatial_siglip_clip", "clip_large_tta",
        "round2_incumbent", "round3_mlp_soft_vote",
    ]
    gate = []
    for split, items, scores, records, sim in (
        ("train", ids, oof_scores, train, similarity_tr),
        ("test", test_ids, test_scores, test, similarity_te),
    ):
        for index, (item, class_scores) in enumerate(zip(items, scores)):
            row = records[item]
            ranked = np.argsort(class_scores)[::-1]
            nearest = str(classes[ranked[0]])
            margin = float(class_scores[ranked[0]] - class_scores[ranked[1]])
            varied = len(set(v for k, v in row.items() if k not in ("id", "true_label", "incumbent"))) > 1
            votes = Counter(row[name] for name in independent)
            selected = bool(varied or margin <= threshold or nearest != row["incumbent"])
            options = [row["incumbent"]]
            alternatives = sorted(
                (str(label) for label in classes if label != row["incumbent"]),
                key=lambda label: (votes[label], class_scores[np.where(classes == label)[0][0]]),
                reverse=True,
            )
            options.extend(alternatives[:2])
            references = {}
            if selected:
                eligible = reference_sets[index] if split == "train" else np.arange(len(ids))
                for option in options:
                    candidates = eligible[y[eligible] == option]
                    best = candidates[np.argsort(sim[index, candidates])[::-1][:5]]
                    references[option] = [
                        {"id": str(ids[ref]), "similarity": float(sim[index, ref])}
                        for ref in best
                    ]
            gate.append({
                "split": split, "id": str(item), "incumbent": row["incumbent"], "selected": selected,
                "disagreement": varied, "nearest": nearest, "margin": margin,
                "neighbor_top3": classes[ranked[:3]].tolist(), "votes": dict(votes),
                "candidates": options, "references": references,
            })
    (OUT / "gate.json").write_text(json.dumps({"margin_threshold": threshold, "rows": gate}, indent=2))
    for split in ("train", "test"):
        selected = [row for row in gate if row["split"] == split and row["selected"]]
        total = sum(row["split"] == split for row in gate)
        print(f"{split}: {len(selected)}/{total} selected for VLM")
        if split == "train":
            errors = sum(train[item]["incumbent"] != label for item, label in zip(ids, y))
            caught = sum(train[row["id"]]["incumbent"] != train[row["id"]]["true_label"] for row in selected)
            print(f"Training validation errors covered: {caught}/{errors}")
            possible = sum(
                train[row["id"]]["incumbent"] != train[row["id"]]["true_label"]
                and train[row["id"]]["true_label"] in row["candidates"]
                for row in selected
            )
            print(f"Training errors with true label among candidate classes: {possible}/{errors}")


if __name__ == "__main__":
    main()
