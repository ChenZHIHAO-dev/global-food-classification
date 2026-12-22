"""Select a final candidate using labeled out-of-fold validation predictions."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[2]
OPT = ROOT / "outputs" / "optimization"


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def vote(models, predictions, scores):
    ordered = sorted(set(models), key=lambda name: scores[name], reverse=True)
    result = []
    for labels in zip(*(predictions[name] for name in ordered)):
        counts = Counter(labels)
        result.append(max(counts, key=counts.get))
    return np.array(result)


def main():
    baseline_oof = read(ROOT / "outputs" / "oof_predictions.csv")
    baseline_submission = read(ROOT / "outputs" / "submission.csv")
    train_ids = [row["id"] for row in baseline_oof]
    test_ids = [row["id"] for row in baseline_submission]
    y = np.array([row["true_label"] for row in baseline_oof])
    classes = sorted(set(y))
    train_predictions = {"baseline_dinov2": np.array([row["predicted_label"] for row in baseline_oof])}
    test_predictions = {"baseline_dinov2": np.array([row["label"] for row in baseline_submission])}
    family_best = {}
    for family in ("dino", "ensemble", "large_ensemble", "soft_ensemble"):
        directory = OPT / family
        if not (directory / "metrics.json").exists():
            continue
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        train_rows = {row["id"]: row for row in read(directory / "oof_predictions.csv")}
        test_rows = {row["id"]: row for row in read(directory / "candidate_predictions.csv")}
        if set(train_rows) != set(train_ids) or set(test_rows) != set(test_ids):
            raise ValueError(f"Mismatched image IDs for {family}")
        if any(train_rows[item]["true_label"] != label for item, label in zip(train_ids, y)):
            raise ValueError(f"Mismatched labels for {family}")
        for model in metrics["models"]:
            name = f"{family}/{model}"
            train_predictions[name] = np.array([train_rows[item][model] for item in train_ids])
            test_predictions[name] = np.array([test_rows[item][model] for item in test_ids])
        family_best[family] = f"{family}/{metrics['selected_model']}"

    scores = {name: float(np.mean(pred == y)) for name, pred in train_predictions.items()}
    vote_sets = {
        "vote_dino_clip_fusion": [
            "dino/dino_cls_patch", "ensemble/clip_visual", family_best.get("ensemble", ""),
        ],
        "vote_best_families": list(family_best.values()),
        "vote_diverse_large": [
            "dino/dino_cls_patch", "ensemble/clip_visual", "large_ensemble/clip_large_visual",
            "large_ensemble/clip_large_visual_semantic", family_best.get("large_ensemble", ""),
        ],
    }
    for name, members in vote_sets.items():
        members = list(dict.fromkeys(member for member in members if member in scores))
        if len(members) < 3:
            continue
        train_predictions[name] = vote(members, train_predictions, scores)
        test_predictions[name] = vote(members, test_predictions, scores)
        scores[name] = float(np.mean(train_predictions[name] == y))

    best = max(scores, key=scores.get)
    baseline = test_predictions["baseline_dinov2"]
    comparisons = []
    for name in sorted(scores, key=scores.get, reverse=True):
        comparisons.append({
            "model": name,
            "accuracy": scores[name],
            "correct": int(np.sum(train_predictions[name] == y)),
            "test_changes_from_baseline": int(np.sum(test_predictions[name] != baseline)),
        })
    selected_predictions = test_predictions[best]
    if len(test_ids) != len(set(test_ids)) or not set(selected_predictions).issubset(classes):
        raise ValueError("Invalid selected predictions")
    with (OPT / "submission_optimized.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "label"])
        writer.writerows(zip(test_ids, selected_predictions))
    alternate = "soft_ensemble/soft_large_only"
    if alternate in test_predictions:
        with (OPT / "submission_large_soft.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "label"])
            writer.writerows(zip(test_ids, test_predictions[alternate]))
    report = {
        "selected_model": best,
        "large_soft_alternate": alternate if alternate in test_predictions else None,
        "comparisons": comparisons,
        "classes": classes,
        "selected_confusion_matrix": confusion_matrix(y, train_predictions[best], labels=classes).tolist(),
    }
    (OPT / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in comparisons:
        print(f"{row['model']}: {row['accuracy']:.4%} ({row['correct']}/{len(y)}), changes={row['test_changes_from_baseline']}")
    print(f"Selected: {best}")


if __name__ == "__main__":
    main()
