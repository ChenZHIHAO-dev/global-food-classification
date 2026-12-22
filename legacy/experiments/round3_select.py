"""Choose round-three prediction combinations by labeled validation performance."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "round3"
PREVIOUS = ROOT / "outputs" / "optimization"


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def vote(members, predictions, scores):
    members = sorted(set(members), key=lambda name: scores[name], reverse=True)
    return np.array([Counter(row).most_common(1)[0][0] for row in zip(*(predictions[name] for name in members))])


def consensus_override(predictions, members, threshold):
    result = []
    for row in zip(predictions["round2_incumbent"], *(predictions[name] for name in members)):
        prior, *labels = row
        candidate, count = Counter(labels).most_common(1)[0]
        result.append(candidate if count >= threshold else prior)
    return np.array(result)


def main():
    metrics = json.loads((OUT / "metrics.json").read_text())
    oof = read(OUT / "oof_predictions.csv")
    test = read(OUT / "candidate_predictions.csv")
    y = np.array([row["true_label"] for row in oof])
    train_predictions = {name: np.array([row[name] for row in oof]) for name in metrics["models"]}
    test_predictions = {name: np.array([row[name] for row in test]) for name in metrics["models"]}
    if (OUT / "finetune_metrics.json").exists():
        tuned_train = {row["id"]: row for row in read(OUT / "finetune_oof.csv")}
        tuned_test = {row["id"]: row for row in read(OUT / "finetune_test.csv")}
        train_predictions["siglip_finetuned"] = np.array([tuned_train[row["id"]]["siglip_finetuned"] for row in oof])
        test_predictions["siglip_finetuned"] = np.array([tuned_test[row["id"]]["siglip_finetuned"] for row in test])
    scores = {name: float(np.mean(pred == y)) for name, pred in train_predictions.items()}
    vote_sets = {
        "diverse_visual_vote": ["round2_incumbent", "siglip2", "clip_large_tta", "regularized_mlp", "four_model_fusion"],
        "prior_plus_probabilities": ["round2_incumbent", "round3_soft_vote", "round3_mlp_soft_vote"],
    }
    if "siglip_finetuned" in scores:
        vote_sets["finetuned_diverse_vote"] = [
            "round2_incumbent", "siglip_finetuned", "regularized_mlp", "siglip_clip_large", "clip_large_tta"
        ]
        vote_sets["prior_finetuned_mlp"] = ["round2_incumbent", "siglip_finetuned", "regularized_mlp"]
    for name, members in vote_sets.items():
        train_predictions[name] = vote(members, train_predictions, scores)
        test_predictions[name] = vote(members, test_predictions, scores)
        scores[name] = float(np.mean(train_predictions[name] == y))
    members = ["siglip2", "clip_large_tta", "four_model_fusion", "regularized_mlp"]
    for threshold in (3, 4):
        name = f"consensus_override_{threshold}"
        train_predictions[name] = consensus_override(train_predictions, members, threshold)
        test_predictions[name] = consensus_override(test_predictions, members, threshold)
        scores[name] = float(np.mean(train_predictions[name] == y))

    current = test_predictions["round2_incumbent"]
    submitted = {row["id"]: row["label"] for row in read(PREVIOUS / "submission_optimized.csv")}
    ids = [row["id"] for row in test]
    if not np.array_equal(current, np.array([submitted[item] for item in ids])):
        raise ValueError("Incumbent predictions differ from submitted file")
    ordered = sorted(scores, key=scores.get, reverse=True)
    selected = []
    for name in ordered:
        predictions = test_predictions[name]
        if np.array_equal(current, predictions) or any(np.array_equal(test_predictions[item], predictions) for item in selected):
            continue
        selected.append(name)
        if len(selected) == 2:
            break
    for index, name in enumerate(selected):
        filename = "submission_round3.csv" if index == 0 else "submission_round3_alt.csv"
        by_id = dict(zip(ids, test_predictions[name]))
        with (OUT / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows({"id": item, "label": by_id[item]} for item in submitted)
    for name, filename in [("siglip_clip_large", "submission_siglip_clip.csv")]:
        by_id = dict(zip(ids, test_predictions[name]))
        with (OUT / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows({"id": item, "label": by_id[item]} for item in submitted)
    comparison = []
    for name in ordered:
        row = {
            "model": name, "accuracy": scores[name], "correct": int(np.sum(train_predictions[name] == y)),
            "test_changes_from_round2": int(np.sum(test_predictions[name] != current)),
        }
        comparison.append(row)
        print(f"{name}: {row['accuracy']:.4%}, changes={row['test_changes_from_round2']}")
    report = {
        "primary": selected[0],
        "alternate": selected[1] if len(selected) == 2 else None,
        "comparisons": comparison,
        "classes": metrics["classes"],
        "primary_confusion_matrix": confusion_matrix(y, train_predictions[selected[0]], labels=metrics["classes"]).tolist(),
    }
    (OUT / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected {selected}", flush=True)


if __name__ == "__main__":
    main()
