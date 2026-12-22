"""Evaluate VLM-assisted decisions against the labeled training validation set."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "round4"
ROUND3 = ROOT / "outputs" / "round3"


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def make_decision(row, record, rule):
    incumbent = row["incumbent"]
    if record is None:
        return incumbent
    first = record["primary"]
    new = first["label"]
    if new == incumbent:
        return incumbent
    pairwise = record["pairwise"]
    confirmed = pairwise is not None and pairwise["label"] == new
    support = row["votes"].get(new, 0)
    neighbor = new in row["neighbor_top3"]
    strong = first["probability"] >= 0.75 and pairwise is not None and pairwise["probability"] >= 0.8
    rules = {
        "vlm_primary": True,
        "vlm_pairwise_confirmed": confirmed,
        "vlm_confirmed_supported": confirmed and (support >= 1 or row["nearest"] == new),
        "vlm_confirmed_two_votes": confirmed and support >= 2,
        "vlm_confirmed_neighbor": confirmed and neighbor,
        "vlm_confirmed_strong": confirmed and strong,
        "vlm_supported_or_strong": confirmed and ((support >= 2 and neighbor) or strong),
        "vlm_confirmed_disagreement": confirmed and row["disagreement"],
    }
    return new if rules[rule] else incumbent


def main():
    gates = json.loads((OUT / "gate.json").read_text(encoding="utf-8"))["rows"]
    records = {}
    for line in (OUT / "vlm_predictions.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records[(record["split"], record["id"])] = record
    missing = [r["id"] for r in gates if r["selected"] and (r["split"], r["id"]) not in records]
    if missing:
        raise ValueError(f"{len(missing)} selected images have not been classified")
    train_labels = {r["id"]: r["true_label"] for r in read(ROUND3 / "oof_predictions.csv")}
    train_rows = [r for r in gates if r["split"] == "train"]
    test_rows = [r for r in gates if r["split"] == "test"]
    y = np.array([train_labels[row["id"]] for row in train_rows])
    current_train = np.array([row["incumbent"] for row in train_rows])
    current_test = np.array([row["incumbent"] for row in test_rows])
    rules = [
        "vlm_primary", "vlm_pairwise_confirmed", "vlm_confirmed_supported", "vlm_confirmed_two_votes",
        "vlm_confirmed_neighbor", "vlm_confirmed_strong", "vlm_supported_or_strong", "vlm_confirmed_disagreement",
    ]
    candidates = {}
    for rule in rules:
        train_pred = np.array([make_decision(row, records.get(("train", row["id"])), rule) for row in train_rows])
        test_pred = np.array([make_decision(row, records.get(("test", row["id"])), rule) for row in test_rows])
        candidates[rule] = (train_pred, test_pred)
    spatial_train = {r["id"]: r for r in read(OUT / "spatial_oof.csv")}
    spatial_test = {r["id"]: r for r in read(OUT / "spatial_test.csv")}
    candidates["spatial_siglip_clip"] = (
        np.array([spatial_train[row["id"]]["spatial_siglip_clip"] for row in train_rows]),
        np.array([spatial_test[row["id"]]["spatial_siglip_clip"] for row in test_rows]),
    )
    results = {}
    for name, (train_pred, test_pred) in candidates.items():
        results[name] = {
            "accuracy": float(np.mean(train_pred == y)),
            "correct": int(np.sum(train_pred == y)),
            "validation_errors_fixed": int(np.sum((train_pred == y) & (current_train != y))),
            "validation_errors_introduced": int(np.sum((train_pred != y) & (current_train == y))),
            "test_changes": int(np.sum(test_pred != current_test)),
        }
    ordered = sorted(results, key=lambda name: results[name]["accuracy"], reverse=True)
    selected = [name for name in ordered if results[name]["test_changes"] > 0][0]
    submitted = {r["id"]: r["label"] for r in read(ROUND3 / "submission_round3.csv")}
    if any(submitted[row["id"]] != label for row, label in zip(test_rows, current_test)):
        raise ValueError("Current best submission differs from gate predictions")
    for name, filename in [(selected, "submission_round4.csv")]:
        by_id = {row["id"]: pred for row, pred in zip(test_rows, candidates[name][1])}
        with (OUT / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows({"id": item, "label": by_id[item]} for item in submitted)
    # Save every rule's predictions for an auditable comparison.
    with (OUT / "candidate_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "incumbent", *ordered])
        writer.writerows(zip([r["id"] for r in test_rows], current_test, *(candidates[name][1] for name in ordered)))
    classes = sorted(set(y))
    report = {
        "incumbent_validation_accuracy": float(np.mean(current_train == y)),
        "validation_size": len(y),
        "selected_model": selected,
        "models": results,
        "selected_confusion_matrix": confusion_matrix(y, candidates[selected][0], labels=classes).tolist(),
        "classes": classes,
    }
    (OUT / "vlm_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ordered:
        r = results[name]
        print(f"{name}: {r['accuracy']:.4%}, fixes {r['validation_errors_fixed']}, new errors {r['validation_errors_introduced']}, changes {r['test_changes']}")
    print(f"Selected candidate: {selected}")


if __name__ == "__main__":
    main()
