"""Quick class-dependent stacking on the existing out-of-fold predictions."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[2] / "outputs"
OUT = ROOT / "round4"


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    rnd3_train, rnd3_test = read(ROOT / "round3" / "oof_predictions.csv"), read(ROOT / "round3" / "candidate_predictions.csv")
    train_ids = [row["id"] for row in rnd3_train]
    test_ids = [row["id"] for row in rnd3_test]
    y = np.array([row["true_label"] for row in rnd3_train])
    classes = np.array(sorted(set(y)))
    model_predictions = {}

    def add(name, train_file, test_file, field):
        tr = {row["id"]: row[field] for row in read(train_file)}
        te = {row["id"]: row[field] for row in read(test_file)}
        model_predictions[name] = (np.array([tr[item] for item in train_ids]), np.array([te[item] for item in test_ids]))

    r3 = ROOT / "round3"
    opt = ROOT / "optimization"
    for name in ("siglip2", "clip_large_tta", "siglip_clip_large", "regularized_mlp", "round2_incumbent"):
        add(name, r3 / "oof_predictions.csv", r3 / "candidate_predictions.csv", name)
    add("finetune", r3 / "finetune_oof.csv", r3 / "finetune_test.csv", "siglip_finetuned")
    add("dino", opt / "dino" / "oof_predictions.csv", opt / "dino" / "candidate_predictions.csv", "dino_cls_patch")
    add("clip_large", opt / "large_ensemble" / "oof_predictions.csv", opt / "large_ensemble" / "candidate_predictions.csv", "clip_large_visual_semantic")
    add("siglip384", OUT / "highres_oof.csv", OUT / "highres_test.csv", "siglip384")
    add("dual_clip", OUT / "highres_oof.csv", OUT / "highres_test.csv", "siglip_dual_clip")
    add("highres_soft", OUT / "highres_oof.csv", OUT / "highres_test.csv", "highres_soft")
    gate = json.loads((OUT / "gate.json").read_text())["rows"]
    current_train = {row["id"]: row["incumbent"] for row in gate if row["split"] == "train"}
    current_test = {row["id"]: row["incumbent"] for row in gate if row["split"] == "test"}
    incumbent = np.array([current_train[item] for item in train_ids])
    incumbent_test = np.array([current_test[item] for item in test_ids])
    model_predictions["incumbent"] = (incumbent, incumbent_test)

    train = np.column_stack([np.searchsorted(classes, pair[0]) for pair in model_predictions.values()])
    test = np.column_stack([np.searchsorted(classes, pair[1]) for pair in model_predictions.values()])
    y_encoded = np.searchsorted(classes, y)
    eye = np.eye(len(classes), dtype=np.float64)
    X = eye[train].reshape(len(y), -1)
    Xt = eye[test].reshape(len(test_ids), -1)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    results = {}
    predictions = {}
    for c in (0.1, 1.0, 10.0):
        oof = np.empty_like(y)
        for ref, val in folds.split(X, y):
            clf = LogisticRegression(C=c, max_iter=1000)
            clf.fit(X[ref], y[ref])
            oof[val] = clf.predict(X[val])
        clf = LogisticRegression(C=c, max_iter=1000).fit(X, y)
        pred = clf.predict(Xt)
        name = f"stack_logistic_C{c}"
        results[name] = {"accuracy": float(np.mean(oof == y)), "test_changes": int(np.sum(pred != incumbent_test))}
        predictions[name] = pred
    for smoothing in (5.0, 20.0):
        def vote_weights(ref):
            weights = np.empty((train.shape[1], len(classes)))
            for i in range(train.shape[1]):
                prediction = train[ref, i]
                correct = prediction == y_encoded[ref]
                overall = correct.mean()
                for k in range(len(classes)):
                    mask = prediction == k
                    weights[i, k] = (correct[mask].sum() + smoothing * overall) / (mask.sum() + smoothing)
            return weights
        def predict(matrix, weights):
            votes = np.einsum("nmc,mc->nc", eye[matrix], weights)
            return classes[votes.argmax(axis=1)]
        oof = np.empty_like(y)
        for ref, val in folds.split(train, y):
            oof[val] = predict(train[val], vote_weights(ref))
        pred = predict(test, vote_weights(np.arange(len(y))))
        name = f"class_reliability_vote_{smoothing}"
        results[name] = {"accuracy": float(np.mean(oof == y)), "test_changes": int(np.sum(pred != incumbent_test))}
        predictions[name] = pred
    ordered = sorted(results, key=lambda name: results[name]["accuracy"], reverse=True)
    for name in ordered:
        print(f"{name}: {results[name]['accuracy']:.4%}, changes={results[name]['test_changes']}")
    best = next((name for name in ordered if results[name]["test_changes"]), None)
    if best is not None:
        by_id = dict(zip(test_ids, predictions[best]))
        with (OUT / "submission_stack.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows({"id": row["id"], "label": by_id[row["id"]]} for row in read(r3 / "submission_round3.csv"))
    (OUT / "stack_metrics.json").write_text(json.dumps({"selected": best, "models": results}, indent=2))


if __name__ == "__main__":
    main()
