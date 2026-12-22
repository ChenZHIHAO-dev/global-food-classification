"""Conservative pseudo-label experiment on the Round 9 meta features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "round9_hetero"
SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, required=True)
    args = parser.parse_args()
    p = OUT / "reports/stacking_probabilities.npz"
    if not p.exists():
        raise RuntimeError("Run train_stacking.py first")
    with np.load(p, allow_pickle=False) as d:
        ids, test_ids, y, classes = [d[k] for k in ("ids", "test_ids", "y", "classes")]
        families = sorted(k[11:] for k in d.files if k.startswith("family_oof_"))
        xo = np.concatenate([d[f"family_oof_{f}"] for f in families], axis=1)
        xt = np.concatenate([d[f"family_test_{f}"] for f in families], axis=1)
        family_test = [d[f"family_test_{f}"] for f in families]
    votes = np.stack([p.argmax(1) for p in family_test], axis=1)
    unanimous = np.all(votes == votes[:, :1], axis=1)
    ensemble = np.mean(family_test, axis=0)
    confident = ensemble.max(1) >= .99
    # The two historical files are the existing incumbent disagreement set.
    import csv
    def read(path):
        with path.open(encoding="utf-8-sig") as f:
            return {r["id"]: r["label"] for r in csv.DictReader(f)}
    r5, r7 = read(OUT.parent / "round5/submission_so400m_uniform_assumption.csv"), read(
        OUT.parent / "round7/submission_so400m_knn_uniform.csv")
    disagreement = {k for k in test_ids if r5[k] != r7[k]}
    eligible = unanimous & confident & np.asarray([k not in disagreement for k in test_ids])
    pseudo_y = ensemble.argmax(1)
    report = {"families": families, "eligible": int(eligible.sum()),
              "unanimous": int(unanimous.sum()), "probability_ge_0.99": int(confident.sum()),
              "excluded_history_disagreements": sorted(disagreement),
              "weights": [0.5, 1.0], "folds": {}}
    # This experiment adds only unlabeled test rows to each fold's training
    # partition.  Validation rows remain entirely from the original labels.
    for weight in (.5, 1.0):
        predictions = np.empty_like(y)
        for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True,
                                                         random_state=SEED).split(xo, y), 1):
            model = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
            x_train = np.concatenate([xo[tr], xt[eligible]], axis=0)
            y_train = np.concatenate([y[tr], pseudo_y[eligible]], axis=0)
            weights = np.concatenate([np.ones(len(tr)), np.full(int(eligible.sum()), weight)])
            model.fit(x_train, y_train, sample_weight=weights)
            predictions[va] = model.predict(xo[va])
        report["folds"][str(weight)] = {
            "micro_accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        }
    report["kept"] = bool(eligible.sum() > 0 and
                          max(v["balanced_accuracy"] for v in report["folds"].values()) >
                          .9879)
    (OUT / "reports/pseudo_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
