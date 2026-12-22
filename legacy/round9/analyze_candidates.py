"""Compare Round 9 posterior calibration and three batch post-processors."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "round9_hetero"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_history import check_history_feasibility


def assign(prob: np.ndarray, counts: np.ndarray) -> np.ndarray:
    slots = np.repeat(np.arange(prob.shape[1]), counts)
    cost = -np.log(np.clip(prob[:, slots], 1e-12, 1))
    rows, cols = linear_sum_assignment(cost)
    result = np.empty(prob.shape[0], dtype=int)
    result[rows] = slots[cols]
    return result


def write(path: Path, ids, labels, classes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label"])
        w.writerows((str(i), str(classes[j])) for i, j in zip(ids, labels))


def balanced_counts(prob):
    best, best_score = None, float("inf")
    for a in range(prob.shape[1]):
        for b in range(a + 1, prob.shape[1]):
            counts = np.full(prob.shape[1], 61, dtype=int)
            counts[[a, b]] = 60
            labels = assign(prob, counts)
            score = -np.log(np.clip(prob[np.arange(len(labels)), labels], 1e-12, 1)).sum()
            if score < best_score:
                best, best_score = counts, score
    return best


def soft_counts(raw, total=608):
    counts = np.clip(np.bincount(raw, minlength=10), 59, 62).astype(int)
    while counts.sum() < total:
        candidates = np.flatnonzero(counts < 62)
        raw_counts = np.bincount(raw, minlength=10)
        counts[candidates[np.argmax(raw_counts[candidates] - counts[candidates])]] += 1
    while counts.sum() > total:
        candidates = np.flatnonzero(counts > 59)
        counts[candidates[np.argmax(counts[candidates])]] -= 1
    return counts


def main():
    with np.load(OUT / "reports/stacking_probabilities.npz", allow_pickle=False) as d:
        ids, test_ids, y, classes = [d[k] for k in ("ids", "test_ids", "y", "classes")]
        probs = d["stack_oof"], d["stack_test"]
        family_names = sorted(k[11:] for k in d.files if k.startswith("family_oof_"))
        family_test = [d[f"family_test_{f}"] for f in family_names]
    train_prior = np.bincount(y, minlength=len(classes)).astype(float)
    train_prior /= train_prior.sum()
    oof = np.exp(np.log(np.clip(probs[0], 1e-8, 1)) - np.log(train_prior)[None, :])
    oof /= oof.sum(1, keepdims=True)
    test = np.exp(np.log(np.clip(probs[1], 1e-8, 1)) - np.log(train_prior)[None, :])
    test /= test.sum(1, keepdims=True)
    hard_counts = balanced_counts(test)
    soft = soft_counts(test.argmax(1))
    candidates = {
        "prior_argmax": oof.argmax(1),
        "soft_balance": assign(test, soft),
        "hard_balance": assign(test, hard_counts),
    }
    report = {
        "families": family_names,
        "prior_train_counts": train_prior.tolist(),
        "hard_counts": hard_counts.tolist(),
        "soft_counts": soft.tolist(),
        "oof": {},
        "candidates": {},
    }
    for name, p in [("stack_raw", probs[0]), ("prior_tau1", oof)]:
        report["oof"][name] = {
            "micro_accuracy": float(accuracy_score(y, p.argmax(1))),
            "balanced_accuracy": float(balanced_accuracy_score(y, p.argmax(1))),
        }
    for name, labels in candidates.items():
        path = OUT / "submissions" / f"{name}.csv"
        write(path, test_ids, labels, classes)
        checked = check_history_feasibility(path)
        report["candidates"][name] = {
            "path": str(path), "counts": np.bincount(labels, minlength=len(classes)).tolist(),
            "history_check": checked,
        }
    best_oof = max(report["oof"].values(), key=lambda x: x["balanced_accuracy"])
    report["gate"] = {
        "old_best_balanced_accuracy": 0.9879,
        "new_best_balanced_accuracy": best_oof["balanced_accuracy"],
        "oof_exceeds_old_best": best_oof["balanced_accuracy"] > 0.9879,
        "recommended_submission": False,
        "reason": "The heterogeneous stack did not exceed the existing local baseline, and every generated candidate must pass the exact historical-distance test.",
    }
    ensemble = np.mean(family_test, axis=0)
    family_top = []
    for i, image_id in enumerate(test_ids):
        ranking = np.argsort(ensemble[i])[::-1][:2]
        family_top.append({
            "id": str(image_id),
            "ensemble_top2": [(str(classes[j]), float(ensemble[i, j])) for j in ranking],
            "margin": float(ensemble[i, ranking[0]] - ensemble[i, ranking[1]]),
            "families": {
                f: [(str(classes[j]), float(family_test[k][i, j]))
                    for j in np.argsort(family_test[k][i])[::-1][:2]]
                for k, f in enumerate(family_names)
            },
        })
    uncertain = []
    special_id = "sf_61f094d9a9332a7f.jpg"
    for candidate_name in candidates:
        candidate_path = OUT / "submissions" / f"{candidate_name}.csv"
        with candidate_path.open(encoding="utf-8-sig") as f:
            current = {r["id"]: r["label"] for r in csv.DictReader(f)}
        for round_name in ("round5", "round7"):
            filename = ("submission_so400m_uniform_assumption.csv" if round_name == "round5"
                        else "submission_so400m_knn_uniform.csv")
            old_path = ROOT / "outputs" / round_name / filename
            with old_path.open(encoding="utf-8-sig") as f:
                old = {r["id"]: r["label"] for r in csv.DictReader(f)}
            uncertain.extend(k for k in current if current[k] != old[k])
    uncertain.append(special_id)
    uncertain_set = set(uncertain)
    family_top.sort(key=lambda r: r["margin"])
    selected_uncertain = [
        r for r in family_top if r["id"] in uncertain_set
    ][:10]
    special_rows = [r for r in family_top if r["id"] == special_id]
    report["top10_uncertain"] = special_rows + [
        r for r in selected_uncertain if r["id"] != special_id
    ][:10]
    (OUT / "reports/round9_summary.md").write_text(
        "# Round 9 summary\n\n" + json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (OUT / "reports/candidates.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
