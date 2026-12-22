"""Reapply balanced assignment to the frozen round-five model variants.

All inputs to prediction are image-based model outputs. Score comparisons are
a separate file-level consistency check after prediction, never a training loss.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from round5_compare import balanced
from round3_food import write_submission
from train_dinov2_svm import ROOT, SEED, read_csv

BASE = ROOT / "outputs"
OUT = BASE / "round7"
MODEL = "finetuned_neighbors"
CANDIDATE = OUT / "submission_so400m_knn_uniform.csv"
HISTORY = [
    ("submission.csv", .97532),
    ("optimization/submission_optimized.csv", .99013),
    ("optimization/submission_large_soft.csv", .98684),
    ("round3/submission_round3.csv", .99342),
    ("round3/submission_siglip_clip.csv", .98684),
    ("round5/submission_so400m_uniform_assumption.csv", .99671),
]
MODELS = ["finetuned", "svm", "neighbors", "finetuned_svm", "finetuned_neighbors", "all_three"]


def read_predictions(path, ids, template, classes):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["id", "label"]
        rows = list(reader)
    assert [row["id"] for row in rows] == [row["id"] for row in template]
    values = {row["id"]: row["label"] for row in rows}
    assert len(rows) == len(values) == len(ids) and set(values) == set(ids)
    assert set(values.values()) <= set(classes)
    return np.array([values[item] for item in ids])


def simulate(labels, models):
    # Match round6_simulate's stratified, overlapping 608-image batches.
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(labels == j) for j in range(10)]
    result = {}
    for scenario in ["near_uniform", "mild_imbalance"]:
        correct = {key: [] for key in models}
        for _ in range(300):
            counts = rng.permutation([61]*8 + [60]*2)
            if scenario == "mild_imbalance":
                a, b = rng.choice(10, size=2, replace=False)
                counts[a] -= 2
                counts[b] += 2
            subset = rng.permutation(np.concatenate([rng.choice(g, n, replace=False)
                                 for g, n in zip(groups, counts)]))
            assert len(set(subset)) == 608
            for key, p in models.items():
                correct[key].append(int((balanced(p[subset]) == labels[subset]).sum()))
        delta = np.subtract(correct[MODEL], correct["all_three"])
        result[scenario] = dict(mean_correct={k:float(np.mean(v)) for k,v in correct.items()},
                                wins=int((delta>0).sum()), ties=int((delta==0).sum()),
                                losses=int((delta<0).sum()))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with ZipFile(args.data_zip) as z:
        train = read_csv(z, "train.csv", ["id", "label"])
        test = read_csv(z, "test.csv", ["id"])
        template = read_csv(z, "submission_example.csv", ["id","label"])
    y = np.array([row["label"] for row in train])
    cl, labels = np.unique(y, return_inverse=True)
    ids = np.array([row["id"] for row in test])
    with np.load(BASE/"round5/finetune_comparison.npz") as f:
        np.testing.assert_array_equal(f["ids"], [row["id"] for row in train])
        np.testing.assert_array_equal(f["test_ids"], ids)
        np.testing.assert_array_equal(f["classes"], cl)
        pairs = {k:(f[k+"_oof"],f[k+"_test"]) for k in MODELS}
    with np.load(BASE/"round5/finetune_probabilities.npz") as f:
        np.testing.assert_array_equal(f["test_ids"], ids)
        np.testing.assert_array_equal(f["y"], y)
        folds, full = f["folds"], f["full"]
        np.testing.assert_allclose((folds.mean(0)+full)*.5, pairs["finetuned"][1])
    predictions, stats = {}, {}
    for key, (p, q) in pairs.items():
        for scores in (p, q):
            assert np.isfinite(scores).all() and scores.min() >= 0
            np.testing.assert_allclose(scores.sum(1), 1., atol=1e-5)
        predictions[key] = cl[balanced(q)]
        stats[key] = int((p.argmax(1)==labels).sum())
    for k in (0, 1):
        np.testing.assert_allclose(pairs[MODEL][k],
            .7*pairs["finetuned"][k] + .3*pairs["neighbors"][k])
    candidate = predictions[MODEL]
    write_submission(CANDIDATE, template, ids, candidate)
    def load(path):
        return read_predictions(path, ids, template, cl)
    np.testing.assert_array_equal(load(CANDIDATE), candidate)
    incumbent = load(BASE/"round5/submission_so400m_uniform_assumption.csv")
    np.testing.assert_array_equal(predictions["all_three"], incumbent)
    predictions["round6_specialist"] = load(BASE/"round6/submission_specialist_uniform.csv")

    # Test sensitivity by varying one input at a time, keeping all other inputs fixed.
    def predict(tuned, w):
        return cl[balanced(w*tuned + (1-w)*pairs["neighbors"][1])]
    agreement = np.array([predict(fold,.7) == candidate for fold in folds])
    changed = candidate != incumbent
    variation = {str(w):int((predict(pairs["finetuned"][1],w) != candidate).sum())
                 for w in (.60,.65,.70,.75,.80,.85)}
    stability = dict(weight_change_counts=variation,
                     fold_change_counts=(~agreement).sum(1).tolist(),
                     fold_support_on_differences=agreement[:,changed].sum(0).tolist())
    changed_records = [dict(id=str(ids[i]), previous=str(incumbent[i]), predicted=str(candidate[i]),
                       raw_leader=str(cl[pairs[MODEL][1][i].argmax()]),
                       score_previous=float(pairs[MODEL][1][i,np.searchsorted(cl,incumbent[i])]),
                       score_predicted=float(pairs[MODEL][1][i,np.searchsorted(cl,candidate[i])]))
                       for i in np.flatnonzero(changed)]
    # If two files differ at d positions, their error counts differ by at most d
    # and sum to at least d. Only compare aggregate distances of complete files.
    n = len(ids)
    history = [load(BASE/f) for f,_ in HISTORY]
    errors = np.array([round(n*(1-score)) for _,score in HISTORY])
    assert all(abs((n-e)/n-score)<1e-5 for e,(_,score) in zip(errors,HISTORY))
    checks = {}
    for name,pred in predictions.items():
        distances = np.array([np.sum(pred!=old) for old in history])
        bound = int(np.abs(distances-errors).max())
        checks[name] = dict(distances=distances.tolist(), minimum_errors=bound,
                            accuracy_upper_bound=(n-bound)/n)
    report = dict(model=MODEL, n_test=n, n_train=len(y), raw_oof_correct=stats,
                  changes=changed_records, stability=stability,
                  history=HISTORY, inferred_error_counts=errors.tolist(),
                  conditional_file_checks=checks,
                  sha256=hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
                  simulation=simulate(labels,{k:pairs[k][0] for k in ("all_three", MODEL)}))
    (OUT/"validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
