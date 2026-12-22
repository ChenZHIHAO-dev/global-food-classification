"""Leakage-safe repeated CV stacking for Round 9 feature families."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "round9_hetero"
CACHE = OUT / "cache"
SEED = 42


def load_data(zip_path: Path):
    import csv, io
    from zipfile import ZipFile
    with ZipFile(zip_path) as z:
        train = list(csv.DictReader(io.TextIOWrapper(z.open("train.csv"), encoding="utf-8-sig")))
        test = list(csv.DictReader(io.TextIOWrapper(z.open("test.csv"), encoding="utf-8-sig")))
    y_names = np.asarray([r["label"] for r in train])
    classes = np.unique(y_names)
    y = np.searchsorted(classes, y_names)
    ids = np.asarray([r["id"] for r in train])
    test_ids = np.asarray([r["id"] for r in test])
    return ids, test_ids, y, classes


def load_families(ids, test_ids):
    result = {}
    for path in sorted(CACHE.glob("*_train_4view.npz")):
        key = path.name.split("_train_4view.npz")[0]
        test_path = CACHE / f"{key}_test_4view.npz"
        if not test_path.exists():
            continue
        with np.load(path, allow_pickle=False) as a, np.load(test_path, allow_pickle=False) as b:
            if np.array_equal(a["ids"], ids) and np.array_equal(b["ids"], test_ids):
                result[key] = (a["features"].astype(np.float32), b["features"].astype(np.float32))
    if not result:
        raise RuntimeError("No Round 9 feature cache found. Run extract_features.py first.")
    return result


def probabilities(kind, x_train, y, tr, va, x_test, classes):
    if kind == "lr":
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, max_iter=400, random_state=SEED))
        model.fit(x_train[tr], y[tr])
        return model.predict_proba(x_train[va]), model.predict_proba(x_test)
    if kind == "lr_balanced":
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=400, random_state=SEED))
        model.fit(x_train[tr], y[tr])
        return model.predict_proba(x_train[va]), model.predict_proba(x_test)
    if kind == "ridge":
        model = make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))
        model.fit(x_train[tr], y[tr])
        return (softmax(model.decision_function(x_train[va]), axis=1),
                softmax(model.decision_function(x_test), axis=1))
    if kind == "mlp":
        model = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128,), alpha=1e-4, batch_size=32,
            max_iter=120, early_stopping=True, validation_fraction=.15,
            learning_rate_init=2e-3, random_state=SEED))
        model.fit(x_train[tr], y[tr])
        return model.predict_proba(x_train[va]), model.predict_proba(x_test)
    raise ValueError(kind)


def adjust(p, train_y, tau):
    prior = np.bincount(train_y, minlength=p.shape[1]).astype(float)
    prior /= prior.sum()
    return softmax(np.log(np.clip(p, 1e-8, 1)) - tau * np.log(prior)[None, :], axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--heads", nargs="+", default=["lr", "lr_balanced", "ridge", "mlp"])
    args = parser.parse_args()
    ids, test_ids, y, classes = load_data(args.data_zip)
    families = load_families(ids, test_ids)
    n, c = len(y), len(classes)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=SEED)
    sums = {f"{f}:{h}": np.zeros((n, c), dtype=np.float64)
            for f in families for h in args.heads}
    test_sums = {f"{f}:{h}": np.zeros((len(test_ids), c), dtype=np.float64)
                 for f in families for h in args.heads}
    counts = np.zeros(n, dtype=int)
    for fold, (tr, va) in enumerate(cv.split(np.zeros(n), y), 1):
        counts[va] += 1
        print(f"fold {fold}/{5*args.repeats}", flush=True)
        for family, (x, xt) in families.items():
            for head in args.heads:
                p, q = probabilities(head, x, y, tr, va, xt, classes)
                sums[f"{family}:{head}"][va] += p
                test_sums[f"{family}:{head}"] += q / (5 * args.repeats)
    oof = {k: v / counts[:, None] for k, v in sums.items()}
    # Average the heads within each family, then build an OOF meta matrix.
    family_oof = {f: np.mean([oof[f"{f}:{h}"] for h in args.heads], axis=0)
                  for f in families}
    family_test = {f: np.mean([test_sums[f"{f}:{h}"] for h in args.heads], axis=0)
                   for f in families}
    report = {"families": list(families), "heads": args.heads,
              "repeats": args.repeats, "n_train": n, "n_test": len(test_ids),
              "models": {}}
    for name, probs in {**oof, **family_oof}.items():
        for tau in (0.0, .5, 1.0):
            adj = adjust(probs, y, tau)
            key = f"{name}:tau{tau}"
            report["models"][key] = {
                "micro_accuracy": float(accuracy_score(y, adj.argmax(1))),
                "balanced_accuracy": float(balanced_accuracy_score(y, adj.argmax(1))),
            }
    # Meta stacking uses only OOF predictions, so no validation labels enter a
    # model that produced those rows.
    meta_x = np.concatenate([family_oof[f] for f in families], axis=1)
    meta_t = np.concatenate([family_test[f] for f in families], axis=1)
    meta = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
    meta.fit(meta_x, y)
    meta_oof = meta.predict_proba(meta_x)
    meta_test = meta.predict_proba(meta_t)
    for tau in (0.0, .5, 1.0):
        adj = adjust(meta_oof, y, tau)
        report["models"][f"stack:tau{tau}"] = {
            "micro_accuracy": float(accuracy_score(y, adj.argmax(1))),
            "balanced_accuracy": float(balanced_accuracy_score(y, adj.argmax(1))),
        }
    np.savez_compressed(OUT / "reports/stacking_probabilities.npz",
                        ids=ids, test_ids=test_ids, y=y, classes=classes,
                        **{f"oof_{k}": v for k, v in oof.items()},
                        **{f"test_{k}": v for k, v in test_sums.items()},
                        **{f"family_oof_{k}": v for k, v in family_oof.items()},
                        **{f"family_test_{k}": v for k, v in family_test.items()},
                        stack_oof=meta_oof, stack_test=meta_test)
    (OUT / "reports/stacking_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
