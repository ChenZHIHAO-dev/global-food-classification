"""Compare independent round-four candidates and train a reference-based reranker."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "round4"
ROUND3 = ROOT / "outputs" / "round3"


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return {(r["split"], r["id"]): r for line in file if line.strip() for r in [json.loads(line)]}


def zscore(matrix):
    return (matrix - matrix.mean(axis=0)) / np.maximum(matrix.std(axis=0), 1e-8)


def ref_candidate(row, record, rule):
    incumbent = row["incumbent"]
    if record is None:
        return incumbent
    proposed = record["primary"]["label"]
    pair = record["pairwise"]
    confirmed = pair is not None and pair["label"] == proposed
    if rule == "primary":
        return proposed
    if rule == "confirmed":
        return proposed if confirmed else incumbent
    if rule == "supported":
        return proposed if confirmed and row["votes"].get(proposed, 0) >= 2 else incumbent
    return proposed if confirmed and record["primary"]["probability"] >= 0.75 and pair["probability"] >= 0.8 else incumbent


def patch_candidate(row, record, rule):
    if record is None:
        return row["incumbent"]
    labels = list(record["scores"])
    values = np.array([[record["scores"][label][key] for key in ("global", "raw", "centered")] for label in labels])
    standardized = zscore(values)
    if rule == "global":
        return labels[values[:, 0].argmax()]
    if rule == "consensus":
        ranks = values.argmax(axis=0)
        return labels[ranks[0]] if len(set(ranks)) == 1 else row["incumbent"]
    combined = standardized @ np.array([0.4, 0.3, 0.3])
    if rule == "vote":
        combined += 0.8 * np.array([np.log1p(row["votes"].get(label, 0)) for label in labels])
    return labels[combined.argmax()]


def ranker_features(row, patch, vlm, ref, highres):
    labels = row["candidates"]
    values = np.array([[patch["scores"][label][key] for key in ("global", "raw", "centered")] for label in labels])
    normalized = zscore(values)
    features = []
    for index, label in enumerate(labels):
        primary, pair = vlm["primary"], vlm["pairwise"]
        ref_primary, ref_pair = ref["primary"], ref["pairwise"]
        features.append([
            float(label == row["incumbent"]), float(label == row["nearest"]),
            row["votes"].get(label, 0) / 12, *normalized[index],
            float(label == primary["label"]) * primary["probability"],
            float(pair is not None and label == pair["label"]),
            float(label == ref_primary["label"]) * ref_primary["probability"],
            float(ref_pair is not None and label == ref_pair["label"]),
            sum(value == label for value in highres.values()) / max(1, len(highres)),
        ])
    return np.array(features)


def main():
    gates = json.loads((OUT / "gate.json").read_text())["rows"]
    vlm = read_jsonl(OUT / "vlm_predictions.jsonl")
    ref = read_jsonl(OUT / "reference_vlm_predictions.jsonl")
    patch = {(r["split"], r["id"]): r for r in json.loads((OUT / "patch_matching.json").read_text())}
    train_rows = [r for r in gates if r["split"] == "train"]
    test_rows = [r for r in gates if r["split"] == "test"]
    truth = {r["id"]: r["true_label"] for r in read(ROUND3 / "oof_predictions.csv")}
    y = np.array([truth[row["id"]] for row in train_rows])
    incumbent = np.array([row["incumbent"] for row in train_rows])
    incumbent_test = np.array([row["incumbent"] for row in test_rows])
    candidates = {}
    highres = {}
    if (OUT / "highres_metrics.json").exists():
        metrics = json.loads((OUT / "highres_metrics.json").read_text())
        hr_train = {r["id"]: r for r in read(OUT / "highres_oof.csv")}
        hr_test = {r["id"]: r for r in read(OUT / "highres_test.csv")}
        for name in metrics["models"]:
            candidates[name] = (
                np.array([hr_train[row["id"]][name] for row in train_rows]),
                np.array([hr_test[row["id"]][name] for row in test_rows]),
            )
        highres = {(split, item): {k: v for k, v in row.items() if k not in ("id", "true_label")}
                   for split, records in (("train", hr_train), ("test", hr_test))
                   for item, row in records.items()}
    if (OUT / "convnext_metrics.json").exists():
        conv_metrics = json.loads((OUT / "convnext_metrics.json").read_text())
        conv_train = {r["id"]: r for r in read(OUT / "convnext_oof.csv")}
        conv_test = {r["id"]: r for r in read(OUT / "convnext_test.csv")}
        for name in conv_metrics["models"]:
            candidates[name] = (
                np.array([conv_train[row["id"]][name] for row in train_rows]),
                np.array([conv_test[row["id"]][name] for row in test_rows]),
            )
        for split, records in (("train", conv_train), ("test", conv_test)):
            for item, row in records.items():
                highres.setdefault((split, item), {}).update({k: v for k, v in row.items() if k not in ("id", "true_label")})

    def map_predictions(decision):
        return tuple(np.array([decision(row, (row["split"], row["id"])) for row in rows]) for rows in (train_rows, test_rows))

    for name in ("primary", "confirmed", "supported", "strong"):
        candidates[f"reference_{name}"] = map_predictions(lambda row, key: ref_candidate(row, ref.get(key), name))
    for name in ("global", "consensus", "vote"):
        candidates[f"patch_{name}"] = map_predictions(lambda row, key: patch_candidate(row, patch.get(key), name))

    def agreement(row, key):
        proposed = ref_candidate(row, ref.get(key), "confirmed")
        predicted = patch_candidate(row, patch.get(key), "vote")
        return proposed if proposed == predicted else row["incumbent"]

    candidates["reference_patch_agreement"] = map_predictions(agreement)
    if highres:
        names = ("siglip384", "siglip_dual_resolution", "highres_soft")
        candidates["highres_incumbent_vote"] = map_predictions(
            lambda row, key: Counter([row["incumbent"], row["incumbent"], *(highres[key][name] for name in names)]).most_common(1)[0][0]
        )
        candidates["highres_reference_agreement"] = map_predictions(
            lambda row, key: ref_candidate(row, ref.get(key), "confirmed")
            if ref_candidate(row, ref.get(key), "confirmed") == highres[key]["highres_soft"]
            else row["incumbent"]
        )
    if "convnext_clip_siglip" in candidates:
        candidates["convnext_highres_vote"] = map_predictions(
            lambda row, key: Counter([row["incumbent"], highres[key]["highres_soft"], highres[key]["convnext_clip_siglip"]]).most_common(1)[0][0]
        )

    def feature_rows(rows):
        selected = [i for i, row in enumerate(rows) if row["selected"]]
        features = []
        for i in selected:
            row = rows[i]
            key = (row["split"], row["id"])
            features.append(ranker_features(row, patch[key], vlm[key], ref[key], highres.get(key, {})))
        return np.array(selected), np.stack(features)

    tr_idx, x = feature_rows(train_rows)
    te_idx, xt = feature_rows(test_rows)
    target = np.array([[label == y[i] for label in train_rows[i]["candidates"]] for i in tr_idx], dtype=int)
    incorrect = incumbent[tr_idx] != y[tr_idx]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for c in (0.1, 1.0):
        predicted_train, predicted_test = incumbent.copy(), incumbent_test.copy()
        for train, val in folds.split(x, incorrect):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
            model.fit(x[train].reshape(-1, x.shape[-1]), target[train].reshape(-1))
            p = model.predict_proba(x[val].reshape(-1, x.shape[-1]))[:, 1].reshape(len(val), 3)
            for index, choice in zip(tr_idx[val], p.argmax(axis=1)):
                predicted_train[index] = train_rows[index]["candidates"][choice]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        model.fit(x.reshape(-1, x.shape[-1]), target.reshape(-1))
        p = model.predict_proba(xt.reshape(-1, xt.shape[-1]))[:, 1].reshape(len(te_idx), 3)
        for index, choice in zip(te_idx, p.argmax(axis=1)):
            predicted_test[index] = test_rows[index]["candidates"][choice]
        candidates[f"reference_reranker_C{c}"] = (predicted_train, predicted_test)

    results = {}
    for name, (train, test) in candidates.items():
        results[name] = {
            "accuracy": float(np.mean(train == y)), "correct": int(np.sum(train == y)),
            "validation_fixes": int(np.sum((train == y) & (incumbent != y))),
            "validation_new_errors": int(np.sum((train != y) & (incumbent == y))),
            "test_changes": int(np.sum(test != incumbent_test)),
        }
    ordered = sorted(results, key=lambda name: results[name]["accuracy"], reverse=True)
    selected = []
    for name in ordered:
        if results[name]["test_changes"] and not any(np.array_equal(candidates[name][1], candidates[prev][1]) for prev in selected):
            selected.append(name)
            if len(selected) == 2:
                break
    incumbent_submission = {r["id"]: r["label"] for r in read(ROUND3 / "submission_round3.csv")}
    for index, name in enumerate(selected):
        filename = "submission_round4_final.csv" if index == 0 else "submission_round4_alternate.csv"
        by_id = dict(zip([r["id"] for r in test_rows], candidates[name][1]))
        with (OUT / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows({"id": item, "label": by_id[item]} for item in incumbent_submission)
    highres_names = [name for name in ("siglip384", "siglip_dual_resolution", "siglip384_clip", "siglip_dual_clip", "highres_soft") if name in results]
    best_highres = max(highres_names, key=lambda name: results[name]["accuracy"]) if highres_names else None
    if best_highres is not None:
        by_id = dict(zip([row["id"] for row in test_rows], candidates[best_highres][1]))
        with (OUT / "submission_highres.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows({"id": item, "label": by_id[item]} for item in incumbent_submission)
    convnext_names = [name for name in ("convnext", "convnext_siglip", "convnext_clip_siglip", "convnext_highres_vote") if name in results]
    best_convnext = max(convnext_names, key=lambda name: results[name]["accuracy"]) if convnext_names else None
    if best_convnext is not None:
        by_id = dict(zip([row["id"] for row in test_rows], candidates[best_convnext][1]))
        with (OUT / "submission_convnext.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows({"id": item, "label": by_id[item]} for item in incumbent_submission)
    classes = sorted(set(y))
    report = {
        "incumbent_accuracy": float(np.mean(incumbent == y)),
        "models": results, "selected": selected, "best_highres": best_highres, "best_convnext": best_convnext,
        "classes": classes,
        "selected_confusion_matrix": confusion_matrix(y, candidates[selected[0]][0], labels=classes).tolist(),
    }
    (OUT / "final_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ordered:
        r = results[name]
        print(f"{name}: {r['accuracy']:.4%}, fixes={r['validation_fixes']}, harms={r['validation_new_errors']}, test changes={r['test_changes']}")
    print("Selected", selected)


if __name__ == "__main__":
    main()
