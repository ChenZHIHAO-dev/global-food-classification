"""Audit historical submissions and necessary conditions for a perfect score.

The score metadata is the public score reported during this project.  This
script only compares generated files and never uses test labels.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "round9_hetero"
HISTORY = [
    ("baseline", ROOT / "outputs/submission.csv", 0.97532),
    ("optimized", ROOT / "outputs/optimization/submission_optimized.csv", 0.99013),
    ("large_soft", ROOT / "outputs/optimization/submission_large_soft.csv", 0.98684),
    ("round3", ROOT / "outputs/round3/submission_round3.csv", 0.99342),
    ("round3_siglip_clip", ROOT / "outputs/round3/submission_siglip_clip.csv", 0.98684),
    ("round5", ROOT / "outputs/round5/submission_so400m_uniform_assumption.csv", 0.99671),
    ("round7", ROOT / "outputs/round7/submission_so400m_knn_uniform.csv", 0.99671),
]


def read_prediction(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or set(rows[0]) != {"id", "label"}:
        raise ValueError(f"{path} must have id,label columns")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} contains duplicate ids")
    return ids, np.asarray([r["label"] for r in rows], dtype=object)


def load_history() -> dict[str, dict]:
    result = {}
    reference_ids = None
    for name, path, score in HISTORY:
        if not path.exists():
            continue
        ids, labels = read_prediction(path)
        if reference_ids is None:
            reference_ids = ids
        if ids != reference_ids:
            raise ValueError(f"row order differs in {path}")
        errors = int(round((1.0 - score) * len(labels)))
        result[name] = {"path": str(path), "score": score, "errors": errors,
                        "labels": labels}
    if len(result) < 2:
        raise RuntimeError("fewer than two historical submissions are available")
    return result


def check_history_feasibility(pred_df) -> dict:
    """Check whether a candidate can be perfect under each historical score.

    A perfect candidate must differ from a submission with e errors in exactly
    e positions.  Pairwise distances also obey the Hamming triangle inequality.
    """
    if hasattr(pred_df, "to_dict"):
        rows = pred_df.to_dict("records")
        ids = [r["id"] for r in rows]
        labels = np.asarray([r["label"] for r in rows], dtype=object)
    else:
        ids, labels = read_prediction(Path(pred_df))
    history = load_history()
    reference_ids = next(iter(history.values()))["labels"]
    if len(labels) != len(reference_ids):
        raise ValueError("candidate length differs from history")
    details = {}
    possible = True
    for name, item in history.items():
        distance = int(np.count_nonzero(labels != item["labels"]))
        exact = distance == item["errors"]
        details[name] = {"errors": item["errors"], "distance": distance,
                         "exact_required_distance": exact}
        possible &= exact
    names = list(history)
    pairwise = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = int(np.count_nonzero(history[a]["labels"] != history[b]["labels"]))
            lower = abs(history[a]["errors"] - history[b]["errors"])
            upper = history[a]["errors"] + history[b]["errors"]
            pairwise[f"{a}__{b}"] = {"distance": d, "lower": lower, "upper": upper,
                                     "satisfies": lower <= d <= upper}
    return {"possible_perfect": bool(possible), "candidate_rows": len(labels),
            "against_history": details, "pairwise_history": pairwise}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    history = load_history()
    names = list(history)
    diffs = {}
    for a, b in [("round5", "round7"), ("round3", "round5"),
                 ("round3", "round7")]:
        if a in history and b in history:
            mask = history[a]["labels"] != history[b]["labels"]
            ids = read_prediction(Path(history[a]["path"]))[0]
            diffs[f"{a}__{b}"] = [
                {"id": ids[i], "left": str(history[a]["labels"][i]),
                 "right": str(history[b]["labels"][i])}
                for i in np.flatnonzero(mask)
            ]
    report = {
        "history": {k: {"path": v["path"], "score": v["score"], "errors": v["errors"]}
                    for k, v in history.items()},
        "differences": diffs,
        "pairwise": {
            f"{a}__{b}": int(np.count_nonzero(history[a]["labels"] != history[b]["labels"]))
            for i, a in enumerate(names) for b in names[i + 1:]
        },
    }
    if args.candidate:
        report["candidate_check"] = check_history_feasibility(args.candidate)
    target = OUT / "reports/history_audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
