"""Audit recorded submissions using the shared, ID-aligned history checks."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from foodclass.config import load_config, project_path
from foodclass.data import load_tables
from foodclass.evaluation.history import check_history_feasibility, score_errors
from foodclass.features import atomic_json
from foodclass.inference import validate_submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/history.yaml"))
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    train, test, _ = load_tables(project_path(config["data_zip"]))
    classes = sorted(train.label.unique())
    histories, metadata = {}, {}
    for name, item in config["history"].items():
        path = project_path(item["path"])
        frame = pd.read_csv(path, dtype={"id": str})
        validate_submission(frame, test.id, classes)
        display = item.get("display", "rounded")
        errors = score_errors(item["score"], len(test), display=display)
        histories[name] = {"frame": frame, "errors": errors}
        metadata[name] = {"path": item["path"], "score": item["score"], "errors": errors,
                          "assumed_score_display": display}
    if not histories:
        raise ValueError("Configure at least one historical submission")
    reference = next(iter(histories.values()))["frame"]
    baseline_check = check_history_feasibility(reference, histories, test.id)
    differences = {}
    for left, right in (("round5", "round7"), ("round3", "round5"), ("round3", "round7")):
        if left in histories and right in histories:
            a, b = histories[left]["frame"], histories[right]["frame"]
            mask = a.label != b.label
            differences[f"{left}__{right}"] = [
                {"id": image_id, "left": x, "right": y}
                for image_id, x, y in zip(test.id[mask], a.label[mask], b.label[mask])
            ]
    report = {"history": metadata, "differences": differences,
              "pairwise_history": baseline_check["pairwise_history"],
              "assumption": baseline_check["assumption"]}
    if args.candidate:
        candidate = pd.read_csv(project_path(args.candidate), dtype={"id": str})
        validate_submission(candidate, test.id, classes)
        report["candidate_check"] = check_history_feasibility(candidate, histories, test.id)
    output = project_path(args.output or config["output"])
    if not output.resolve().is_relative_to(project_path("outputs").resolve()):
        raise ValueError("Audit reports must stay under outputs/")
    atomic_json(output, report)
    print(json.dumps({"report": str(output), "history_count": len(histories),
                      "candidate_check": report.get("candidate_check")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
