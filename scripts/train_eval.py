"""YAML entry point for authorized nested evaluation of cached features."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from foodclass.config import ROOT, fingerprint, load_config, project_path, require_full_authorization
from foodclass.data import load_tables
from foodclass.features import require_gate, validate_features
from foodclass.training import cross_validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    runtime = config.get("runtime", {})
    features = config.get("features", {})
    settings = {"device": "cpu", "dtype": "float32", "batch_size": runtime.get("batch_size", 4),
                "num_workers": runtime.get("num_workers", 0), "cache": features,
                "full_run_authorized": config.get("full_run_authorized", False)}
    print(json.dumps(settings, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run complete. Cached feature evaluation is configured.")
        return
    require_full_authorization(config)
    require_gate(config, project_path(config.get("gate_receipt",
                 "outputs/round9_hetero/reports/framework/gate.json")), fingerprint(config), ROOT)
    train, test, _ = load_tables(project_path(config["data_zip"]))
    arrays = []
    for split, ids in (("train", train.id), ("test", test.id)):
        with np.load(project_path(features[split]), allow_pickle=False) as cache:
            _, values = validate_features(cache["ids"], cache["features"], ids)
            arrays.append(values)
    training = config.get("training", {})
    teachers = {}
    for family, paths in training.get("teacher_features", {}).items():
        family_arrays = []
        for split, ids in (("train", train.id), ("test", test.id)):
            with np.load(project_path(paths[split]), allow_pickle=False) as cache:
                _, values = validate_features(cache["ids"], cache["features"], ids)
                family_arrays.append(values)
        teachers[family] = tuple(family_arrays)
    excluded = set()
    history_paths = training.get("history_disagreement_files", [])
    if history_paths:
        import pandas as pd
        from foodclass.inference import validate_submission
        history_labels = []
        for path in history_paths:
            frame = pd.read_csv(project_path(path), dtype={"id": str})
            validate_submission(frame, test.id, np.unique(train.label))
            history_labels.append(frame.label.to_numpy())
        disagreements = np.any(np.stack(history_labels) != history_labels[0], axis=0)
        excluded = set(test.id[disagreements])
    if training.get("pseudo_weight") is not None and len(history_paths) < 2:
        raise ValueError("Pseudo-labeling requires at least two history files for disagreement exclusion")
    result = cross_validate(arrays[0], train.label.to_numpy(), arrays[1],
                            kind=training.get("head", "lr"), seed=config["seed"],
                            inner_splits=training.get("inner_splits", 3),
                            param_grid=training.get("param_grid"),
                            prior_tau=training.get("prior_tau", 0.0),
                            pseudo_weight=training.get("pseudo_weight"),
                            teacher_features=teachers, test_ids=test.id.to_numpy(),
                            excluded_ids=excluded)
    output = project_path(config.get("evaluation_output", "outputs/round9_hetero/reports/evaluation.npz"))
    allowed = project_path("outputs/round9_hetero").resolve()
    if not output.resolve().is_relative_to(allowed):
        raise ValueError("Evaluation output must stay under outputs/round9_hetero")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, ids=train.id.to_numpy(dtype=str), test_ids=test.id.to_numpy(dtype=str),
                        classes=result["classes"].astype(str), oof=result["oof"], test=result["test"],
                        fold_index=result["fold_index"])
    output.with_suffix(".json").write_text(json.dumps({"metrics": result["metrics"],
        "folds": result["folds"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
