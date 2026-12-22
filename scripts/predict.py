"""Validate cached probabilities and export an explicit prediction strategy."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from foodclass.config import load_config, project_path
from foodclass.data import load_tables
from foodclass.inference import postprocess, write_submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if "evaluation_config" in config:
        from foodclass.inference.candidates import diagnose
        evaluation = load_config(project_path(config["evaluation_config"]))
        output = project_path(config["output_dir"])
        if not output.resolve().is_relative_to(project_path("outputs/round10").resolve()):
            raise ValueError("Prediction artifacts must stay under outputs/round10")
        archive = project_path(evaluation["evaluation_directory"]) / "evaluation.npz"
        if args.dry_run:
            print(f"Would audit candidates from {archive}")
            return
        diagnose(evaluation, archive, output)
        return
    prediction = config.get("prediction", {})
    runtime = config.get("runtime", {})
    print(json.dumps({"device": "cpu", "dtype": "float64", "batch_size": runtime.get("batch_size", 4),
                      "num_workers": runtime.get("num_workers", 0),
                      "cache": prediction.get("probabilities"),
                      "strategy": prediction.get("strategy", "argmax")}, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run complete. No candidate was written.")
        return
    train, test, _ = load_tables(project_path(config["data_zip"]))
    classes = np.unique(train.label)
    with np.load(project_path(prediction["probabilities"]), allow_pickle=False) as cache:
        if not np.array_equal(cache["test_ids"], test.id.to_numpy()):
            raise ValueError("Probability cache has inconsistent test ID order")
        if not np.array_equal(cache["classes"], classes):
            raise ValueError("Probability class order differs from train vocabulary")
        probability = cache["test"]
    output = project_path(prediction.get("output", "outputs/round9_hetero/submissions/candidate.csv"))
    allowed = project_path("outputs/round9_hetero/submissions").resolve()
    if not output.resolve().is_relative_to(allowed):
        raise ValueError("Submission must stay under outputs/round9_hetero/submissions")
    if output.name == "best_candidate.csv":
        raise ValueError("best_candidate.csv requires an independently audited decision")
    indices = postprocess(probability, prediction.get("strategy", "argmax"))
    write_submission(output, test.id, classes[indices], classes)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
