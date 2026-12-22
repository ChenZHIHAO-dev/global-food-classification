"""Benchmark and fine-tune the final two blocks on MPS, with a Fold 0 gate."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from foodclass.config import ROOT, fingerprint, load_config, project_path, require_full_authorization
from foodclass.data import ImageDataset, load_tables, make_folds
from foodclass.evaluation import classification_metrics, validate_probabilities
from foodclass.features import atomic_json, source_digest


def profile_rows(fit, labels):
    first = [fit[labels[fit] == label][0] for label in np.unique(labels)]
    return np.r_[first, fit[~np.isin(fit, first)][:32 - len(first)]]


def run_backbone(model_config, settings, train_data, test_data, labels, folds, frozen, output,
                 digest, config_hash, device, dry_run):
    import torch

    from foodclass.models import create_backbone
    from foodclass.runtime import release_memory
    from foodclass.training.finetune import PartialClassifier, predict, train_and_validate

    key = model_config["key"]
    folder = output / "reports"
    result = {"feature_model": key, "folds": [], "config_fingerprint": config_hash,
              "source_digest": digest}
    report = folder / f"{key}_finetune.json"
    baseline = frozen.argmax(1)
    oof = np.full(frozen.shape, np.nan)
    test_scores = []
    torch.manual_seed(42)
    fit0, _ = folds[0]
    subset = profile_rows(fit0, labels)
    example = train_data[subset[0]][1][0]

    for fold, (fit, validation) in enumerate(folds):
        adapter = classifier = None
        try:
            print(json.dumps({"device": "mps", "dtype": settings["dtype"], "model": key,
                              "batch_size": settings["batch_size"], "num_workers": 0,
                              "cached_features_used_for_baseline": True, "fold": fold}), flush=True)
            torch.manual_seed(42 + fold)
            adapter = create_backbone(model_config, device, settings["dtype"])
            classifier = PartialClassifier(adapter, frozen.shape[1], settings["last_blocks"], example)
            if fold == 0:
                _, timings = train_and_validate(classifier, train_data, subset, subset, labels,
                                                 settings, 42, dry_run=True)
                result["preflight"] = {"images": 32, "device": "mps", "finite": True, **timings,
                                       "estimated_fold_seconds": timings["train_seconds"] * len(fit) / 32
                                       * settings["epochs"] + timings["validation_seconds"]
                                       * len(validation) / 32}
                atomic_json(report, result)
                if dry_run:
                    return result
                if source_digest(ROOT) != digest:
                    raise RuntimeError("Source changed during fine-tuning preflight")
                # Discard the benchmark updates and restart from original weights.
                del classifier, adapter
                classifier = adapter = None
                release_memory()
                torch.manual_seed(42)
                adapter = create_backbone(model_config, device, settings["dtype"])
                classifier = PartialClassifier(adapter, frozen.shape[1], settings["last_blocks"], example)
            probabilities, timings = train_and_validate(
                classifier, train_data, fit, validation, labels, settings, 42 + fold)
            oof[validation] = validate_probabilities(probabilities)
            before = classification_metrics(labels[validation], baseline[validation])
            after = classification_metrics(labels[validation], probabilities.argmax(1))
            result["folds"].append({"fold": fold, "frozen": before, "finetuned": after, **timings})
            print(json.dumps(result["folds"][-1]), flush=True)
            if fold == 0 and not all(after[name] > before[name] for name in before):
                result["status"] = "fold0_gate_failed"
                atomic_json(report, result)
                return result
            q, _ = predict(classifier, test_data, np.arange(len(test_data)), settings["batch_size"])
            test_scores.append(validate_probabilities(q))
            atomic_json(report, result)
        finally:
            del classifier, adapter
            release_memory()
    result["status"] = "complete"
    result["metrics"] = classification_metrics(labels, oof.argmax(1))
    np.savez_compressed(folder / f"{key}_finetune.npz", ids=np.asarray(train_data.ids),
                        test_ids=np.asarray(test_data.ids), oof=oof, test=np.mean(test_scores, axis=0))
    atomic_json(report, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--require-mps", action="store_true", default=True)
    args = parser.parse_args()
    config = load_config(args.config)
    require_full_authorization(config)
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Run with PYTORCH_ENABLE_MPS_FALLBACK=0")
    extraction = load_config(project_path(config["extraction_config"]))
    allowed = project_path("outputs/round10")
    output = project_path(config["output_dir"])
    if not output.resolve().is_relative_to(allowed.resolve()):
        raise ValueError("Fine-tuning outputs must stay under outputs/round10")
    (output / "reports").mkdir(parents=True, exist_ok=True)
    digest = source_digest(ROOT)
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-p", "no:cacheprovider",
                    f"--junitxml={output / 'reports/pytest.xml'}"], cwd=ROOT, check=True)

    from foodclass.runtime import resolve_device

    device = resolve_device()
    data_path = project_path(extraction["data_zip"])
    train, test, _ = load_tables(data_path)
    classes, labels = np.unique(train.label, return_inverse=True)
    folds = make_folds(labels, 5, config["seed"])
    frozen_fold_index = np.empty(len(train), dtype=int)
    for index, (_, validation) in enumerate(folds):
        frozen_fold_index[validation] = index
    models = {item["key"]: item for item in extraction["models"]}
    settings = config["training"]
    train_data = ImageDataset(data_path, "train", train.id)
    test_data = ImageDataset(data_path, "test", test.id)
    lock_path = project_path(extraction["output_dir"]) / "cache" / "extraction.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with np.load(project_path(config["evaluation"]), allow_pickle=False) as data:
                for key, expected in (("ids", train.id), ("test_ids", test.id),
                                      ("classes", classes), ("fold_index", frozen_fold_index)):
                    np.testing.assert_array_equal(data[key], expected, err_msg=f"Round 9 {key} mismatch")
                for key in config["models"]:
                    try:
                        run_backbone(models[key], settings, train_data, test_data, labels, folds,
                                     data[f"{key}_selected_oof"], output, digest, fingerprint(config),
                                     device, args.dry_run)
                    except (RuntimeError, ValueError, NotImplementedError) as error:
                        path = output / "reports" / f"{key}_finetune.json"
                        report = json.loads(path.read_text()) if path.exists() else {}
                        report.update(status="failed", error=f"{type(error).__name__}: {error}")
                        atomic_json(path, report)
                        print(f"{key}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        finally:
            train_data.close()
            test_data.close()


if __name__ == "__main__":
    main()
