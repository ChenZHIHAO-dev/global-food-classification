"""Extract frozen DINOv2 features, validate an SVM, and predict the test set."""

import argparse
import csv
import hashlib
import io
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import SVC
from transformers import AutoImageProcessor, AutoModel


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "facebook/dinov2-base"
MODEL_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
IMAGE_SIZE = 224
PADDING_COLOR = (124, 116, 104)
SEED = 42


def read_csv(archive, filename, fields):
    with archive.open(filename) as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
        if reader.fieldnames != fields:
            raise ValueError(f"{filename}: expected columns {fields}, got {reader.fieldnames}")
        rows = list(reader)
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not item for item in ids):
        raise ValueError(f"{filename}: invalid or duplicate IDs")
    return rows


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def model_source(model_dir):
    if model_dir.is_dir():
        return str(model_dir), {"local_files_only": True}
    return MODEL_ID, {"revision": MODEL_REVISION}


def extract_features(archive, ids, split, output_dir, metadata, extractor, batch_size):
    cache = output_dir / f"features_{split}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if (
                saved["metadata"].item() == metadata
                and np.array_equal(saved["ids"], ids)
            ):
                features = saved["features"]
                print(f"{split}: loaded cached features {features.shape}", flush=True)
                return features

    processor, model, device = extractor()
    all_features = []
    started = time.monotonic()
    for offset in range(0, len(ids), batch_size):
        batch_ids = ids[offset : offset + batch_size]
        images = []
        for image_id in batch_ids:
            with Image.open(io.BytesIO(archive.read(f"{split}_images/{image_id}"))) as im:
                images.append(
                    ImageOps.pad(
                        im.convert("RGB"),
                        (IMAGE_SIZE, IMAGE_SIZE),
                        method=Image.Resampling.BICUBIC,
                        color=PADDING_COLOR,
                    )
                )
        inputs = processor(
            images=images,
            do_resize=False,
            do_center_crop=False,
            return_tensors="pt",
        )
        inputs = {name: value.to(device) for name, value in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            cls_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        all_features.append(cls_features)
        done = min(offset + batch_size, len(ids))
        if offset == 0 or done % (batch_size * 5) == 0 or done == len(ids):
            print(f"{split}: {done}/{len(ids)} ({time.monotonic() - started:.1f}s)", flush=True)

    features = np.concatenate(all_features).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise ValueError("Extracted features contain NaN or infinity")
    temp = cache.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez_compressed(file, features=features, ids=ids, metadata=metadata)
    temp.replace(cache)
    print(f"{split}: extracted {features.shape}", flush=True)
    return features


def build_svm_search(cv):
    pipeline = Pipeline(
        [("normalize", Normalizer(norm="l2")), ("svm", SVC())]
    )
    parameter_grid = [
        {"svm__kernel": ["linear"], "svm__C": [0.1, 1.0, 10.0, 100.0]},
        {
            "svm__kernel": ["rbf"],
            "svm__C": [1.0, 10.0, 100.0],
            "svm__gamma": ["scale", 0.1],
        },
    ]
    return GridSearchCV(
        pipeline, parameter_grid, cv=cv, scoring="accuracy", n_jobs=1,
        error_score="raise", refit=True,
    )


def validate(features, labels, ids, output_dir):
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    predictions = np.empty_like(labels)
    fold_indices = np.zeros(len(labels), dtype=int)
    fold_results = []

    # Hyperparameter search uses only the training portion of each outer fold.
    for fold, (train_index, val_index) in enumerate(outer_cv.split(features, labels), start=1):
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        search = build_svm_search(inner_cv)
        search.fit(features[train_index], labels[train_index])
        predicted = search.predict(features[val_index])
        predictions[val_index] = predicted
        fold_indices[val_index] = fold
        accuracy = accuracy_score(labels[val_index], predicted)
        fold_results.append({
            "fold": fold,
            "validation_size": int(len(val_index)),
            "correct": int(np.sum(predicted == labels[val_index])),
            "accuracy": float(accuracy),
            "best_params": search.best_params_,
        })
        print(f"Fold {fold}: accuracy={accuracy:.4%}, {search.best_params_}", flush=True)

    classes = sorted(set(labels))
    accuracy = float(accuracy_score(labels, predictions))
    metrics = {
        "outer_folds": fold_results,
        "oof_accuracy": accuracy,
        "correct": int(np.sum(predictions == labels)),
        "total": int(len(labels)),
        "mean_fold_accuracy": float(np.mean([item["accuracy"] for item in fold_results])),
        "std_fold_accuracy": float(np.std([item["accuracy"] for item in fold_results])),
        "classes": classes,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=classes, output_dict=True, zero_division=0
        ),
    }
    with (output_dir / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", "predicted_label", "fold"])
        writer.writerows(zip(ids, labels, predictions, fold_indices))
    print(f"OOF accuracy: {metrics['correct']}/{metrics['total']} = {accuracy:.4%}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".cache" / "dinov2-base")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = choose_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    print(f"Device: {device}", flush=True)

    config = {
        "data_sha256": hashlib.sha256(args.data_zip.read_bytes()).hexdigest(),
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "image_size": IMAGE_SIZE,
        "padding_color": PADDING_COLOR,
        "feature": "CLS token",
        "normalization": "SVM L2 normalization",
        "seed": SEED,
    }
    metadata = json.dumps(config, sort_keys=True)
    loaded = None

    def extractor():
        nonlocal loaded
        if loaded is None:
            source, kwargs = model_source(args.model_dir)
            processor = AutoImageProcessor.from_pretrained(source, use_fast=False, **kwargs)
            model = AutoModel.from_pretrained(source, use_safetensors=True, **kwargs)
            model.requires_grad_(False)
            model.eval().to(device)
            loaded = processor, model, device
        return loaded

    with ZipFile(args.data_zip) as archive:
        train_rows = read_csv(archive, "train.csv", ["id", "label"])
        test_rows = read_csv(archive, "test.csv", ["id"])
        template = read_csv(archive, "submission_example.csv", ["id", "label"])
        train_ids = np.array([row["id"] for row in train_rows])
        test_ids = np.array([row["id"] for row in test_rows])
        labels = np.array([row["label"] for row in train_rows])
        if set(train_ids) & set(test_ids):
            raise ValueError("Training and test image IDs overlap")
        if {row["id"] for row in template} != set(test_ids):
            raise ValueError("Test IDs do not match the submission template")

        features = extract_features(
            archive, train_ids, "train", args.output_dir, metadata, extractor, args.batch_size
        )
        metrics = validate(features, labels, train_ids, args.output_dir)
        metrics["config"] = config
        metrics["feature_dimension"] = int(features.shape[1])
        metrics["device"] = str(device)
        metrics["environment"] = {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in ("torch", "transformers", "scikit-learn", "numpy", "Pillow", "joblib")
            },
        }
        metrics_path = args.output_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        # Refit on all available labeled training data before predicting the official test set.
        final_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        final_search = build_svm_search(final_cv)
        final_search.fit(features, labels)
        joblib.dump(final_search.best_estimator_, args.output_dir / "svm.joblib")
        metrics["final_best_params"] = final_search.best_params_
        metrics["full_training_accuracy"] = float(final_search.score(features, labels))
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Final SVM parameters: {final_search.best_params_}", flush=True)

        test_features = extract_features(
            archive, test_ids, "test", args.output_dir, metadata, extractor, args.batch_size
        )
        predicted_labels = final_search.predict(test_features)
        by_id = dict(zip(test_ids, predicted_labels))
        if not set(predicted_labels).issubset(set(labels)):
            raise ValueError("Invalid predicted class")
        submission = args.output_dir / "submission.csv"
        with submission.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "label"])
            writer.writeheader()
            writer.writerows(
                {"id": row["id"], "label": by_id[row["id"]]} for row in template
            )
        print(f"Saved {len(template)} predictions to {submission}", flush=True)


if __name__ == "__main__":
    main()
