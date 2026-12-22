"""Common-fold Round 9 evaluation on validated pretrained feature caches."""
from hashlib import file_digest
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from foodclass.config import ROOT, fingerprint, load_config, project_path, require_full_authorization
from foodclass.data import load_tables, make_folds
from foodclass.evaluation import classification_metrics, prior_adjust, validate_probabilities
from foodclass.features import atomic_json, source_digest, validate_features
from foodclass.inference import validate_submission
from foodclass.training.fusion import (
    FoldScores, anchor_fold, choose_fusion, class_prior, evaluate_heads, unit_vectors,
)
from foodclass.training.heads import fit_head, fit_pseudo_student


def load_history_probabilities(spec, train, test, classes):
    with np.load(project_path(spec["path"]), allow_pickle=False) as data:
        for key, expected in (("ids", train.id), ("test_ids", test.id), ("classes", classes)):
            np.testing.assert_array_equal(data[key], expected, err_msg=f"Archive {key} mismatch")
        if "y" in data:
            np.testing.assert_array_equal(data["y"], train.label)
        arrays = tuple(validate_probabilities(data[f'{spec["key"]}_{split}'])
                       for split in ("oof", "test"))
        if any(array.shape != (count, len(classes))
               for array, count in zip(arrays, (len(train), len(test)))):
            raise ValueError("Historical probabilities have incompatible shapes")
        return arrays


def round8_kernel(spec, train, test):
    """Match the historical mix of pooled, texture and patch cosine kernels."""
    feature_key = json.loads(project_path(spec["feature_metrics"]).read_text())["feature_key"]
    parts = {}
    groups = {
        "texture": ("penultimate_cov", "final_tokens_cov", "penultimate_std", "final_tokens_std"),
        "patch": ("penultimate_mean", "final_tokens_mean"),
    }
    for split, frame in (("train", train), ("test", test)):
        with np.load(project_path(spec["local"].format(split=split)), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], frame.id)
            fields = {key: data[key] for names in groups.values() for key in names}
        archive = spec["pooled"].format(split=split, feature_key=feature_key)
        with np.load(project_path(archive), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], frame.id)
            fields["global"] = unit_vectors(unit_vectors(data["pooled"]).mean(1))
        parts[split] = fields
    kernels = {}
    for key in parts["train"]:
        x = np.concatenate((parts["train"][key], parts["test"][key]))
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite Round 8 features in {key}")
        kernels[key] = (x @ parts["train"][key].T).astype(np.float64)
    texture = sum(kernels[key] for key in groups["texture"]) / 4
    patch = sum(kernels[key] for key in groups["patch"]) / 2
    return .5 * kernels["global"] + .25 * (texture + patch)


def open_feature_families(config, train, test):
    extract_config = load_config(project_path(config["extraction_config"]))
    output = project_path(extract_config["output_dir"])
    reports = output / "reports" / "framework"
    manifest = json.loads((output / "cache" / "manifest.json").read_text())
    gate = json.loads((reports / "gate.json").read_text())
    config_hash = fingerprint(extract_config)
    if (gate["config_fingerprint"] != config_hash or gate["pytest_passed"] is not True
            or gate["mps_passed"] is not True or gate["benchmark_images"] != 32):
        raise RuntimeError("The extraction run lacks its MPS and test gate receipt")
    groups, missing, digests = {}, {}, {}
    for key, spec in config["families"].items():
        evidence = manifest.get(f"{key}_full")
        if evidence is None:
            if not spec.get("optional", False):
                raise ValueError(f"Required feature extraction is incomplete: {key}")
            missing[key] = manifest.get(f"{key}_preflight", {"status": "missing"})
            continue
        if key not in gate["validated_models"] or evidence["config_fingerprint"] != config_hash:
            raise ValueError(f"Unverified full feature evidence: {key}")
        matrices = []
        for split, frame in (("train", train), ("test", test)):
            stats = evidence["results"][split]
            if stats["device"] != "mps" or stats["finite"] is not True:
                raise ValueError(f"Invalid device or finite status for {key} {split}")
            cache_path = output / "cache" / "features" / f"{key}_{split}.npz"
            with cache_path.open("rb") as stream:
                digests[cache_path.name] = file_digest(stream, "sha256").hexdigest()
            with np.load(cache_path, allow_pickle=False) as data:
                _, features = validate_features(data["ids"], data["features"], frame.id)
                provenance = json.loads(str(data["provenance"].item()))
                expected = next(model for model in extract_config["models"] if model["key"] == key)
                if (provenance["model"] != expected or provenance["seed"] != config["seed"]
                        or list(features.shape) != stats["shape"]
                        or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4)):
                    raise ValueError(f"Feature evidence mismatch for {key} {split}")
                if provenance["adapter"].get("classification_model", False):
                    classifier_probabilities = validate_probabilities(data["probabilities"])
                    expected_probability_shape = stats["classifier_probability_shape"]
                    if list(classifier_probabilities.shape) != expected_probability_shape:
                        raise ValueError(f"Food prior has inconsistent shape for {key} {split}")
                    features = np.concatenate((features, unit_vectors(classifier_probabilities)
                                               .astype(np.float32)), axis=1)
                matrices.append(features)
        groups[key] = np.concatenate(matrices)
    if not groups:
        raise ValueError("No complete feature caches")
    return groups, missing, digests


def dispute_ids(config, test, classes):
    history = load_config(project_path(config["history_config"]))["history"]
    refs = []
    for key in ("round5", "round7"):
        frame = pd.read_csv(project_path(history[key]["path"]), dtype={"id": str})
        validate_submission(frame, test.id, classes)
        refs.append(frame.label.to_numpy())
    return test.id.to_numpy()[refs[0] != refs[1]]


def mps_setup(config, features, labels, output):
    import os
    from foodclass.runtime import resolve_device, synchronize
    from foodclass.training.residual import fit_residual

    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Run with PYTORCH_ENABLE_MPS_FALLBACK=0")
    device = resolve_device()
    settings = config["residual"]
    print(json.dumps({"device": str(device), "dtype": "float32",
                      "batch_size": settings["batch_size"], "num_workers": 0,
                      "cache_hit": True, "stage": "residual head preflight"}), flush=True)
    # First 32 rows of the fixed training fold. This fit is discarded.
    train, _ = make_folds(labels, 5, config["seed"])[0]
    subset = train[:32]
    if len(np.unique(labels[subset])) != len(np.unique(labels)):
        # Guarantee coverage while preserving a deterministic exact 32 rows.
        first = [train[labels[train] == label][0] for label in np.unique(labels)]
        subset = np.r_[first, train[~np.isin(train, first)][:32 - len(first)]]
    check = {**settings, "epochs": 1}
    started = time.perf_counter()
    fit_residual(features[subset], labels[subset], features[subset], check,
                 classes=len(np.unique(labels)), device=device, seed=config["seed"], tau=1.)
    synchronize(device)
    elapsed = time.perf_counter() - started
    atomic_json(output / "residual_preflight.json",
                {"device": str(device), "images": 32, "seconds": elapsed, "finite": True,
                 "images_per_second": 32 / elapsed,
                 "estimated_cross_validation_seconds": elapsed * len(labels) / 32 * 4
                 * settings["epochs"] * 2})
    return device, fit_residual


def evaluate_round9(config, dry_run=False):
    require_full_authorization(config)
    print(json.dumps({"device": "cpu", "dtype": "float32/float64",
                      "batch_size": None, "num_workers": 0, "cache_hit": True,
                      "stage": "calibrated linear heads and kernel SVM"}), flush=True)
    output = project_path(config["evaluation_directory"])
    allowed = project_path("outputs/round9_hetero").resolve()
    if not output.resolve().is_relative_to(allowed):
        raise ValueError("Evaluation output must stay under outputs/round9_hetero")
    output.mkdir(parents=True, exist_ok=True)
    train, test, _ = load_tables(project_path(config["data_zip"]))
    classes, labels = np.unique(train.label, return_inverse=True)
    groups, missing, cache_digests = open_feature_families(config, train, test)
    combined = np.concatenate(list(groups.values()), axis=1)
    device, fit_residual = mps_setup(config, combined, labels, output)
    if dry_run:
        return
    seed = config["seed"]
    settings = config["training"]
    reference = {name: load_history_probabilities(spec, train, test, classes)
                 for name, spec in config["baselines"].items()}
    test_rows = np.arange(len(train), len(train) + len(test))
    excluded = set(dispute_ids(config, test, classes))
    oof, fold_test, fold_notes = {}, {}, []
    fold_index = np.full(len(train), -1)
    with threadpool_limits(settings["cpu_threads"]):
        kernel = round8_kernel(config["anchor"], train, test)
        for fold, (fit, validation) in enumerate(make_folds(labels, 5, seed)):
            print(f"Evaluating fold {fold}", flush=True)
            keys = np.r_[validation, test_rows]
            train_y = labels[fit]
            prior = class_prior(train_y, len(classes))
            inner_splits = settings["inner_splits"]
            fold_index[validation] = fold
            anchor = anchor_fold(kernel, labels, fit, validation, test_rows, inner_splits, seed)
            recorded = reference["round8"][0][validation]
            np.testing.assert_array_equal(anchor.validation.argmax(1), recorded.argmax(1),
                                          err_msg="Round 8 anchor labels do not match this outer fold")
            # BLAS and libsvm versions can move calibrated probabilities slightly.
            max_anchor_error = float(np.max(np.abs(anchor.validation - recorded)))
            if max_anchor_error > 0.001:
                raise ValueError(f"Round 8 probability replay differs by {max_anchor_error:.6f}")
            anchor.validation = recorded
            outcomes = {"round8_fold_anchor": (anchor.validation, anchor.test)}
            fold_notes.append({"fold": fold, "fit_count": len(fit), "validation_count": len(validation),
                               "round8_replay_max_abs_probability_delta": max_anchor_error,
                               "heads": {}})
            note = fold_notes[-1]
            scores = {}
            for name, features in {**groups, "concatenated": combined}.items():
                options, records = evaluate_heads(features[fit], train_y, features[keys], settings["heads"],
                                                  inner_splits=inner_splits, seed=seed, prior_tau=0.)
                note["heads"][name] = records
                for kind, (_, probabilities) in options.items():
                    outcomes[f"{name}_{kind}"] = (probabilities[:len(validation)],
                                                   probabilities[len(validation):])
                top = max(records, key=lambda kind: tuple(records[kind]["inner_metrics"][metric]
                          for metric in ("balanced_accuracy", "micro_accuracy")))
                inside, outside = options[top]
                if name in groups:
                    scores[name] = FoldScores(inside, outside[:len(validation)], outside[len(validation):])
                    outcomes[f"{name}_selected"] = (scores[name].validation, scores[name].test)
                    note["heads"][name]["selected"] = top
            representatives = {}
            lineage_metrics = {}
            for name, probabilities in scores.items():
                lineage = config["families"][name]["lineage"]
                metrics = classification_metrics(train_y, probabilities.inner.argmax(1))
                rank = (metrics["balanced_accuracy"], metrics["micro_accuracy"])
                if lineage not in lineage_metrics or rank > lineage_metrics[lineage]:
                    representatives[lineage] = name
                    lineage_metrics[lineage] = rank
            distinct = {name: scores[name] for name in representatives.values()}
            note["lineage_representatives"] = representatives
            outcomes["nested_greedy"], note["fusion"] = choose_fusion(
                anchor, distinct, train_y, settings["blend_weights"])
            outcomes["nested_greedy_prior"] = tuple(
                prior_adjust(probability, prior, settings["prior_tau"])
                for probability in outcomes["nested_greedy"])
            for name, tau in (("residual", 0.), ("residual_logit_adjustment", settings["prior_tau"])):
                probabilities = fit_residual(combined[fit], train_y, combined[keys], config["residual"],
                                             classes=len(classes), device=device, seed=seed + fold, tau=tau)
                outcomes[name] = (probabilities[:len(validation)], probabilities[len(validation):])
            outcomes["residual_prior"] = tuple(
                prior_adjust(probability, prior, settings["prior_tau"])
                for probability in outcomes["residual"])
            pseudo = config["pseudo"]
            representatives = {}
            for item in note["fusion"]:
                name = item["family"]
                group = config["families"][name]["lineage"]
                representatives.setdefault(group, scores[name].test)
            if representatives and "siglip" not in representatives:
                representatives["siglip"] = anchor.test
            note["pseudo_teachers"] = sorted(representatives)
            note["pseudo_count"] = 0
            note["pseudo_eligible"] = len(representatives) >= pseudo["minimum_families"]
            if note["pseudo_eligible"]:
                teachers = np.stack([prior_adjust(p, prior, settings["prior_tau"])
                                     for p in representatives.values()])
                mean = teachers.mean(0)
                votes = teachers.argmax(2)
                selected = ((votes == votes[0]).all(0) & (mean.max(1) >= pseudo["confidence"])
                            & ~test.id.isin(excluded).to_numpy())
                note["pseudo_count"] = int(selected.sum())
                student_base = fit_head(combined[fit], train_y, "lr", inner_splits, seed)
                probabilities = student_base.predict_proba(combined[keys])
                outcomes["pseudo_student_supervised"] = (probabilities[:len(validation)],
                                                           probabilities[len(validation):])
                for weight in pseudo["weights"]:
                    student = student_base
                    if selected.any():
                        student = fit_pseudo_student(student_base, combined[fit], train_y,
                                                     combined[test_rows[selected]], mean[selected].argmax(1),
                                                     weight)
                    probabilities = student.predict_proba(combined[keys])
                    outcomes[f"pseudo_weight_{weight}"] = (probabilities[:len(validation)],
                                                          probabilities[len(validation):])
            for name, (valid_p, test_p) in outcomes.items():
                oof.setdefault(name, np.full((len(train), len(classes)), np.nan))[validation] = valid_p
                fold_test.setdefault(name, []).append(test_p)
            atomic_json(output / "evaluation_progress.json", {"folds": fold_notes})

    # A conditional pseudo experiment is comparable only if all outer folds ran.
    complete = {name: (p, np.mean(fold_test[name], axis=0)) for name, p in oof.items()
                if len(fold_test[name]) == 5 and np.isfinite(p).all()}
    complete.update(reference)
    metrics = {name: classification_metrics(labels, p.argmax(1)) for name, (p, _) in complete.items()}
    for name in metrics:
        metrics[name]["fold_metrics"] = [
            classification_metrics(labels[fold_index == fold], complete[name][0][fold_index == fold].argmax(1))
            for fold in range(5)]
    report = {"metrics": metrics, "folds": fold_notes, "missing_models": missing,
              "provenance": {"config_fingerprint": fingerprint(config), "seed": seed,
                             "source_digest": source_digest(ROOT), "cache_sha256": cache_digests},
              "features": {name: {"dimension": int(x.shape[1]), "lineage": config["families"][name]["lineage"]}
                           for name, x in groups.items()},
              "pseudo_complete": all(note["pseudo_eligible"] for note in fold_notes)}
    atomic_json(output / "evaluation.json", report)
    np.savez_compressed(output / "evaluation.npz", ids=train.id.to_numpy(dtype=str),
                        test_ids=test.id.to_numpy(dtype=str), classes=classes.astype(str), fold_index=fold_index,
                        **{f"{name}_{split}": p for name, pair in complete.items()
                           for split, p in zip(("oof", "test"), pair)})
    return report
