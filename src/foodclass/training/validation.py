"""Outer folds isolate preprocessing, teachers, and hyperparameter selection."""
import numpy as np
from foodclass.data import make_folds
from foodclass.evaluation import classification_metrics, prior_adjust
from .heads import fit_head, fit_pseudo_student


def _aligned_probability(model, x, classes):
    if not np.array_equal(model.classes_, classes):
        raise ValueError("Fold class order differs from training vocabulary")
    return model.predict_proba(x)


def cross_validate(features, labels, test_features=None, *, kind="lr", n_splits=5,
                   inner_splits=3, seed=42, param_grid=None, prior_tau=0.0,
                   pseudo_weight=None, teacher_features=None, test_ids=None,
                   excluded_ids=(), confidence=0.99, minimum_families=4):
    """Return genuine outer-OOF predictions, fold models, and diagnostics.

    For pseudo-labeling each teacher is fitted from this outer training fold.
    The caller maps distinct family names to (train_features, test_features).
    Family identities and independence must also be audited from provenance.
    """
    x, y = np.asarray(features), np.asarray(labels)
    classes = np.unique(y)
    if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("Expected finite 2D training features aligned with labels")
    xt = None if test_features is None else np.asarray(test_features)
    if xt is not None and (xt.ndim != 2 or xt.shape[1] != x.shape[1] or not np.isfinite(xt).all()):
        raise ValueError("Test feature dimensions or values are invalid")
    if pseudo_weight is not None:
        if kind != "lr" or pseudo_weight not in (0.5, 1.0):
            raise ValueError("Pseudo-label experiments require LR and weight 0.5 or 1.0")
        if xt is None or test_ids is None or len(test_ids) != len(xt):
            raise ValueError("Pseudo-labeling requires aligned test features and IDs")
        if len(set(test_ids)) != len(test_ids):
            raise ValueError("Duplicate test IDs")
        if not 0.99 <= confidence <= 1 or minimum_families < 4:
            raise ValueError("Pseudo-label confidence must be within [0.99,1] with at least four families")
        if not teacher_features or len(teacher_features) < minimum_families:
            raise ValueError("Too few independent teacher families")
        for train_family, test_family in teacher_features.values():
            if len(train_family) != len(x) or len(test_family) != len(xt):
                raise ValueError("Teacher features have inconsistent row counts")
    oof = np.zeros((len(y), len(classes)))
    test_probability = None if xt is None else np.zeros((len(xt), len(classes)))
    fold_index = np.full(len(y), -1, dtype=int)
    records, models = [], []
    for fold, (train, validation) in enumerate(make_folds(y, n_splits, seed)):
        model = fit_head(x[train], y[train], kind, inner_splits, seed, param_grid)
        prior = np.array([(y[train] == label).mean() for label in classes])
        selected = np.zeros(0 if xt is None else len(xt), dtype=bool)
        if pseudo_weight is not None:
            teachers = []
            for train_family, test_family in teacher_features.values():
                teacher = fit_head(np.asarray(train_family)[train], y[train],
                                   "lr", inner_splits, seed, param_grid)
                teachers.append(prior_adjust(_aligned_probability(
                    teacher, test_family, classes), prior, prior_tau))
            votes = np.stack([prob.argmax(1) for prob in teachers])
            mean_probability = np.mean(teachers, axis=0)
            selected = ((votes == votes[0]).all(axis=0)
                        & (mean_probability.max(axis=1) >= confidence)
                        & ~np.isin(test_ids, list(excluded_ids)))
            if selected.any():
                model = fit_pseudo_student(model, x[train], y[train], xt[selected],
                                           classes[mean_probability[selected].argmax(1)],
                                           pseudo_weight, kind)
        probability = prior_adjust(_aligned_probability(model, x[validation], classes), prior, prior_tau)
        oof[validation] = probability
        fold_index[validation] = fold
        if xt is not None:
            test_probability += prior_adjust(_aligned_probability(model, xt, classes), prior, prior_tau) / n_splits
        records.append({"fold": fold, "train_indices": train.tolist(),
                        "validation_indices": validation.tolist(),
                        "pseudo_count": int(selected.sum()),
                        "metrics": classification_metrics(y[validation], classes[probability.argmax(1)])})
        models.append(model)
    return {"classes": classes, "oof": oof, "test": test_probability,
            "fold_index": fold_index, "folds": records, "models": models,
            "metrics": classification_metrics(y, classes[oof.argmax(1)])}
