"""Probability-producing CPU heads with training-only parameter selection."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def make_head(kind="lr", seed=42, inner_splits=3):
    """Return an estimator and its parameter grid. Scaling lives inside CV."""
    if seed != 42:
        raise ValueError("This project requires seed=42")
    split = StratifiedKFold(inner_splits, shuffle=True, random_state=seed)
    if kind == "lr":
        head = Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(
            max_iter=1000, random_state=seed))])
        return head, {"classifier__C": [0.1, 1.0, 10.0],
                      "classifier__class_weight": [None, "balanced"]}
    if kind in ("ridge", "svm"):
        classifier = RidgeClassifier() if kind == "ridge" else LinearSVC(random_state=seed)
        pipeline = Pipeline([("scale", StandardScaler()), ("classifier", classifier)])
        head = CalibratedClassifierCV(pipeline, method="sigmoid", cv=split)
        parameter = "alpha" if kind == "ridge" else "C"
        return head, {f"estimator__classifier__{parameter}": [0.1, 1.0, 10.0]}
    if kind == "knn":
        head = Pipeline([("scale", StandardScaler()), ("classifier", KNeighborsClassifier(
            weights="distance", metric="euclidean"))])
        return head, {"classifier__n_neighbors": [1, 3, 5]}
    raise ValueError(f"Unsupported head {kind!r}")


def fit_head(features, labels, kind="lr", inner_splits=3, seed=42, param_grid=None):
    """Select hyperparameters exclusively within the supplied training rows."""
    features, labels = np.asarray(features), np.asarray(labels)
    if features.ndim != 2 or len(features) != len(labels) or not np.isfinite(features).all():
        raise ValueError("Expected finite 2D features aligned to labels")
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or counts.min() < inner_splits:
        raise ValueError("Insufficient class examples for nested head selection")
    if kind in ("ridge", "svm"):
        for train, _ in StratifiedKFold(inner_splits, shuffle=True,
                                        random_state=seed).split(features, labels):
            if np.unique(labels[train], return_counts=True)[1].min() < inner_splits:
                raise ValueError("Insufficient class examples for nested probability calibration")
    estimator, default_grid = make_head(kind, seed, inner_splits)
    search = GridSearchCV(estimator, default_grid if param_grid is None else param_grid,
                          scoring="balanced_accuracy", cv=StratifiedKFold(
                              inner_splits, shuffle=True, random_state=seed),
                          n_jobs=1, refit=True, error_score="raise")
    search.fit(features, labels)
    return search


def fit_pseudo_student(teacher, features, labels, pseudo_features, pseudo_labels,
                       weight, kind="lr"):
    """Reuse training-only selected parameters for a weighted LR student."""
    from sklearn.base import clone
    if kind != "lr":
        raise ValueError("Weighted pseudo-label students currently support LR")
    if weight not in (0.5, 1.0):
        raise ValueError("Pseudo-label weight must be 0.5 or 1.0")
    student = clone(teacher.best_estimator_)
    # Scaling is anchored exclusively to genuine training rows. Fit the
    # classifier on that representation plus selected unlabeled test rows.
    scale = student.named_steps["scale"]
    classifier = student.named_steps["classifier"]
    scale.fit(features)
    x = np.concatenate([scale.transform(features), scale.transform(pseudo_features)])
    y = np.concatenate([labels, pseudo_labels])
    weights = np.concatenate([np.ones(len(labels)), np.full(len(pseudo_labels), weight)])
    classifier.fit(x, y, sample_weight=weights)
    return student
