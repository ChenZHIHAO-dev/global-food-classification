"""Fold-local calibration and incremental fusion for cached visual features."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from foodclass.data import make_folds
from foodclass.evaluation import classification_metrics, greedy_fusion, prior_adjust


@dataclass
class FoldScores:
    inner: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def class_prior(labels, classes):
    return np.bincount(labels, minlength=classes) / len(labels)


def unit_vectors(features):
    return features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-10)


def fit_logits(features, labels, queries, kind, regularization, weighting, seed):
    if kind == "cosine":
        centers = unit_vectors(np.stack([features[labels == k].mean(0) for k in np.unique(labels)]))
        return unit_vectors(queries) @ centers.T

    if kind == "lr":
        classifier = LogisticRegression(C=regularization, class_weight=weighting, max_iter=1000,
                                        random_state=seed)
    elif kind == "ridge":
        classifier = RidgeClassifier(alpha=regularization, class_weight=weighting)
    else:
        raise ValueError(f"Unknown head {kind}")
    model = make_pipeline(StandardScaler(), classifier).fit(features, labels)
    return model.decision_function(queries)


def select_temperature(logits, labels):
    def loss(log_scale):
        log_probability = log_softmax(np.exp(log_scale) * logits, axis=1)
        return -log_probability[np.arange(len(labels)), labels].mean()

    result = minimize_scalar(loss, bounds=(-3, 5), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature fitting failed")
    return float(np.exp(result.x)), float(result.fun)


def evaluate_heads(x, y, queries, grid, *, seed, inner_splits, prior_tau):
    """Select and calibrate heads with labels and logits from outer training only."""
    splits = make_folds(y, inner_splits, seed)
    classes = len(np.unique(y))
    prior = class_prior(y, classes)
    candidates, records = {}, {}
    for kind, options in grid.items():
        ranked = []
        for regularization in options["regularization"]:
            for weighting in options["class_weight"]:
                logits = np.empty((len(y), classes))
                for fit, holdout in splits:
                    logits[holdout] = fit_logits(x[fit], y[fit], x[holdout], kind,
                                                 regularization, weighting, seed)
                scale, nll = select_temperature(logits, y)
                p = prior_adjust(softmax(scale * logits, axis=1), prior, prior_tau)
                metrics = classification_metrics(y, p.argmax(1))
                ranking = (metrics["balanced_accuracy"], metrics["micro_accuracy"], -nll)
                ranked.append((ranking, regularization, weighting, scale, p, metrics))
        _, regularization, weighting, scale, p, metrics = max(ranked, key=lambda row: row[0])
        external = softmax(scale * fit_logits(x, y, queries, kind, regularization, weighting, seed), axis=1)
        candidates[kind] = (p, prior_adjust(external, prior, prior_tau))
        records[kind] = {"regularization": regularization, "class_weight": weighting,
                         "inverse_temperature": scale, "inner_metrics": metrics}
    return candidates, records


def fit_anchor(kernel, labels, train, query, seed):
    classifier = SVC(C=1., probability=True, kernel="precomputed", random_state=seed)
    classifier.fit(kernel[np.ix_(train, train)], labels[train])
    return classifier.predict_proba(kernel[np.ix_(query, train)])


def anchor_fold(kernel, labels, train, validation, test, inner_splits, seed):
    """Recreate Round 8 and obtain clean inner probabilities for fusion weight fitting."""
    inner = np.empty((len(train), len(np.unique(labels))))
    for fit, holdout in make_folds(labels[train], inner_splits, seed):
        inner[holdout] = fit_anchor(kernel, labels, train[fit], train[holdout], seed)
    external = fit_anchor(kernel, labels, train, np.r_[validation, test], seed)
    return FoldScores(inner, external[:len(validation)], external[len(validation):])


def choose_fusion(anchor, family_scores, labels, weights):
    choice = greedy_fusion(anchor.inner, {key: value.inner for key, value in family_scores.items()},
                           labels, np.unique(labels), weights)
    validation, test = anchor.validation.copy(), anchor.test.copy()
    for item in choice["selected"]:
        scores, weight = family_scores[item["family"]], item["weight"]
        validation = (1 - weight) * validation + weight * scores.validation
        test = (1 - weight) * test + weight * scores.test
    return (validation, test), choice["selected"]
