"""Metrics, explicit prior adjustment, and exploratory probability fusion."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score


def classification_metrics(labels, predictions):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if labels.ndim != 1 or labels.shape != predictions.shape or not len(labels):
        raise ValueError("Expected nonempty aligned label vectors")
    return {"micro_accuracy": float(accuracy_score(labels, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predictions))}


def validate_probabilities(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or not len(p) or p.shape[1] < 2 or not np.isfinite(p).all():
        raise ValueError("Probabilities must be a finite nonempty matrix")
    if (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Probabilities must be nonnegative and sum to one")
    return p


def prior_adjust(probabilities, prior, tau=1.0):
    p = validate_probabilities(probabilities)
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (p.shape[1],) or not np.isfinite(prior).all() or (prior <= 0).any():
        raise ValueError("Prior must contain positive finite class frequencies")
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("Prior strength must be finite and nonnegative")
    scores = np.log(np.clip(p, 1e-15, 1)) - tau * np.log(prior / prior.sum())
    scores -= scores.max(axis=1, keepdims=True)
    adjusted = np.exp(scores)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def greedy_fusion(anchor, candidates, labels, classes, weights=(0.1, 0.2, 0.3)):
    """Explore OOF blends. The returned score includes selection bias."""
    current = validate_probabilities(anchor).copy()
    classes = np.asarray(classes)
    current_metrics = classification_metrics(labels, classes[current.argmax(1)])
    remaining = dict(candidates)
    selected = []
    while remaining:
        winner = None
        for name, candidate in remaining.items():
            candidate = validate_probabilities(candidate)
            if candidate.shape != current.shape:
                raise ValueError("Fusion matrices must have identical shapes")
            for weight in weights:
                if not 0 < weight <= 1:
                    raise ValueError("Fusion weights must be within (0, 1]")
                blended = (1 - weight) * current + weight * candidate
                score = classification_metrics(labels, classes[blended.argmax(1)])
                if all(score[key] > current_metrics[key] for key in current_metrics):
                    ranking = (score["micro_accuracy"], score["balanced_accuracy"])
                    if winner is None or ranking > winner[0]:
                        winner = (ranking, name, weight, blended, score)
        if winner is None:
            break
        _, name, weight, current, current_metrics = winner
        selected.append({"family": name, "weight": weight, "metrics": current_metrics})
        del remaining[name]
    return {"probabilities": current, "metrics": current_metrics, "selected": selected,
            "exploratory": True, "selection_scope": "Weights selected and scored on identical OOF labels"}
