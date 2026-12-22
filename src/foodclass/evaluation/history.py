"""Necessary full-score constraints under equally weighted test scoring."""
import numpy as np
from foodclass.data import validate_ids


def _labels(frame, expected_ids):
    if frame.columns.tolist() != ["id", "label"]:
        raise ValueError("History requires columns id,label")
    validate_ids(frame, expected_ids)
    if frame.label.isna().any():
        raise ValueError("Missing history labels")
    return frame.label.to_numpy()


def score_errors(score, count, decimals=5, *, display="rounded"):
    """Decode a displayed accuracy only when it identifies one error count."""
    if not np.isfinite(score) or not 0 <= score <= 1 or count < 1:
        raise ValueError("Invalid score or sample count")
    unit = 10 ** (-decimals)
    if display == "rounded":
        lower, upper = score - unit / 2, score + unit / 2
    elif display == "truncated":
        lower, upper = score, score + unit
    else:
        raise ValueError(f"Unknown score display convention: {display}")
    possibilities = [error for error in range(count + 1)
                     if lower - 1e-12 <= 1 - error / count < upper - 1e-12]
    if len(possibilities) != 1:
        raise ValueError(f"Score {score} does not identify one error count for {count} rows ({display})")
    return possibilities[0]


def check_history_feasibility(candidate, histories, expected_ids):
    """histories maps names to {frame, errors}. Never prove correctness."""
    ids = list(expected_ids)
    predicted = _labels(candidate, ids)
    if not histories:
        raise ValueError("At least one historical submission is required")
    checks, labels = {}, {}
    for name, item in histories.items():
        labels[name] = _labels(item["frame"], ids)
        errors = item["errors"]
        if not isinstance(errors, (int, np.integer)) or not 0 <= errors <= len(ids):
            raise ValueError("Invalid historical integer error count")
        distance = int(np.sum(predicted != labels[name]))
        checks[name] = {"distance": distance, "errors": int(errors),
                        "necessary_condition": distance == errors}
    pairs = {}
    names = list(histories)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            distance = int(np.sum(labels[left] != labels[right]))
            a, b = histories[left]["errors"], histories[right]["errors"]
            pairs[f"{left}__{right}"] = {"distance": distance,
                "lower": abs(a - b), "upper": min(len(ids), a + b),
                "consistent": abs(a - b) <= distance <= a + b}
    return {"possible_perfect": all(c["necessary_condition"] for c in checks.values())
            and all(c["consistent"] for c in pairs.values()),
            "against_history": checks, "pairwise_history": pairs,
            "assumption": "All supplied test IDs are equally scored. Passing is necessary only."}
