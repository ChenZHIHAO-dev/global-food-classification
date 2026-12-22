"""Globally optimal count-constrained assignment and strict submissions."""
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import eye, kron, vstack
from foodclass.data import validate_ids
from foodclass.evaluation import validate_probabilities


def bounded_assignment(probabilities, lower, upper):
    """Globally minimize negative log probability with per-class bounds."""
    p = validate_probabilities(probabilities)
    n, classes = p.shape
    lower = np.broadcast_to(np.asarray(lower, dtype=float), (classes,))
    upper = np.broadcast_to(np.asarray(upper, dtype=float), (classes,))
    if (not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or (lower != np.floor(lower)).any() or (upper != np.floor(upper)).any()
            or (lower < 0).any() or (lower > upper).any()
            or lower.sum() > n or upper.sum() < n):
        raise ValueError("Infeasible integer class count bounds")
    rows = kron(eye(n, format="csr"), np.ones((1, classes)), format="csr")
    columns = kron(np.ones((1, n)), eye(classes, format="csr"), format="csr")
    constraint = LinearConstraint(vstack([rows, columns]),
                                  np.concatenate([np.ones(n), lower]),
                                  np.concatenate([np.ones(n), upper]))
    result = milp(-np.log(np.clip(p, 1e-15, 1)).ravel(),
                  integrality=np.ones(n * classes), bounds=Bounds(0, 1),
                  constraints=constraint, options={"mip_rel_gap": 0.0})
    if not result.success:
        raise RuntimeError(f"Optimal assignment failed: {result.message}")
    assignment = result.x.reshape(n, classes)
    if not np.allclose(assignment, assignment.round(), atol=1e-6):
        raise RuntimeError("Solver returned a fractional assignment")
    predicted = assignment.argmax(1)
    counts = np.bincount(predicted, minlength=classes)
    if not ((counts >= lower).all() and (counts <= upper).all()):
        raise RuntimeError("Assignment violates count bounds")
    return predicted


def postprocess(probabilities, strategy="argmax"):
    p = validate_probabilities(probabilities)
    if strategy == "argmax":
        return p.argmax(1)
    if strategy == "soft":
        return bounded_assignment(p, 59, 62)
    if strategy == "hard":
        # With 608 rows and ten classes these bounds imply eight 61s and two 60s.
        return bounded_assignment(p, 60, 61)
    raise ValueError(f"Unknown strategy {strategy!r}")


def validate_submission(frame, test_ids, classes, expected_rows=608):
    if frame.columns.tolist() != ["id", "label"]:
        raise ValueError("Submission columns must be id,label")
    if len(frame) != expected_rows or len(test_ids) != expected_rows:
        raise ValueError(f"Submission requires exactly {expected_rows} rows")
    validate_ids(frame, test_ids)
    if frame.label.isna().any() or not frame.label.isin(list(classes)).all():
        raise ValueError("Submission contains missing or illegal labels")


def write_submission(path, test_ids, predictions, classes, expected_rows=608):
    frame = pd.DataFrame({"id": list(test_ids), "label": list(predictions)})
    validate_submission(frame, test_ids, classes, expected_rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return frame
