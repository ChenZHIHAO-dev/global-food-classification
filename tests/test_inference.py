from itertools import product
import numpy as np
import pandas as pd
import pytest
from foodclass.inference import bounded_assignment, validate_submission, write_submission


def test_assignment_matches_global_bruteforce():
    p = np.array([[0.7, 0.2, 0.1], [0.8, 0.15, 0.05],
                  [0.2, 0.6, 0.2], [0.2, 0.3, 0.5]])
    predicted = bounded_assignment(p, [1, 1, 1], [2, 2, 2])
    actual = -np.log(p[np.arange(4), predicted]).sum()
    costs = []
    for alternative in product(range(3), repeat=4):
        counts = np.bincount(alternative, minlength=3)
        if (counts >= 1).all() and (counts <= 2).all():
            costs.append(-np.log(p[np.arange(4), alternative]).sum())
    assert actual == pytest.approx(min(costs))


def test_infeasible_assignment_rejected():
    with pytest.raises(ValueError, match="Infeasible"):
        bounded_assignment(np.full((4, 3), 1/3), 2, 3)


def test_submission_uses_training_vocabulary_and_exact_order(tmp_path):
    ids = ["a", "b", "c"]
    frame = write_submission(tmp_path / "submission.csv", ids, ["x", "y", "x"],
                             ["x", "y"], expected_rows=3)
    assert pd.read_csv(tmp_path / "submission.csv").columns.tolist() == ["id", "label"]
    with pytest.raises(ValueError, match="illegal"):
        validate_submission(frame.assign(label=["x", "z", "x"]), ids, ["x", "y"], 3)
    with pytest.raises(ValueError, match="order"):
        validate_submission(frame.iloc[::-1], ids, ["x", "y"], 3)
    with pytest.raises(ValueError, match="608"):
        validate_submission(frame, ids, ["x", "y"])
