import numpy as np
import pytest
from sklearn.datasets import make_blobs
from foodclass.training import cross_validate, fit_head
from foodclass.evaluation import greedy_fusion, prior_adjust
from foodclass.evaluation.history import check_history_feasibility, score_errors
import pandas as pd


def small_data():
    return make_blobs(n_samples=60, n_features=4, centers=3, cluster_std=0.5, random_state=42)


@pytest.mark.parametrize("kind", ["lr", "ridge", "svm", "knn"])
def test_heads_use_nested_training_and_produce_probabilities(kind):
    x, y = small_data()
    model = fit_head(x, y, kind=kind, inner_splits=2, param_grid={})
    p = model.predict_proba(x[:4])
    assert p.shape == (4, 3)
    np.testing.assert_allclose(p.sum(axis=1), 1)


def test_fold_scaler_uses_only_training_rows():
    x, y = small_data()
    x[-1] += 1000
    result = cross_validate(x, y, x[:3], inner_splits=2, param_grid={})
    seen = []
    for record, model in zip(result["folds"], result["models"]):
        train, val = record["train_indices"], record["validation_indices"]
        assert set(train).isdisjoint(val)
        np.testing.assert_allclose(model.best_estimator_.named_steps["scale"].mean_, x[train].mean(0))
        seen.extend(val)
    assert sorted(seen) == list(range(len(y)))
    assert result["oof"].shape == (60, 3)
    assert result["test"].shape == (3, 3)


def test_pseudo_teachers_fit_only_outer_training_rows(monkeypatch):
    import foodclass.training.validation as module
    from foodclass.data import make_folds
    x, y = small_data()
    families = {f"family{i}": (x + i, x[:2] + i) for i in range(4)}
    calls = []
    original = module.fit_head
    def spy(features, labels, *args, **kwargs):
        calls.append((np.array(features), np.array(labels)))
        return original(features, labels, *args, **kwargs)
    monkeypatch.setattr(module, "fit_head", spy)
    result = cross_validate(x, y, x[:2], inner_splits=2, param_grid={},
        pseudo_weight=0.5, teacher_features=families, test_ids=["a", "b"],
        excluded_ids=["a", "b"])
    for fold, (train, _) in enumerate(make_folds(y)):
        np.testing.assert_array_equal(calls[fold * 5][0], x[train])
        for family in range(4):
            np.testing.assert_array_equal(calls[fold * 5 + family + 1][0], x[train] + family)
            np.testing.assert_array_equal(calls[fold * 5 + family + 1][1], y[train])
    assert all(fold["pseudo_count"] == 0 for fold in result["folds"])


def test_pseudo_student_keeps_real_train_scaler():
    from foodclass.training.heads import fit_pseudo_student
    x, y = small_data()
    teacher = fit_head(x, y, inner_splits=2, param_grid={})
    student = fit_pseudo_student(teacher, x, y, np.ones((2, 4)) * 1000, np.array([0, 1]), 0.5)
    np.testing.assert_allclose(student.named_steps["scale"].mean_, x.mean(0))


def test_prior_and_exploratory_fusion():
    p = np.array([[0.6, 0.4], [0.4, 0.6]])
    adjusted = prior_adjust(p, [0.8, 0.2])
    assert adjusted[0, 1] > p[0, 1]
    result = greedy_fusion(p, {"other": p[:, ::-1]}, [0, 1], [0, 1])
    assert result["exploratory"]
    assert result["selected"] == []


def test_history_checks_exact_order_and_score_rounding():
    frame = pd.DataFrame({"id": ["a", "b", "c"], "label": ["x", "x", "y"]})
    other = frame.copy()
    other.loc[0, "label"] = "y"
    report = check_history_feasibility(frame, {"old": {"frame": other, "errors": 1}}, frame.id)
    assert report["possible_perfect"]
    with pytest.raises(ValueError, match="order"):
        check_history_feasibility(frame.iloc[::-1], {}, frame.id)
    assert score_errors(0.99671, 608) == 2
    with pytest.raises(ValueError, match="0.97532"):
        score_errors(0.97532, 608)
    assert score_errors(0.97532, 608, display="truncated") == 15


def test_cli_dry_run_and_full_authorization_gate(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    config = tmp_path / "tiny.yaml"
    config.write_text("seed: 42\nfull_run_authorized: false\n", encoding="utf-8")
    for script in ("train_eval.py", "predict.py"):
        result = subprocess.run([sys.executable, str(root / "scripts" / script),
                                 "--config", str(config), "--dry-run"],
                                text=True, capture_output=True, env=os.environ.copy())
        assert result.returncode == 0, result.stderr
        assert "device" in result.stdout and "cache" in result.stdout
    result = subprocess.run([sys.executable, str(root / "scripts/train_eval.py"),
                             "--config", str(config)], text=True, capture_output=True)
    assert result.returncode != 0
    assert "full_run_authorized" in result.stderr
