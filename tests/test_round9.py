import numpy as np
import pytest

from foodclass.data import make_folds
from foodclass.features import FeatureStore
from foodclass.training.fusion import FoldScores, anchor_fold, choose_fusion, evaluate_heads


def test_classifier_cache_resumes_with_aligned_probabilities(tmp_path):
    store = FeatureStore(tmp_path / "food.npz", ["a", "b", "c"], {"model": "food101"})
    features = np.arange(6, dtype=np.float32).reshape(2, 3)
    probability = np.array([[.2, .8], [.75, .25]], dtype=np.float32)
    store.save(features, probability)

    cached_features, cached_probability = store.load(classifier=True)
    np.testing.assert_array_equal(cached_features, features)
    np.testing.assert_allclose(cached_probability, probability)
    with pytest.raises(ValueError, match="row count"):
        store.save(features, probability[:1])
    np.testing.assert_array_equal(store.load(), features)


def test_outer_holdout_labels_do_not_change_nested_fusion():
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(3), 24)
    x = rng.normal(size=(78, 8))
    train, validation = make_folds(labels)[0]
    test = np.arange(len(labels), len(x))
    kernel = x @ x[:len(labels)].T
    grid = {"cosine": {"regularization": [1], "class_weight": [None]}}

    def evaluate(y):
        anchor = anchor_fold(kernel, y, train, validation, test, inner_splits=3, seed=42)
        candidates, _ = evaluate_heads(x[train], y[train], x[np.r_[validation, test]], grid,
                                       seed=42, inner_splits=3, prior_tau=1.)
        inner, predictions = candidates["cosine"]
        scores = FoldScores(inner, predictions[:len(validation)], predictions[len(validation):])
        return choose_fusion(anchor, {"cosine": scores}, y[train], [.2, .4])

    changed = labels.copy()
    changed[validation] = (changed[validation] + 1) % 3
    outputs, choices = evaluate(labels)
    alternate, alternate_choices = evaluate(changed)
    for left, right in zip(outputs, alternate):
        np.testing.assert_array_equal(left, right)
    assert choices == alternate_choices
