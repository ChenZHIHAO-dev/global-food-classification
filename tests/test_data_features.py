import io
from zipfile import ZipFile
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from foodclass.config import ROOT, fingerprint
from foodclass.data import four_views, load_tables, validate_ids
from foodclass.features import FeatureStore, require_gate, validate_features


def test_project_root():
    assert (ROOT / "pyproject.toml").is_file()


def test_four_views_preserve_aspect():
    views = four_views(Image.new("RGB", (400, 200)))
    assert len(views) == 4
    assert [view.size for view in views] == [(400, 200), (400, 200), (340, 170), (340, 170)]


def test_schema_and_id_order(tmp_path):
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as stream:
        stream.writestr("train.csv", "id,label\na.jpg,burger\nb.jpg,tacos\n")
        stream.writestr("test.csv", "id\nc.jpg\nd.jpg\n")
        stream.writestr("submission_example.csv", "id,label\nc.jpg,placeholder\nd.jpg,placeholder\n")
    train, test, template = load_tables(archive)
    assert train.label.tolist() == ["burger", "tacos"]
    assert test.id.tolist() == template.id.tolist()
    with pytest.raises(ValueError, match="order"):
        validate_ids(test.iloc[::-1], test.id)
    with pytest.raises(ValueError, match="duplicate"):
        validate_ids(pd.DataFrame({"id": ["a", "a"]}))


def test_cache_resume_and_provenance(tmp_path):
    path = tmp_path / "features.npz"
    store = FeatureStore(path, ["a", "b", "c"], {"model": "pretrained"})
    assert store.load() is None
    store.save(np.ones((2, 4), dtype=np.float32))
    assert store.load().shape == (2, 4)
    store.save(np.ones((3, 4), dtype=np.float32))
    assert store.load().shape == (3, 4)
    with pytest.raises(ValueError, match="provenance"):
        FeatureStore(path, ["a", "b", "c"], {"model": "other"}).load()
    with pytest.raises(ValueError, match="prefix"):
        FeatureStore(path, ["c", "b", "a"], {"model": "pretrained"}).load()


def test_nonfinite_and_wrong_shape_rejected():
    with pytest.raises(ValueError):
        validate_features(["a"], np.array([[np.nan]], dtype=np.float32))
    with pytest.raises(ValueError):
        validate_features(["a", "b"], np.ones((1, 2), dtype=np.float32))


def test_full_run_closed_by_default(tmp_path):
    with pytest.raises(RuntimeError, match="confirmation"):
        require_gate({"full_run_authorized": False}, tmp_path / "gate.json", "abc", ROOT)


def test_authorization_does_not_change_experiment_fingerprint():
    assert fingerprint({"full_run_authorized": False, "seed": 42}) == fingerprint({"full_run_authorized": True, "seed": 42})
