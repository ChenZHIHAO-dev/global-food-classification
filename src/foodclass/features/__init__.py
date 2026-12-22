"""Atomic, provenance-checked feature caching and resumable extraction."""
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def validate_features(ids, features, expected_ids=None):
    ids = np.asarray(ids).astype(str)
    features = np.asarray(features)
    if ids.ndim != 1 or len(set(ids)) != len(ids):
        raise ValueError("Feature IDs must be a unique one-dimensional array")
    if features.ndim != 2 or len(ids) != len(features) or features.shape[1] == 0:
        raise ValueError("Feature shape must be (number of IDs, positive dimension)")
    if features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError("Features must be finite float32")
    if expected_ids is not None and ids.tolist() != list(expected_ids):
        raise ValueError("Feature ID order mismatch")
    return ids, features


def _checked_classifier_probabilities(probability, count):
    from foodclass.evaluation import validate_probabilities
    probability = validate_probabilities(probability)
    if len(probability) != count:
        raise ValueError("Classifier probabilities do not match cache row count")
    return probability.astype(np.float32)


class FeatureStore:
    """Every write is an atomic complete prefix, allowing safe restart."""

    def __init__(self, path, ids, provenance):
        self.path = Path(path)
        self.ids = np.asarray(ids, dtype=str)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate requested IDs")
        self.provenance = json.dumps(provenance, ensure_ascii=False, sort_keys=True)

    def load(self, *, classifier=False):
        if not self.path.exists():
            return None
        with np.load(self.path, allow_pickle=False) as archive:
            if str(archive["provenance"].item()) != self.provenance:
                raise ValueError("Cache provenance mismatch")
            ids, features = validate_features(archive["ids"], archive["features"])
            if len(ids) > len(self.ids) or ids.tolist() != self.ids[:len(ids)].tolist():
                raise ValueError("Cache is not a matching ID prefix")
            if classifier:
                probability = _checked_classifier_probabilities(archive["probabilities"], len(ids))
                return features.copy(), probability.copy()
            return features.copy()

    def save(self, features, probabilities=None):
        ids, features = validate_features(self.ids[:len(features)], features)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("wb") as stream:
            fields = {}
            if probabilities is not None:
                fields["probabilities"] = _checked_classifier_probabilities(probabilities, len(ids))
            np.savez_compressed(stream, ids=ids, features=features, provenance=self.provenance, **fields)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)


def source_digest(root):
    digest = hashlib.sha256()
    for folder in ("src", "scripts", "tests"):
        for path in sorted((Path(root) / folder).rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def require_gate(config, receipt_path, config_fingerprint, root):
    from foodclass.config import require_full_authorization
    require_full_authorization(config)
    if not Path(receipt_path).is_file():
        raise RuntimeError("Missing validation receipt. Run tests and the configured 32-image benchmark first")
    receipt = json.loads(Path(receipt_path).read_text())
    if receipt.get("pytest_passed") is not True or receipt.get("mps_passed") is not True:
        raise RuntimeError("Unit tests and true MPS checks must pass before a full run")
    if receipt.get("benchmark_images") != 32 or receipt.get("config_fingerprint") != config_fingerprint:
        raise RuntimeError("A matching 32-image benchmark is required")
    if receipt.get("source_digest") != source_digest(root):
        raise RuntimeError("Code changed after validation. Repeat tests and dry-run")
    required_models = {model["key"] for model in config.get("models", [])}
    if not required_models.issubset(set(receipt.get("validated_models", []))):
        raise RuntimeError("Every selected model needs its own MPS 32-image benchmark")
    return receipt


def extract_split(adapter, dataset, store, batch_size=4, num_workers=0, limit=None,
                  checkpoint_every_batches=1, resume=True):
    """Adapter handles device/precision. Cache stores one normalized vector per image."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from foodclass.data import image_collate
    from foodclass.runtime import synchronize

    count = len(dataset) if limit is None else min(limit, len(dataset))
    classifier = adapter.metadata.get("classification_model", False)
    cached = store.load(classifier=classifier) if resume else None
    cached_probability = None
    if classifier and cached is not None:
        cached, cached_probability = cached
    completed = 0 if cached is None else len(cached)
    if completed > count:
        raise ValueError("Cache exceeds requested extraction limit")
    if checkpoint_every_batches < 1:
        raise ValueError("Checkpoint interval must be positive")
    chunks = [] if cached is None else [cached]
    probability_chunks = [] if cached_probability is None else [cached_probability]
    loader = DataLoader(Subset(dataset, range(completed, count)), batch_size=batch_size,
                        num_workers=num_workers, collate_fn=image_collate,
                        persistent_workers=num_workers > 0, shuffle=False)
    started = time.perf_counter()
    loading_seconds = forward_seconds = preprocessing_seconds = cache_seconds = 0.0
    tick = started
    for batch, (ids, views) in enumerate(loader, 1):
        loading_seconds += time.perf_counter() - tick
        synchronize(adapter.device)
        before = time.perf_counter()
        with torch.inference_mode():
            vectors = adapter.encode(views).float()
            if vectors.ndim != 2 or len(vectors) != len(ids) * 4:
                raise ValueError("Backbone must return one feature vector for each of four views")
            vectors = torch.nn.functional.normalize(vectors, dim=1)
            vectors = vectors.reshape(len(ids), 4, -1).mean(dim=1)
            vectors = torch.nn.functional.normalize(vectors, dim=1)
            array = vectors.cpu().numpy().astype(np.float32)
            if classifier:
                probability = adapter.last_probabilities.reshape(len(ids), 4, -1).mean(1)
                probability_chunks.append(probability.cpu().numpy())
        synchronize(adapter.device)
        encode_seconds = time.perf_counter() - before
        timings = getattr(adapter, "last_timings", {})
        forward_seconds += timings.get("forward_seconds", encode_seconds)
        preprocessing_seconds += timings.get("preprocess_seconds", 0.0)
        chunks.append(array)
        completed += len(ids)
        if batch % checkpoint_every_batches == 0 or completed == count:
            before = time.perf_counter()
            probabilities = np.concatenate(probability_chunks) if classifier else None
            store.save(np.concatenate(chunks), probabilities)
            cache_seconds += time.perf_counter() - before
            print(json.dumps({"completed": completed, "total": count}), flush=True)
        tick = time.perf_counter()
    if not chunks:
        raise ValueError("No images requested")
    features = np.concatenate(chunks)
    validate_features(store.ids[:count], features, store.ids[:count])
    seconds = time.perf_counter() - started
    processed = count - (0 if cached is None else len(cached))
    return features, {"images": count, "processed_images": processed, "cache_hit": processed == 0,
                      "device": str(adapter.device), "dtype": str(adapter.dtype),
                      "shape": list(features.shape), "finite": True,
                      "classifier_probability_shape": list(np.concatenate(probability_chunks).shape)
                      if classifier else None,
                      "seconds": seconds, "loading_seconds": loading_seconds,
                      "preprocess_seconds": preprocessing_seconds, "forward_seconds": forward_seconds,
                      "cache_seconds": cache_seconds,
                      "milliseconds_per_image_batch": seconds * 1000 / max(1, (processed + batch_size - 1) // batch_size),
                      "data_loading_fraction": (loading_seconds + preprocessing_seconds) / seconds if seconds else 0,
                      "cpu_preprocessing_bottleneck": loading_seconds + preprocessing_seconds > forward_seconds,
                      "images_per_second": processed / seconds if processed else None,
                      "eta_1520_four_views_seconds": seconds / processed * 1520 if processed else None}
