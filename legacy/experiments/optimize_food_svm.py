"""Compare multiview DINOv2 and optional CLIP features using training-only CV."""

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from transformers import AutoImageProcessor, AutoModel

from train_dinov2_svm import (
    MODEL_ID, MODEL_REVISION, PADDING_COLOR, ROOT, SEED, choose_device, model_source, read_csv,
)


VIEWS = [(224, "pad", False), (224, "stretch", True), (336, "pad", False)]
CLIP_SHA256 = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
CLIP_LARGE_SHA256 = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
CLIP_DESCRIPTIONS = {
    "burger": ["a hamburger", "a cheeseburger in a bun"],
    "churros": ["churros", "Spanish fried dough sticks dusted with sugar"],
    "crepes": ["French crepes", "thin folded sweet or savory pancakes"],
    "falafel": ["falafel", "fried chickpea patties or falafel balls"],
    "hot_dog": ["a hot dog", "a grilled sausage in a long bread bun"],
    "pad_thai": ["pad thai", "Thai stir-fried rice noodles"],
    "pani_puri": ["pani puri or golgappa", "hollow crispy Indian street food spheres"],
    "pretzel": ["a pretzel", "knotted or twisted salty baked bread"],
    "shawarma": ["shawarma", "Middle Eastern thinly sliced grilled meat in a wrap or on a plate"],
    "tacos": ["Mexican tacos", "folded tortillas with meat, vegetables or other fillings"],
}
CLIP_TEMPLATES = ["a photo of {}.", "a close-up photo of {}.", "a delicious serving of {}."]


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def get_image(archive, split, image_id):
    with Image.open(io.BytesIO(archive.read(f"{split}_images/{image_id}"))) as image:
        return image.convert("RGB")


def prepare_dino(image, size, method, flip):
    grid = size // 14
    if method == "pad":
        mask = ImageOps.pad(Image.new("L", image.size, 255), (size, size), color=0)
        image = ImageOps.pad(
            image, (size, size), method=Image.Resampling.BICUBIC, color=PADDING_COLOR
        )
        mask = np.asarray(mask.resize((grid, grid), Image.Resampling.BOX), dtype=np.float32) / 255
    else:
        image = image.resize((size, size), Image.Resampling.BICUBIC)
        mask = np.ones((grid, grid), dtype=np.float32)
    if flip:
        image = ImageOps.mirror(image)
        mask = mask[:, ::-1].copy()
    return image, mask.reshape(-1)


def cache_path(cache_dir, name, key):
    return cache_dir / f"{name}_{key}.npz"


def save_cache(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temp.replace(path)


def dino_features(archive, split, ids, cache_dir, data_key, get_model):
    view_cls, view_patches, view_layers = [], [], []
    for size, method, flip in VIEWS:
        name = f"dino_{split}_{size}_{method}_flip{int(flip)}"
        path = cache_path(cache_dir, name, data_key)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved["ids"], ids):
                    raise ValueError(f"Feature ID mismatch in {path}")
                view_cls.append(saved["cls"])
                view_patches.append(saved["patch"])
                view_layers.append(saved["layers"])
            print(f"Loaded {name}", flush=True)
            continue

        processor, model, device = get_model()
        cls_parts, patch_parts, layer_parts = [], [], []
        batch_size = 16 if size == 224 else 8
        start = time.monotonic()
        for offset in range(0, len(ids), batch_size):
            batch = ids[offset : offset + batch_size]
            prepared = [prepare_dino(get_image(archive, split, item), size, method, flip) for item in batch]
            images, masks = zip(*prepared)
            pixel_values = processor(
                images=list(images), do_resize=False, do_center_crop=False, return_tensors="pt"
            ).pixel_values.to(device)
            mask = torch.from_numpy(np.stack(masks)).to(device)
            with torch.inference_mode():
                output = model(pixel_values=pixel_values, output_hidden_states=True)
                cls = output.last_hidden_state[:, 0]
                patches = output.last_hidden_state[:, 1:]
                patch_mean = (patches * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
                layers = torch.cat(
                    [torch.nn.functional.normalize(layer[:, 0], dim=-1) for layer in output.hidden_states[-4:-1]],
                    dim=-1,
                )
                cls_parts.append(cls.cpu().numpy())
                patch_parts.append(patch_mean.cpu().numpy())
                layer_parts.append(layers.cpu().numpy())
            done = min(offset + batch_size, len(ids))
            if offset == 0 or done % 160 == 0 or done == len(ids):
                print(f"{name}: {done}/{len(ids)} ({time.monotonic() - start:.1f}s)", flush=True)
        cls = np.concatenate(cls_parts)
        patch = np.concatenate(patch_parts)
        layers = np.concatenate(layer_parts)
        save_cache(path, ids=ids, cls=cls, patch=patch, layers=layers)
        view_cls.append(cls)
        view_patches.append(patch)
        view_layers.append(layers)

    return {
        "cls": unit(np.mean([unit(x) for x in view_cls], axis=0)),
        "patch": unit(np.mean([unit(x) for x in view_patches], axis=0)),
        "layers": unit(np.mean([unit(x) for x in view_layers], axis=0)),
    }


def clip_features(archive, split, ids, classes, cache_dir, data_key, get_model, size=224):
    path = cache_path(cache_dir, f"clip_{split}", data_key)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(ids, saved["ids"]):
                raise ValueError(f"Feature ID mismatch in {path}")
            return saved["image"], saved["similarity"]

    import clip

    model, preprocess, device = get_model()
    text_vectors = []
    with torch.inference_mode():
        for label in classes:
            prompts = [template.format(description) for description in CLIP_DESCRIPTIONS[label] for template in CLIP_TEMPLATES]
            text = model.encode_text(clip.tokenize(prompts).to(device)).float()
            text = torch.nn.functional.normalize(text, dim=-1).mean(dim=0)
            text_vectors.append(torch.nn.functional.normalize(text, dim=0))
    text_features = torch.stack(text_vectors)
    image_parts, similarity_parts = [], []
    start = time.monotonic()
    batch_size = 16 if size == 224 else 8
    for offset in range(0, len(ids), batch_size):
        items = ids[offset : offset + batch_size]
        images = [get_image(archive, split, image_id) for image_id in items]
        views = [
            torch.stack([preprocess(image) for image in images]).to(device),
            torch.stack([preprocess(ImageOps.pad(image, (size, size), color=PADDING_COLOR)) for image in images]).to(device),
        ]
        with torch.inference_mode():
            encoded = [torch.nn.functional.normalize(model.encode_image(view).float(), dim=-1) for view in views]
            image_features = torch.nn.functional.normalize(torch.stack(encoded).mean(dim=0), dim=-1)
            similarity = image_features @ text_features.T
            image_parts.append(image_features.cpu().numpy())
            similarity_parts.append(similarity.cpu().numpy())
        done = min(offset + batch_size, len(ids))
        if offset == 0 or done % 160 == 0 or done == len(ids):
            print(f"CLIP {size} {split}: {done}/{len(ids)} ({time.monotonic() - start:.1f}s)", flush=True)
    image_features, similarity = np.concatenate(image_parts), np.concatenate(similarity_parts)
    if not np.isfinite(image_features).all() or not np.isfinite(similarity).all():
        raise ValueError("Nonfinite CLIP features")
    save_cache(path, ids=ids, image=image_features, similarity=similarity)
    return image_features, similarity


def similarities(train, test):
    train, test = unit(train), unit(test)
    return train @ train.T, test @ train.T


def combine(components, weights):
    return tuple(sum(weight * component[index] for component, weight in zip(components, weights)) for index in range(2))


def to_kernel(similarity, gamma):
    if gamma is None:
        return np.ascontiguousarray(similarity, dtype=np.float64)
    return np.ascontiguousarray(np.exp(-gamma * np.maximum(2 - 2 * similarity, 0)), dtype=np.float64)


def make_model(c):
    return SVC(C=c, kernel="precomputed", break_ties=True, cache_size=200)


def select_parameters(kernels, y, indices, splits):
    best_score, best = -1.0, None
    for gamma, kernel in kernels.items():
        candidates = [0.1, 1.0, 10.0, 100.0] if gamma is None else [1.0, 10.0, 100.0]
        for c in candidates:
            correct = 0
            for train, val in splits.split(indices, y[indices]):
                train_idx, val_idx = indices[train], indices[val]
                model = make_model(c)
                model.fit(kernel[np.ix_(train_idx, train_idx)], y[train_idx])
                predicted = model.predict(kernel[np.ix_(val_idx, train_idx)])
                correct += np.sum(predicted == y[val_idx])
            score = correct / len(indices)
            if score > best_score:
                best_score, best = score, (gamma, c)
    return best


def evaluate_family(name, similarity, y):
    train_sim, test_sim = similarity
    gammas = [None, 0.1, 0.5, 2.0]
    kernels = {gamma: to_kernel(train_sim, gamma) for gamma in gammas}
    oof = np.empty_like(y)
    fold_accuracies = []
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for train_idx, val_idx in outer.split(train_sim, y):
        gamma, c = select_parameters(kernels, y, train_idx, inner)
        kernel = kernels[gamma]
        model = make_model(c)
        model.fit(kernel[np.ix_(train_idx, train_idx)], y[train_idx])
        pred = model.predict(kernel[np.ix_(val_idx, train_idx)])
        oof[val_idx] = pred
        fold_accuracies.append(float(accuracy_score(y[val_idx], pred)))
    gamma, c = select_parameters(kernels, y, np.arange(len(y)), outer)
    model = make_model(c)
    model.fit(kernels[gamma], y)
    predictions = model.predict(to_kernel(test_sim, gamma))
    accuracy = float(accuracy_score(y, oof))
    print(f"{name}: {accuracy:.4%}, C={c}, gamma={gamma}", flush=True)
    return {
        "accuracy": accuracy,
        "correct": int(np.sum(y == oof)),
        "fold_accuracies": fold_accuracies,
        "params": {"C": c, "kernel": "linear" if gamma is None else "rbf", "gamma": gamma},
    }, oof, predictions


def evaluate_text_affinity(name, similarity, text_train, text_test, y, classes):
    """Combine CLIP text similarities with class evidence from labeled neighbors."""
    train_sim, test_sim = similarity
    targets = (y[:, None] == np.array(classes)[None, :]).astype(np.float32)
    betas = [1.0, 5.0, 10.0, 20.0]
    alphas = [0.0, 0.1, 1.0, 5.0, 20.0, 50.0, 100.0]
    affinities = {beta: np.exp(-beta * np.maximum(1 - train_sim, 0)) for beta in betas}
    classes = np.array(classes)

    def predict_from(affinity, text_logits, references, alpha):
        counts = references.sum(axis=0)
        class_evidence = affinity @ references
        class_evidence *= counts.mean() / counts
        scores = 100 * text_logits + alpha * class_evidence
        return classes[scores.argmax(axis=1)]

    def select(indices, cv):
        best_score, best = -1.0, None
        splits = [(indices[train], indices[val]) for train, val in cv.split(indices, y[indices])]
        for beta in betas:
            kernel = affinities[beta]
            for alpha in alphas:
                correct = 0
                for train, val in splits:
                    pred = predict_from(kernel[np.ix_(val, train)], text_train[val], targets[train], alpha)
                    correct += np.sum(pred == y[val])
                if correct > best_score:
                    best_score, best = correct, (beta, alpha)
        return best

    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof = np.empty_like(y)
    fold_accuracies = []
    for train, val in outer.split(train_sim, y):
        beta, alpha = select(train, inner)
        pred = predict_from(affinities[beta][np.ix_(val, train)], text_train[val], targets[train], alpha)
        oof[val] = pred
        fold_accuracies.append(float(accuracy_score(y[val], pred)))
    beta, alpha = select(np.arange(len(y)), outer)
    test_affinity = np.exp(-beta * np.maximum(1 - test_sim, 0))
    predictions = predict_from(test_affinity, text_test, targets, alpha)
    accuracy = float(accuracy_score(y, oof))
    print(f"{name}: {accuracy:.4%}, beta={beta}, alpha={alpha}", flush=True)
    return {
        "accuracy": accuracy, "correct": int(np.sum(y == oof)),
        "fold_accuracies": fold_accuracies, "params": {"beta": beta, "alpha": alpha},
    }, oof, predictions


def evaluate_specialist(name, global_sim, specialist_sim, y, group):
    """Reclassify only the predictions within the four most confused classes."""
    gammas = [None, 0.1, 0.5, 2.0]
    global_kernels = {gamma: to_kernel(global_sim[0], gamma) for gamma in gammas}
    specialist_kernels = {gamma: to_kernel(specialist_sim[0], gamma) for gamma in gammas}
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.empty_like(y)
    fold_accuracies = []

    def fit_pair(train, cv):
        local = train[np.isin(y[train], group)]
        global_gamma, global_c = select_parameters(global_kernels, y, train, cv)
        local_gamma, local_c = select_parameters(specialist_kernels, y, local, cv)
        global_model, local_model = make_model(global_c), make_model(local_c)
        global_model.fit(global_kernels[global_gamma][np.ix_(train, train)], y[train])
        local_model.fit(specialist_kernels[local_gamma][np.ix_(local, local)], y[local])
        return global_model, local_model, global_gamma, local_gamma, global_c, local_c, local

    def refine(global_model, local_model, global_kernel, local_kernel):
        predicted = global_model.predict(global_kernel)
        mask = np.isin(predicted, group)
        if mask.any():
            predicted[mask] = local_model.predict(local_kernel[mask])
        return predicted

    for train, val in outer.split(global_sim[0], y):
        global_model, local_model, gg, lg, _, _, local = fit_pair(train, inner)
        predicted = refine(
            global_model, local_model,
            global_kernels[gg][np.ix_(val, train)],
            specialist_kernels[lg][np.ix_(val, local)],
        )
        oof[val] = predicted
        fold_accuracies.append(float(accuracy_score(y[val], predicted)))
    global_model, local_model, gg, lg, gc, lc, local = fit_pair(np.arange(len(y)), outer)
    predictions = refine(
        global_model, local_model, to_kernel(global_sim[1], gg), to_kernel(specialist_sim[1][:, local], lg)
    )
    accuracy = float(accuracy_score(y, oof))
    print(f"{name}: {accuracy:.4%}", flush=True)
    return {
        "accuracy": accuracy, "correct": int(np.sum(y == oof)),
        "fold_accuracies": fold_accuracies,
        "params": {"global_C": gc, "global_gamma": gg, "specialist_C": lc, "specialist_gamma": lg, "group": group},
    }, oof, predictions


def calibrated_probabilities(name, similarity, y):
    """Calibrate each SVM within its training folds before averaging probabilities."""
    train_sim, test_sim = similarity
    kernels = {gamma: to_kernel(train_sim, gamma) for gamma in [None, 0.1, 0.5, 2.0]}
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof = np.zeros((len(y), len(set(y))), dtype=np.float64)
    for train, val in outer.split(train_sim, y):
        gamma, c = select_parameters(kernels, y, train, inner)
        model = SVC(C=c, kernel="precomputed", probability=True, random_state=SEED)
        model.fit(kernels[gamma][np.ix_(train, train)], y[train])
        oof[val] = model.predict_proba(kernels[gamma][np.ix_(val, train)])
    gamma, c = select_parameters(kernels, y, np.arange(len(y)), outer)
    model = SVC(C=c, kernel="precomputed", probability=True, random_state=SEED)
    model.fit(kernels[gamma], y)
    test = model.predict_proba(to_kernel(test_sim, gamma))
    print(f"Calibrated probabilities: {name}", flush=True)
    return oof, test


def softmax(x):
    exp = np.exp(x - x.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--with-clip", action="store_true")
    parser.add_argument("--with-large-clip", action="store_true")
    parser.add_argument("--clip-large-fp32", action="store_true")
    parser.add_argument("--soft-vote", action="store_true")
    args = parser.parse_args()
    if args.soft_vote:
        args.with_large_clip = True
    if args.with_large_clip:
        args.with_clip = True
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = choose_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    print("Device:", device, flush=True)

    output_root = ROOT / "outputs" / "optimization"
    cache_dir = output_root / "features"
    result_dir = output_root / (
        "soft_ensemble" if args.soft_vote else "large_ensemble" if args.with_large_clip else "ensemble" if args.with_clip else "dino"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    data_key = hashlib.sha256(f"{data_hash}:{MODEL_REVISION}:multiview-v1".encode()).hexdigest()[:16]
    clip_key = hashlib.sha256(f"{data_hash}:{CLIP_SHA256}:prompts-v1".encode()).hexdigest()[:16]
    large_precision = "fp32" if args.clip_large_fp32 or device.type == "cpu" else "fp16"
    large_clip_key = hashlib.sha256(
        f"{data_hash}:{CLIP_LARGE_SHA256}:prompts-v1:{large_precision}".encode()
    ).hexdigest()[:16]
    dino_loaded = None
    clip_loaded = None
    large_clip_loaded = None

    def get_dino():
        nonlocal dino_loaded
        if dino_loaded is None:
            source, kwargs = model_source(ROOT / ".cache" / "dinov2-base")
            processor = AutoImageProcessor.from_pretrained(source, use_fast=False, **kwargs)
            model = AutoModel.from_pretrained(source, use_safetensors=True, **kwargs)
            model.requires_grad_(False).eval().to(device)
            dino_loaded = processor, model, device
        return dino_loaded

    def get_clip():
        nonlocal clip_loaded
        if clip_loaded is None:
            import clip
            model, preprocess = clip.load(
                "ViT-B/16", device="cpu", jit=False, download_root=str(ROOT / ".cache" / "clip")
            )
            model = model.float().requires_grad_(False).eval().to(device)
            clip_loaded = model, preprocess, device
        return clip_loaded

    def get_large_clip():
        nonlocal large_clip_loaded
        if large_clip_loaded is None:
            import clip
            model, preprocess = clip.load(
                "ViT-L/14@336px", device="cpu", jit=False, download_root=str(ROOT / ".cache" / "clip")
            )
            model = model.float().requires_grad_(False).eval().to(device)
            if large_precision == "fp16":
                clip.model.convert_weights(model)
            large_clip_loaded = model, preprocess, device
        return large_clip_loaded

    with ZipFile(args.data_zip) as archive:
        train_rows = read_csv(archive, "train.csv", ["id", "label"])
        test_rows = read_csv(archive, "test.csv", ["id"])
        template = read_csv(archive, "submission_example.csv", ["id", "label"])
        train_ids = np.array([row["id"] for row in train_rows])
        test_ids = np.array([row["id"] for row in test_rows])
        y = np.array([row["label"] for row in train_rows])
        classes = sorted(set(y))
        if set(train_ids) & set(test_ids) or set(test_ids) != {row["id"] for row in template}:
            raise ValueError("Invalid train/test identities")
        train = dino_features(archive, "train", train_ids, cache_dir, data_key, get_dino)
        test = dino_features(archive, "test", test_ids, cache_dir, data_key, get_dino)
        cls = similarities(train["cls"], test["cls"])
        patch = similarities(train["patch"], test["patch"])
        layers = similarities(train["layers"], test["layers"])
        dino_fused = combine([cls, patch], [0.5, 0.5])
        dino_deep = combine([cls, patch, layers], [0.4, 0.3, 0.3])
        families = {"dino_multiview_cls": cls, "dino_cls_patch": dino_fused, "dino_multilayer": dino_deep}
        zero_shot = None
        affinity_families = {}
        specialist_families = {}
        large_zero_shot = {}
        if args.with_clip:
            dino_loaded = None
            if device.type == "mps":
                torch.mps.empty_cache()
            clip_train, text_train = clip_features(archive, "train", train_ids, classes, cache_dir, clip_key, get_clip)
            clip_test, text_test = clip_features(archive, "test", test_ids, classes, cache_dir, clip_key, get_clip)
            clip_visual = similarities(clip_train, clip_test)
            semantic = similarities(
                text_train - text_train.mean(axis=1, keepdims=True),
                text_test - text_test.mean(axis=1, keepdims=True),
            )
            families = {
                "clip_visual": clip_visual,
                "clip_visual_semantic": combine([clip_visual, semantic], [0.7, 0.3]),
                "dino_clip_visual": combine([dino_deep, clip_visual], [0.5, 0.5]),
                "dino_clip_semantic": combine([dino_deep, clip_visual, semantic], [0.4, 0.4, 0.2]),
                "dino_patch_clip_semantic": combine([dino_fused, clip_visual, semantic], [0.4, 0.4, 0.2]),
            }
            affinity_families = {
                "clip_text_affinity": clip_visual,
                "dino_clip_text_affinity": combine([dino_deep, clip_visual], [0.5, 0.5]),
            }
            zero_shot = (np.array(classes)[text_train.argmax(axis=1)], np.array(classes)[text_test.argmax(axis=1)])
            specialist_group = ["crepes", "falafel", "shawarma", "tacos"]
            specialist_families["dino_clip_specialist"] = (
                families["dino_clip_semantic"], families["dino_patch_clip_semantic"], specialist_group
            )
            if args.with_large_clip:
                clip_loaded = None
                if device.type == "mps":
                    torch.mps.empty_cache()
                large_train, large_text_train = clip_features(
                    archive, "train", train_ids, classes, cache_dir, large_clip_key, get_large_clip, size=336
                )
                large_test, large_text_test = clip_features(
                    archive, "test", test_ids, classes, cache_dir, large_clip_key, get_large_clip, size=336
                )
                large_visual = similarities(large_train, large_test)
                large_semantic = similarities(
                    large_text_train - large_text_train.mean(axis=1, keepdims=True),
                    large_text_test - large_text_test.mean(axis=1, keepdims=True),
                )
                families = {
                    "clip_large_visual": large_visual,
                    "clip_large_visual_semantic": combine([large_visual, large_semantic], [0.7, 0.3]),
                    "dino_clip_large_visual": combine([dino_fused, large_visual], [0.5, 0.5]),
                    "dino_clip_large_semantic": combine([dino_fused, large_visual, large_semantic], [0.35, 0.45, 0.2]),
                    "dino_clip_multimodel": combine([dino_fused, clip_visual, large_visual, large_semantic], [0.3, 0.25, 0.35, 0.1]),
                    "clip_dual_semantic": combine([clip_visual, large_visual, semantic, large_semantic], [0.25, 0.45, 0.15, 0.15]),
                }
                affinity_families = {}
                specialist_families = {"large_clip_specialist": (
                    families["dino_clip_multimodel"], families["dino_clip_large_semantic"], specialist_group
                )}
                large_zero_shot = {
                    "clip_large_zero_shot": (
                        np.array(classes)[large_text_train.argmax(axis=1)],
                        np.array(classes)[large_text_test.argmax(axis=1)],
                    ),
                    "clip_dual_zero_shot": (
                        np.array(classes)[(text_train + large_text_train).argmax(axis=1)],
                        np.array(classes)[(text_test + large_text_test).argmax(axis=1)],
                    ),
                }

    results, oof_predictions, test_predictions = {}, {}, {}
    if args.soft_vote:
        probability_models = {
            "dino": dino_fused,
            "clip_base": clip_visual,
            "clip_large": large_visual,
            "clip_large_semantic": families["clip_large_visual_semantic"],
            "triple_model": families["dino_clip_multimodel"],
        }
        calibrated = {name: calibrated_probabilities(name, sim, y) for name, sim in probability_models.items()}
        probabilities = list(calibrated.values())
        mean = combine(probabilities, [0.2] * 5)
        large_weighted = combine(probabilities, [0.1, 0.1, 0.2, 0.25, 0.35])
        large_only = combine(probabilities[2:], [1 / 3] * 3)
        text_probabilities = (softmax(100 * large_text_train), softmax(100 * large_text_test))
        candidates = {
            "soft_mean": mean,
            "soft_large_weighted": large_weighted,
            "soft_large_only": large_only,
            "soft_weighted_text": combine([large_weighted, text_probabilities], [0.9, 0.1]),
        }
        for name, (train_prob, test_prob) in candidates.items():
            oof = np.array(classes)[train_prob.argmax(axis=1)]
            pred = np.array(classes)[test_prob.argmax(axis=1)]
            results[name] = {"accuracy": float(accuracy_score(y, oof)), "correct": int(np.sum(y == oof))}
            oof_predictions[name], test_predictions[name] = oof, pred
            print(f"{name}: {results[name]['accuracy']:.4%}", flush=True)
        families, affinity_families, specialist_families, large_zero_shot = {}, {}, {}, {}
        zero_shot = None
    if zero_shot is not None:
        oof, pred = zero_shot
        results["clip_zero_shot"] = {"accuracy": float(accuracy_score(y, oof)), "correct": int(np.sum(y == oof))}
        oof_predictions["clip_zero_shot"], test_predictions["clip_zero_shot"] = oof, pred
        print(f"clip_zero_shot: {results['clip_zero_shot']['accuracy']:.4%}", flush=True)
    for name, (oof, pred) in large_zero_shot.items():
        results[name] = {"accuracy": float(accuracy_score(y, oof)), "correct": int(np.sum(y == oof))}
        oof_predictions[name], test_predictions[name] = oof, pred
        print(f"{name}: {results[name]['accuracy']:.4%}", flush=True)
    for name, similarity in families.items():
        result, oof, pred = evaluate_family(name, similarity, y)
        results[name], oof_predictions[name], test_predictions[name] = result, oof, pred
    for name, similarity in affinity_families.items():
        result, oof, pred = evaluate_text_affinity(name, similarity, text_train, text_test, y, classes)
        results[name], oof_predictions[name], test_predictions[name] = result, oof, pred
    for name, (global_sim, specialist_sim, group) in specialist_families.items():
        result, oof, pred = evaluate_specialist(name, global_sim, specialist_sim, y, group)
        results[name], oof_predictions[name], test_predictions[name] = result, oof, pred

    best_name = max(results, key=lambda name: results[name]["accuracy"])
    report = {
        "data_sha256": data_hash, "dinov2_model": MODEL_ID, "dinov2_revision": MODEL_REVISION,
        "dinov2_views": VIEWS, "seed": SEED, "classes": classes, "validation": "nested stratified 5x3 CV",
        "clip_model": "OpenAI CLIP ViT-B/16" if args.with_clip else None,
        "clip_weight_sha256": CLIP_SHA256 if args.with_clip else None,
        "large_clip_model": "OpenAI CLIP ViT-L/14@336px" if args.with_large_clip else None,
        "large_clip_weight_sha256": CLIP_LARGE_SHA256 if args.with_large_clip else None,
        "large_clip_precision": large_precision if args.with_large_clip else None,
        "models": results, "selected_model": best_name,
        "selected_confusion_matrix": confusion_matrix(y, oof_predictions[best_name], labels=classes).tolist(),
    }
    (result_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (result_dir / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true_label", *results])
        writer.writerows(zip(train_ids, y, *(oof_predictions[name] for name in results)))
    with (result_dir / "candidate_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", *results])
        writer.writerows(zip(test_ids, *(test_predictions[name] for name in results)))
    by_id = dict(zip(test_ids, test_predictions[best_name]))
    with (result_dir / "submission.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "label"])
        writer.writeheader()
        writer.writerows({"id": row["id"], "label": by_id[row["id"]]} for row in template)
    print(f"Selected {best_name}: {results[best_name]['accuracy']:.4%}", flush=True)


if __name__ == "__main__":
    main()
