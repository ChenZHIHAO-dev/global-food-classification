"""Fine-tune SO400M's last transformer block, attention pool and classifier."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import timm
import torch
from safetensors.torch import load_file
from sklearn.model_selection import StratifiedKFold

from train_dinov2_svm import ROOT, SEED, choose_device, read_csv
from round3_food import write_submission
from round3_finetune import fit
from round5_so400m import MODEL_NAME, OUT, WEIGHT_SHA, save_cache

HP = dict(epochs=5, batch_size=32, pretrained_lr=2e-5)


def tokens_for(split, key, ids):
    with np.load(OUT / f"features_{split}_{key}.npz") as data:
        np.testing.assert_array_equal(data["ids"], ids)
    x = np.load(OUT / f"penultimate_{split}_{key}.npy", mmap_mode="r")
    if x.shape != (len(ids), 2, 256, 1152) or x.dtype != np.float16:
        raise ValueError(f"Unexpected {split} tensor {x.shape} {x.dtype}")
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    device = choose_device(args.device)
    meta = json.loads((OUT / "metrics.json").read_text())
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    key = hashlib.sha256(f"{data_hash}:{WEIGHT_SHA}:three-view-v1:{meta['precision']}".encode()).hexdigest()[:16]
    if key != meta["feature_key"]:
        raise ValueError("Run round5_so400m.py on this dataset first.")
    with ZipFile(args.data_zip) as archive:
        rows = read_csv(archive, "train.csv", ["id", "label"])
        test = read_csv(archive, "test.csv", ["id"])
        template = read_csv(archive, "submission_example.csv", ["id", "label"])
    ids = np.array([r["id"] for r in rows])
    test_ids = np.array([r["id"] for r in test])
    if len(set(ids)) != len(ids) or len(set(test_ids)) != len(test_ids) or sorted(test_ids) != sorted(r["id"] for r in template):
        raise ValueError("Duplicate or inconsistent image IDs")
    y = np.array([r["label"] for r in rows])
    classes, encoded = np.unique(y, return_inverse=True)
    encoded = encoded.astype(np.int64)
    train_x = tokens_for("train", key, ids)
    test_x = tokens_for("test", key, test_ids)
    print(f"Verified {key} on {device}, shapes {train_x.shape}, {test_x.shape}, {HP}")
    weights = ROOT / ".cache" / "siglip2-so400m" / "model.safetensors"
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("Unexpected SO400M weights")
    pretrained = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
    pretrained.load_state_dict(load_file(weights), strict=True)
    pretrained.blocks = torch.nn.Sequential(pretrained.blocks[-1])
    run_id = hashlib.sha256(f"{key}:{SEED}:{device}:{HP}:v1".encode()).hexdigest()[:16]
    cache = OUT / "finetune_cache" / run_id
    cache.mkdir(parents=True, exist_ok=True)
    oof = np.zeros((len(ids), len(classes)), dtype=np.float32)
    folds, scores = [], []
    split = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for i, (tr, val) in enumerate(split.split(ids, y), 1):
        path = cache / f"fold_{i}.npz"
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["indices"], val)
                vp, tp = saved["validation"], saved["test"]
        else:
            print(f"Training fold {i}/5")
            vp, tp, model = fit(pretrained, train_x, encoded, tr, val, test_x,
                                len(classes), device, SEED+i, **HP)
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
            if not (np.isfinite(vp).all() and np.isfinite(tp).all()):
                raise ValueError("Non-finite probabilities")
            save_cache(path, indices=val, validation=vp, test=tp)
        oof[val] = vp
        folds.append(tp)
        correct = int((vp.argmax(1) == encoded[val]).sum())
        scores.append(correct/len(val))
        print(f"Fold {i}: {correct}/{len(val)} ({scores[-1]:.4%})")
    np.testing.assert_allclose(oof.sum(1), 1., atol=1e-5)
    correct = int((oof.argmax(1) == encoded).sum())
    print(f"OOF {correct}/{len(y)} ({correct/len(y):.4%}). Training on all labeled data")
    _, full, model = fit(pretrained, train_x, encoded, np.arange(len(y)), None, test_x,
                         len(classes), device, SEED, **HP)
    np.testing.assert_allclose(full.sum(1), 1., atol=1e-5)
    torch.save(model.cpu().state_dict(), OUT / "so400m_finetuned_head.pt")
    prob = (np.mean(folds, axis=0) + full) / 2
    save_cache(OUT / "finetune_probabilities.npz", ids=ids, y=y, test_ids=test_ids, classes=classes,
               oof=oof, folds=np.stack(folds), full=full, test=prob)
    pred = classes[prob.argmax(1)]
    write_submission(OUT / "submission_so400m_finetuned.csv", template, test_ids, pred)
    with (OUT / "finetune_oof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","true_label","so400m_finetuned"])
        w.writerows(zip(ids, y, classes[oof.argmax(1)]))
    with (OUT / "finetune_test.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","so400m_finetuned"])
        w.writerows(zip(test_ids, pred))
    with (ROOT / "outputs/round3/submission_round3.csv").open() as f:
        prev = {r["id"]: r["label"] for r in csv.DictReader(f)}
    changes = int(np.sum(pred != [prev[item] for item in test_ids]))
    result = dict(model=MODEL_NAME, feature_key=key, run_id=run_id, seed=SEED,
                  classes=classes.tolist(), fold_accuracies=scores, correct=correct,
                  accuracy=correct/len(y), test_changes_from_incumbent=changes,
                  head_lr=1e-3, label_smoothing=0.05, **HP)
    (OUT / "finetune_metrics.json").write_text(json.dumps(result, indent=2))
    print(f"Test changes relative to round3: {changes}/{len(test_ids)}")


if __name__ == "__main__":
    main()
