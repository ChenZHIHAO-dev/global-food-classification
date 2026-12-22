"""Compare dense visual patch descriptors to labeled training references."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from train_dinov2_svm import ROOT, choose_device
from round3_food import SIGLIP_SHA256


OUT = ROOT / "outputs" / "round4"


def patch_affinity(query, reference):
    similarity = reference @ query.T
    return (similarity.max(dim=1).values.mean(dim=1) + similarity.max(dim=2).values.mean(dim=1)) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    device = choose_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    data_hash = hashlib.sha256(args.data_zip.read_bytes()).hexdigest()
    token_key = hashlib.sha256(f"{data_hash}:{SIGLIP_SHA256}:penultimate-v1".encode()).hexdigest()[:16]
    features = ROOT / "outputs" / "round3" / "features"
    train_tokens = np.load(features / f"siglip_penultimate_train_{token_key}.npy", mmap_mode="r")
    test_tokens = np.load(features / f"siglip_penultimate_test_{token_key}.npy", mmap_mode="r")
    gates = json.loads((OUT / "gate.json").read_text())["rows"]
    train_ids = {row["id"]: i for i, row in enumerate(r for r in gates if r["split"] == "train")}
    test_ids = {row["id"]: i for i, row in enumerate(r for r in gates if r["split"] == "test")}
    selected = [row for row in gates if row["selected"]]
    started = time.monotonic()
    results = []
    with torch.inference_mode():
        for index, row in enumerate(selected, start=1):
            source, lookup = (train_tokens, train_ids) if row["split"] == "train" else (test_tokens, test_ids)
            query = torch.from_numpy(np.array(source[lookup[row["id"]], 1], dtype=np.float32)).to(device)
            query_centered = torch.nn.functional.normalize(query - query.mean(dim=0, keepdim=True), dim=-1)
            query = torch.nn.functional.normalize(query, dim=-1)
            labels = row["candidates"]
            indices = [train_ids[item["id"]] for label in labels for item in row["references"][label][:3]]
            refs = torch.from_numpy(np.array(train_tokens[indices, 1], dtype=np.float32)).to(device)
            centered = torch.nn.functional.normalize(refs - refs.mean(dim=1, keepdim=True), dim=-1)
            refs = torch.nn.functional.normalize(refs, dim=-1)
            raw_scores = patch_affinity(query, refs).cpu().numpy().reshape(len(labels), 3)
            centered_scores = patch_affinity(query_centered, centered).cpu().numpy().reshape(len(labels), 3)
            scores = {}
            for n, label in enumerate(labels):
                scores[label] = {
                    "raw": float(np.mean(np.sort(raw_scores[n])[-2:])),
                    "centered": float(np.mean(np.sort(centered_scores[n])[-2:])),
                    "global": float(np.mean([ref["similarity"] for ref in row["references"][label][:3]])),
                }
            results.append({"id": row["id"], "split": row["split"], "scores": scores})
            if index == 1 or index % 30 == 0 or index == len(selected):
                print(f"Dense patch matching {index}/{len(selected)} ({time.monotonic() - started:.1f}s)", flush=True)
    (OUT / "patch_matching.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
