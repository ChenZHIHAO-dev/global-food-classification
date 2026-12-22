"""Configuration-driven, resumable four-view extraction with MPS gates."""
import argparse
import fcntl
import json
import os
import random
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foodclass.config import ROOT, fingerprint, load_config, project_path
from foodclass.data import ImageDataset, load_tables
from foodclass.features import FeatureStore, atomic_json, extract_split, require_gate
from foodclass.models import create_backbone
from foodclass.runtime import release_memory, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", help="Extract one named model from the configuration")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--require-mps", action="store_true", default=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Disable PYTORCH_ENABLE_MPS_FALLBACK before extraction")
    random.seed(config["seed"])
    import numpy as np
    import torch
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if args.limit != 32:
        parser.error("The preflight dry-run must use exactly 32 images")
    output = project_path(config.get("output_dir", "outputs/round9_hetero"))
    if not output.resolve().is_relative_to((ROOT / "outputs/round9_hetero").resolve()):
        raise ValueError("Outputs must stay under outputs/round9_hetero")
    device = resolve_device(require_mps=True)
    runtime = config.get("runtime", {})
    batch_size = int(runtime.get("batch_size", 2))
    workers = int(runtime.get("num_workers", 0))
    dtype = runtime.get("dtype", "float16")
    if batch_size < 1 or workers < 0:
        raise ValueError("Invalid batch size or worker count")
    train, test, _ = load_tables(project_path(config["data_zip"]))
    models = config.get("models", [])
    if args.model:
        models = [model for model in models if model["key"] == args.model]
    if not models:
        raise ValueError("No matching models configured")
    if not args.dry_run:
        gated_config = {**config, "models": models}
        require_gate(gated_config, output / "reports/framework/gate.json", fingerprint(config), ROOT)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cache").mkdir(parents=True, exist_ok=True)
    with (output / "cache/extraction.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another extraction process holds the model lock") from error
        for model_config in models:
            key = model_config["key"]
            adapter = None
            try:
                cache_dir = output / "cache" / ("dry_run" if args.dry_run else "features")
                print(json.dumps({"device": str(device), "dtype": dtype, "batch_size": batch_size,
                                  "num_workers": workers, "model": key,
                                  "cache_exists": (cache_dir / f"{key}_train.npz").exists()}, ensure_ascii=False), flush=True)
                if model_config.get("check_gated_access"):
                    from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_url
                    if not get_token():
                        raise RuntimeError("Hugging Face gated checkpoint requires an authenticated local token")
                    get_hf_file_metadata(hf_hub_url(model_config["name"], "model.safetensors"),
                                         token=True, timeout=8)
                adapter = create_backbone(model_config, device, dtype)
                results = {}
                splits = (("train", train),) if args.dry_run else (("train", train), ("test", test))
                for split, frame in splits:
                    ids = frame.id.tolist()[:32] if args.dry_run else frame.id.tolist()
                    dataset = ImageDataset(project_path(config["data_zip"]), split, ids)
                    provenance = {"model": model_config, "runtime": runtime, "seed": config["seed"],
                                  "views": ["original", "horizontal_flip", "center85_aspect", "center85_flip"],
                                  "adapter": {name: value for name, value in adapter.metadata.items() if name != "output_dim"}}
                    store = FeatureStore(cache_dir / f"{key}_{split}.npz", ids, provenance)
                    try:
                        _, results[split] = extract_split(
                            adapter, dataset, store, batch_size, workers,
                            checkpoint_every_batches=int(runtime.get("checkpoint_every_batches", 1)),
                            resume=not args.dry_run)
                    finally:
                        dataset.close()
                manifest_path = output / "cache/manifest.json"
                manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
                previous = manifest.get(f"{key}_full", {}).get("results", {})
                if not args.dry_run:
                    for split, result in results.items():
                        original = previous.get(split, {})
                        if result["cache_hit"] and original.get("processed_images") == result["images"]:
                            results[split] = {**original, "verified_cache_hit": True}
                atomic_json(output / "reports/framework" / f"{key}_{'dry_run' if args.dry_run else 'extraction'}.json",
                            {"model": adapter.metadata, "results": results, "config_fingerprint": fingerprint(config)})
                manifest[f"{key}_{'dry_run' if args.dry_run else 'full'}"] = {
                    "model": adapter.metadata, "results": results, "config_fingerprint": fingerprint(config)}
                atomic_json(manifest_path, manifest)
            finally:
                if adapter is not None:
                    del adapter
                release_memory()


if __name__ == "__main__":
    main()
