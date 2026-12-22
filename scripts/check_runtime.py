#!/usr/bin/env python3
"""Check real MPS operators and explicitly benchmark 32 competition images.

Without --config the throughput model is a RANDOM SMALL ViT diagnostic only.
Use --config to validate a particular pretrained experiment configuration.
"""
import argparse
import csv
import io
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    probe = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                           capture_output=True, text=True)
    if probe.returncode:
        context = sys.argv[sys.argv.index("--context") + 1] if "--context" in sys.argv else "unknown"
        reports = ROOT / "outputs/round9_hetero/reports/framework"
        reports.mkdir(parents=True, exist_ok=True)
        failure = {"context": context, "status": "TORCH_IMPORT_FAILED", "returncode": probe.returncode,
                   "stderr": probe.stderr.strip(), "architecture": platform.machine(),
                   "executable": sys.executable, "full_extraction_started": False, "full_training_started": False}
        (reports / f"runtime_{context}.json").write_text(json.dumps(failure, indent=2))
        (reports / f"runtime_{context}.log").write_text(json.dumps(failure, indent=2) + "\n")
        print(json.dumps(failure, indent=2))
        raise SystemExit(2)

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps

from foodclass.models import create_backbone
from foodclass.runtime import autocast_context, diagnostics, release_memory, resolve_device, synchronize

REPORTS = ROOT / "outputs/round9_hetero/reports/framework"


def write_report(result, name):
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    lines = [f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in result.items()]
    (REPORTS / f"{name}.log").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def operator_checks(device):
    from timm.models.vision_transformer import VisionTransformer

    outcomes = {}
    for dtype in ("float16", "bfloat16", "float32"):
        torch.manual_seed(42)
        model = VisionTransformer(img_size=224, patch_size=16, embed_dim=192, depth=2,
                                  num_heads=3, num_classes=0).eval().to(device)
        try:
            started = time.perf_counter()
            with torch.inference_mode(), autocast_context(device, dtype):
                matrix = torch.randn(256, 256, device=device)
                multiplied = matrix @ matrix.T
                output = model(torch.randn(2, 3, 224, 224, device=device))
            synchronize(device)
            finite = bool(torch.isfinite(multiplied).all() and torch.isfinite(output).all())
            outcomes[dtype] = {"pass": finite, "seconds": time.perf_counter() - started,
                               "matmul_dtype": str(multiplied.dtype), "vit_dtype": str(output.dtype),
                               "vit_shape": list(output.shape), "model": "random diagnostic ViT depth2 dim192"}
        except Exception as error:
            outcomes[dtype] = {"pass": False, "error": f"{type(error).__name__}: {error}"}
        finally:
            del model
            release_memory()
    return outcomes


def load_images(zip_path):
    started = time.perf_counter()
    images, ids = [], []
    with ZipFile(zip_path) as archive:
        with archive.open("train.csv") as stream:
            rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))[:32]
        for row in rows:
            with Image.open(io.BytesIO(archive.read(f'train_images/{row["id"]}'))) as source:
                images.append(ImageOps.exif_transpose(source).convert("RGB"))
                ids.append(row["id"])
    if len(images) != 32:
        raise ValueError("Runtime benchmark requires exactly 32 real training images")
    return images, ids, time.perf_counter() - started


def diagnostic_benchmark(images, device, dtype):
    from timm.models.vision_transformer import VisionTransformer
    from torchvision import transforms

    torch.manual_seed(42)
    model = VisionTransformer(img_size=224, patch_size=16, embed_dim=192, depth=2,
                              num_heads=3, num_classes=0).eval().to(device)
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                    transforms.Normalize((.5, .5, .5), (.5, .5, .5))])
    started = time.perf_counter()
    prepared = [transform(image) for image in images]
    preprocess_seconds = time.perf_counter() - started
    sample = torch.stack(prepared[:4]).to(device)
    with torch.inference_mode(), autocast_context(device, dtype):
        model(sample)
    synchronize(device)
    started = time.perf_counter()
    finite = True
    for start in range(0, 32, 4):
        sample = torch.stack(prepared[start:start + 4]).to(device)
        with torch.inference_mode(), autocast_context(device, dtype):
            output = model(sample)
        finite = finite and bool(torch.isfinite(output).all())
    synchronize(device)
    forward_seconds = time.perf_counter() - started
    del model
    release_memory()
    return {"preprocess_seconds": preprocess_seconds, "forward_seconds": forward_seconds,
            "finite": finite, "images_per_second": 32 / forward_seconds,
            "full_1520_four_view_forward_eta_seconds": forward_seconds * 1520 * 4 / 32,
            "eta_scope": "random diagnostic model only"}


def configured_benchmark(images, device, dtype, config):
    from foodclass.data import four_views

    started = time.perf_counter()
    adapter = create_backbone(config, device, dtype)
    model_loading_seconds = time.perf_counter() - started
    views = [view for image in images for view in four_views(image)]
    adapter.encode(views[:4])
    synchronize(device)
    started = time.perf_counter()
    timings = {"preprocess_seconds": 0.0, "forward_seconds": 0.0}
    for start in range(0, len(views), 4):
        adapter.encode(views[start:start + 4])
        for key in timings:
            timings[key] += adapter.last_timings[key]
    synchronize(device)
    elapsed = time.perf_counter() - started
    metadata = adapter.metadata
    del adapter
    release_memory()
    return {"model_loading_seconds": model_loading_seconds, **timings, "preprocessing_plus_forward_seconds": elapsed,
            "views": len(views), "images_per_second_four_view": 32 / elapsed,
            "full_1520_four_view_eta_seconds": elapsed * 1520 / 32,
            "metadata": metadata, "finite": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", default="/Users/czh/Downloads/全球特色美食图像分类.zip")
    parser.add_argument("--config", help="YAML experiment config. Uses its model or backbone mapping.")
    parser.add_argument("--model-key", help="Select one entry from a config models list")
    parser.add_argument("--checkpoint", help="Use an existing local safetensors checkpoint")
    parser.add_argument("--context", choices=("sandbox", "host"), required=True)
    parser.add_argument("--diagnostics-only", action="store_true")
    args = parser.parse_args()
    result = {"context": args.context, "runtime": diagnostics(), "seed": 42,
              "full_extraction_started": False, "full_training_started": False}
    try:
        device = resolve_device()
    except RuntimeError as error:
        result.update(status="MPS_UNAVAILABLE", error=str(error))
        write_report(result, f"runtime_{args.context}")
        return 2
    if platform.machine() != "arm64":
        raise RuntimeError("Independent MPS runtime must use native arm64 Python")
    result["operators"] = operator_checks(device)
    if not result["operators"]["float32"]["pass"]:
        result["status"] = "OPERATOR_CHECK_FAILED"
        write_report(result, f"runtime_{args.context}")
        return 3
    if args.diagnostics_only:
        result["status"] = "OPERATOR_CHECKED"
        write_report(result, f"runtime_{args.context}")
        return 0
    images, ids, loading_seconds = load_images(args.zip)
    result.update(image_ids=ids, loading_seconds=loading_seconds)
    chosen = "float16" if result["operators"]["float16"]["pass"] else "float32"
    config = None
    if args.config:
        raw = yaml.safe_load(Path(args.config).read_text())
        if "models" in raw:
            matching = [item for item in raw["models"] if item.get("key") == args.model_key]
            if len(matching) != 1:
                raise ValueError("Select exactly one configured backbone with --model-key")
            config = dict(matching[0])
        else:
            config = raw.get("model", raw.get("backbone", raw))
        if args.checkpoint:
            config.update(checkpoint=args.checkpoint, checkpoint_format="safetensors")
    result["benchmark_model"] = config or "RANDOM SMALL ViT diagnostic only"
    result["benchmark"] = {}
    for label, benchmark_device, dtype in (("cpu", resolve_device(require_mps=False), "float32"),
                                            ("mps", device, chosen)):
        result["benchmark"][label] = (configured_benchmark(images, benchmark_device, dtype, config)
                                             if config else diagnostic_benchmark(images, benchmark_device, dtype))
    result["status"] = "DIAGNOSTICS_COMPLETE"
    write_report(result, f"runtime_{args.context}" if config is None else f"runtime_{args.context}_{args.model_key or 'configured'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
