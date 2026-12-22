"""Run authorized nested evaluation of cached features and an MPS residual head."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foodclass.config import ROOT, load_config, project_path, require_full_authorization
from foodclass.training.round9 import evaluate_round9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=32, choices=[32])
    parser.add_argument("--require-mps", action="store_true", default=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.dry_run and "extraction_config" not in config:
        print(json.dumps({"device": "mps", "cache": "not configured", "benchmark": False}))
        return
    require_full_authorization(config)
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Run with PYTORCH_ENABLE_MPS_FALLBACK=0")
    extraction = load_config(project_path(config["extraction_config"]))
    output = project_path(config["evaluation_directory"])
    if not output.resolve().is_relative_to(project_path("outputs/round9_hetero").resolve()):
        raise ValueError("Evaluation output must stay under outputs/round9_hetero")
    output.mkdir(parents=True, exist_ok=True)
    lock_path = project_path(extraction["output_dir"]) / "cache" / "extraction.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run([sys.executable, "-m", "pytest", "tests/", "-p", "no:cacheprovider",
                        f"--junitxml={output / 'pytest_evaluation.xml'}"], cwd=ROOT, check=True)
        evaluate_round9(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
