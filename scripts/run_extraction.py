"""Verify tests and a fresh 32-image MPS dry run before each full extraction."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodclass.config import ROOT, fingerprint, load_config, project_path, require_full_authorization
from foodclass.features import atomic_json, source_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", action="append", help="Limit execution to the named models")
    args = parser.parse_args()
    config = load_config(args.config)
    require_full_authorization(config)
    output = project_path(config["output_dir"]).resolve()
    if not output.is_relative_to(project_path("outputs/round9_hetero").resolve()):
        raise ValueError("Extraction output must stay under outputs/round9_hetero")
    reports = output / "reports" / "framework"
    reports.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "cache" / "manifest.json"
    selected = [model for model in config["models"] if not args.model or model["key"] in args.model]
    if not selected or (args.model and set(args.model) != {model["key"] for model in selected}):
        raise ValueError("Unknown or empty model selection")
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    digest = source_digest(ROOT)
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-p", "no:cacheprovider",
                    f"--junitxml={reports / 'pytest.xml'}"], cwd=ROOT, env=env, check=True)
    runtime = subprocess.run([sys.executable, "scripts/check_runtime.py", "--context", "host",
                              "--diagnostics-only"], cwd=ROOT, env=env, check=True)
    runtime_report = json.loads((reports / "runtime_host.json").read_text())
    if runtime.returncode or not all(item["pass"] for item in runtime_report["operators"].values()):
        raise RuntimeError("Host MPS operator checks failed")
    receipt_path = reports / "gate.json"
    previous = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    passed = set(previous.get("validated_models", [])) if (
        previous.get("source_digest") == digest
        and previous.get("config_fingerprint") == fingerprint(config)) else set()
    for model in selected:
        key = model["key"]
        invoke = [sys.executable, "scripts/extract.py", "--config", str(args.config.resolve()),
                  "--model", key, "--require-mps"]
        dry_report = reports / f"{key}_dry_run.json"
        print(f"Preflight {key}", flush=True)
        try:
            subprocess.run([*invoke, "--dry-run", "--limit", "32"], cwd=ROOT, env=env,
                           check=True, timeout=model.get("preflight_timeout_seconds", 300))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if not model.get("optional", False):
                raise
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            manifest[f"{key}_preflight"] = {
                "status": "skipped", "reason": (
                    f"Preflight timed out after {error.timeout} seconds"
                    if isinstance(error, subprocess.TimeoutExpired)
                    else f"Preflight exited with status {error.returncode}"),
                "log": str(reports / "extraction.log"),
            }
            atomic_json(manifest_path, manifest)
            print(f"Skipped optional model {key}. See extraction log.", flush=True)
            continue
        report = json.loads(dry_report.read_text())
        stats = report["results"]["train"]
        if (report["config_fingerprint"] != fingerprint(config) or stats["processed_images"] != 32
                or stats["device"] != "mps" or stats["finite"] is not True
                or stats["forward_seconds"] <= 0
                or source_digest(ROOT) != digest):
            raise RuntimeError(f"Stale or invalid validation evidence for {key}")
        passed.add(key)
        atomic_json(receipt_path, {
            "pytest_passed": True, "mps_passed": True, "benchmark_images": 32,
            "config_fingerprint": fingerprint(config), "source_digest": digest,
            "validated_models": sorted(passed),
        })
        subprocess.run(invoke, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
