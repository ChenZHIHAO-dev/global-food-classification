"""YAML configuration and explicit full-experiment authorization."""
from pathlib import Path
import hashlib
import json
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    if config.get("seed", 42) != 42:
        raise ValueError("This project requires seed=42")
    config.setdefault("seed", 42)
    return config


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def fingerprint(config):
    config = {key: value for key, value in config.items() if key != "full_run_authorized"}
    raw = json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def require_full_authorization(config):
    if config.get("full_run_authorized") is not True:
        raise RuntimeError("Full experiment paused. User confirmation and full_run_authorized=true are required.")
