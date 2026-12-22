"""Explicit device selection and synchronized accelerator operations."""
from contextlib import nullcontext
import gc
import json
import platform
import sys

import torch


def diagnostics():
    """Return JSON-safe device and interpreter diagnostics without credentials."""
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "architecture": platform.machine(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
    }


def resolve_device(require_mps=True):
    """Require MPS by default. CPU use must be explicitly requested."""
    if not require_mps:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    details = diagnostics()
    print(json.dumps(details, ensure_ascii=False, indent=2), file=sys.stderr)
    raise RuntimeError("MPS is required and unavailable. See runtime diagnostics above.")


def resolve_dtype(dtype):
    """Normalize supported inference dtype names."""
    supported = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    if isinstance(dtype, str):
        if dtype not in supported:
            raise ValueError(f"Unsupported inference dtype {dtype!r}")
        return supported[dtype]
    if dtype not in supported.values():
        raise ValueError(f"Unsupported inference dtype {dtype!r}")
    return dtype


def autocast_context(device, dtype):
    dtype = resolve_dtype(dtype)
    device = torch.device(device)
    if dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def synchronize(device):
    if torch.device(device).type == "mps":
        torch.mps.synchronize()


def release_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
