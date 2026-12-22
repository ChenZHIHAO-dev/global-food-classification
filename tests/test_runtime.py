import pytest
import torch

from foodclass.runtime import autocast_context, release_memory, resolve_device, resolve_dtype, synchronize


def test_mps_unavailable_fails_fast(monkeypatch, capsys):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_built", lambda: True)
    with pytest.raises(RuntimeError, match="MPS is required"):
        resolve_device()
    assert '"mps_available": false' in capsys.readouterr().err


def test_cpu_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device().type == "mps"
    assert resolve_device(require_mps=False).type == "cpu"


def test_float32_context_and_cpu_synchronization():
    with autocast_context(torch.device("cpu"), "float32"):
        assert torch.ones(2).sum().item() == 2
    synchronize("cpu")


def test_invalid_dtype_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_dtype("float8")


def test_release_without_mps(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    release_memory()


def test_backbone_rejects_random_experiment_weights():
    from foodclass.models import create_backbone

    with pytest.raises(ValueError, match="require pretrained weights"):
        create_backbone({"backend": "timm", "name": "vit_tiny_patch16_224", "pretrained": False}, "cpu", "float32")


def test_backbone_normalized_output_dimension(monkeypatch):
    import timm
    from PIL import Image
    from foodclass.models import create_backbone

    class FakeBackbone(torch.nn.Module):
        num_prefix_tokens = 1
        pretrained_cfg = {"input_size": (3, 16, 16), "mean": (.5, .5, .5), "std": (.5, .5, .5)}

        def forward_features(self, values):
            return torch.ones(values.shape[0], 5, 8, device=values.device)

        def forward_head(self, values, pre_logits=False):
            return values[:, 0]

    monkeypatch.setattr(timm, "create_model", lambda *args, **kwargs: FakeBackbone())
    adapter = create_backbone({"name": "mock_pretrained", "pooling": "cls_patch_concat"}, "cpu", "float32")
    output = adapter.encode([Image.new("RGB", (32, 16)), Image.new("RGB", (16, 32))])
    assert output.shape == (2, 16)
    assert adapter.metadata["output_dim"] == 16
    assert torch.allclose(output.norm(dim=1), torch.ones(2))
    assert adapter.last_timings["forward_seconds"] >= 0
