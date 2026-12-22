"""Pretrained image encoder adapters with consistent normalized embeddings."""
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from PIL import ImageOps

from foodclass.runtime import autocast_context, resolve_dtype, synchronize


class TimmBackbone:
    def __init__(self, config, device, dtype):
        import timm
        from timm.data.naflex_dataset import NaFlexCollator
        from safetensors.torch import load_file

        self.device = torch.device(device)
        self.dtype = resolve_dtype(dtype)
        self.native_aspect = bool(config.get("native_aspect", "naflex" in config["name"].lower()))
        checkpoint = config.get("checkpoint")
        if not checkpoint and config.get("pretrained", True) is not True:
            raise ValueError("Experiment backbones require pretrained weights or an explicit checkpoint")
        self.model = timm.create_model(config["name"], pretrained=not bool(checkpoint), num_classes=0)
        if checkpoint:
            path = Path(checkpoint).expanduser()
            if not path.is_file():
                raise FileNotFoundError(path)
            state = load_file(str(path), device="cpu") if path.suffix == ".safetensors" or config.get("checkpoint_format") == "safetensors" else torch.load(path, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            allowed = {"head.weight", "head.bias", "head.fc.weight", "head.fc.bias"}
            if missing or set(unexpected) - allowed:
                raise RuntimeError(f"Checkpoint mismatch missing={missing}, unexpected={unexpected}")
        self.pooling = config.get("pooling", "pre_logits")
        data_config = timm.data.resolve_model_data_config(self.model)
        options = {}
        if self.native_aspect:
            if "naflex" not in type(self.model).__name__.lower():
                raise ValueError("native_aspect requires a timm NaFlex backbone")
            seq_len = int(config.get("max_seq_len", 576))
            patch_size = int(config.get("patch_size", 16))
            options = {"naflex": True, "patchify": True, "patch_size": patch_size, "max_seq_len": seq_len}
            self.collator = NaFlexCollator(max_seq_len=seq_len)
        self.transform = timm.data.create_transform(**data_config, is_training=False, **options)
        self.model.eval().to(self.device)
        self.metadata = {"backend": "timm", "name": config["name"], "checkpoint": str(checkpoint) if checkpoint else None,
                         "pretrained": True, "device": str(self.device), "dtype": str(self.dtype),
                         "pooling": self.pooling, "native_aspect": self.native_aspect,
                         "data_config": data_config, "native_options": options, "output_dim": None}

    def prepare(self, images):
        if not images:
            raise ValueError("A backbone batch requires at least one image")
        return [self.transform(ImageOps.exif_transpose(image).convert("RGB")) for image in images]

    def forward_prepared(self, transformed):
        # The caller selects inference_mode or gradient tracking. Both paths use
        # identical timm preprocessing, native patch masks and feature pooling.
        if self.native_aspect:
            batch, _ = self.collator([(image, 0) for image in transformed])
            inputs = {key: value.to(self.device) for key, value in batch.items() if isinstance(value, torch.Tensor)}
            features = self.model.forward_features(**inputs)
            if self.pooling == "mean_patch":
                mask = features["patch_valid"].unsqueeze(-1)
                return (features["patches"] * mask).sum(1) / mask.sum(1).clamp_min(1)
            if self.pooling == "pre_logits":
                return self.model.forward_head(**features, pre_logits=True)
            raise ValueError(f"Unsupported NaFlex pooling {self.pooling!r}")

        features = self.model.forward_features(torch.stack(transformed).to(self.device))
        if self.pooling == "cls_patch_concat":
            prefix = int(getattr(self.model, "num_prefix_tokens", 0))
            if features.ndim != 3 or not prefix:
                raise ValueError("CLS plus patch pooling requires prefix-token transformer features")
            return torch.cat((features[:, 0], features[:, prefix:].mean(1)), dim=1)
        if self.pooling == "pre_logits":
            return self.model.forward_head(features, pre_logits=True)
        raise ValueError(f"Unsupported pooling {self.pooling!r}")

    def encode(self, images):
        started = time.perf_counter()
        transformed = self.prepare(images)
        preprocessing_seconds = time.perf_counter() - started
        synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode(), autocast_context(self.device, self.dtype):
            output = self.forward_prepared(transformed)
        synchronize(self.device)
        self.last_timings = {"preprocess_seconds": preprocessing_seconds, "forward_seconds": time.perf_counter() - started}
        output = F.normalize(output.float(), dim=1)
        if output.ndim != 2 or not torch.isfinite(output).all():
            raise ValueError("Encoder returned invalid embeddings")
        self.metadata["output_dim"] = output.shape[1]
        return output


class TransformersBackbone:
    def __init__(self, config, device, dtype):
        from transformers import AutoImageProcessor, AutoModel, AutoModelForImageClassification

        self.device = torch.device(device)
        self.dtype = resolve_dtype(dtype)
        source = config.get("checkpoint", config["name"])
        options = {"local_files_only": bool(config.get("local_files_only", False)), "trust_remote_code": False}
        if config.get("revision"):
            options["revision"] = config["revision"]
        self.processor = AutoImageProcessor.from_pretrained(source, **options)
        self.classifier = bool(config.get("classification_model", "food-101" in config["name"].lower()))
        model_type = AutoModelForImageClassification if self.classifier else AutoModel
        self.model = model_type.from_pretrained(source, **options).eval().to(self.device)
        self.pooling = config.get("pooling", "cls_patch_concat")
        self.last_probabilities = None
        probability_classes = ([self.model.config.id2label[label] for label in range(self.model.config.num_labels)]
                               if self.classifier else None)
        self.metadata = {"backend": "transformers", "name": config["name"], "source": str(source),
                         "revision": config.get("revision"), "device": str(self.device), "dtype": str(self.dtype),
                         "pooling": self.pooling, "output_dim": None, "classification_model": self.classifier,
                         "probability_classes": probability_classes}

    def encode(self, images):
        if not images:
            raise ValueError("encode requires at least one image")
        started = time.perf_counter()
        images = [ImageOps.exif_transpose(image).convert("RGB") for image in images]
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        preprocessing_seconds = time.perf_counter() - started
        synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode(), autocast_context(self.device, self.dtype):
            outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
            tokens = getattr(outputs, "last_hidden_state", None)
            if self.pooling == "penultimate_mean_patch":
                if not outputs.hidden_states or len(outputs.hidden_states) < 2:
                    raise ValueError("Backbone does not expose a penultimate hidden state")
                tokens = outputs.hidden_states[-2]
            elif tokens is None and outputs.hidden_states:
                tokens = outputs.hidden_states[-1]
            if tokens is None:
                raise ValueError("Backbone does not expose image hidden states")
            if tokens.ndim == 4:
                output = tokens.mean(dim=(-2, -1))
            elif tokens.ndim == 3 and self.pooling == "cls_patch_concat":
                registers = int(getattr(self.model.config, "num_register_tokens", 0))
                output = torch.cat((tokens[:, 0], tokens[:, 1 + registers:].mean(1)), dim=1)
            elif tokens.ndim == 3 and self.pooling in ("mean_patch", "penultimate_mean_patch"):
                output = tokens.mean(1)
            elif tokens.ndim == 3 and self.pooling == "cls":
                output = tokens[:, 0]
            else:
                raise ValueError(f"Unsupported hidden-state shape or pooling {self.pooling!r}")
            if self.classifier:
                self.last_probabilities = outputs.logits.float().softmax(-1).detach()
        synchronize(self.device)
        self.last_timings = {"preprocess_seconds": preprocessing_seconds, "forward_seconds": time.perf_counter() - started}
        output = F.normalize(output.float(), dim=1)
        if output.ndim != 2 or not torch.isfinite(output).all():
            raise ValueError("Encoder returned invalid embeddings")
        self.metadata["output_dim"] = output.shape[1]
        return output


def create_backbone(config, device, dtype="float16"):
    """Create a pretrained backbone. Device selection is owned by the caller."""
    if not isinstance(config, dict) or not config.get("name"):
        raise ValueError("Backbone config requires a model name")
    backend = config.get("backend", "timm")
    if backend == "timm":
        return TimmBackbone(config, device, dtype)
    if backend == "transformers":
        return TransformersBackbone(config, device, dtype)
    raise ValueError(f"Unsupported model backend {backend!r}")
