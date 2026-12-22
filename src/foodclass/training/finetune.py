"""Partial MPS fine-tuning with fold-local logit adjustment and trainable EMA."""
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from foodclass.runtime import autocast_context, synchronize


class PartialClassifier(nn.Module):
    def __init__(self, backbone, classes, n_blocks, example):
        super().__init__()
        self.backbone = backbone
        self.encoder = backbone.model
        self.encoder.requires_grad_(False)
        if not 0 < n_blocks <= len(self.encoder.blocks):
            raise ValueError("Invalid count of tuned transformer blocks")
        self.last_blocks = list(self.encoder.blocks[-n_blocks:])
        for block in self.last_blocks:
            block.requires_grad_(True)
        with torch.inference_mode(), autocast_context(backbone.device, backbone.dtype):
            dimensions = backbone.forward_prepared(backbone.prepare([example])).shape[1]
        self.head = nn.Sequential(nn.LayerNorm(dimensions), nn.Linear(dimensions, classes)).to(backbone.device)

    def set_training_mode(self):
        # Keep dropout and stochastic depth disabled in the frozen prefix.
        self.encoder.eval()
        for block in self.last_blocks:
            block.train()
        self.head.train()

    def forward(self, images):
        prepared = self.backbone.prepare(images)
        with autocast_context(self.backbone.device, self.backbone.dtype):
            embedding = self.backbone.forward_prepared(prepared)
        return self.head(embedding.float())


def collect_views(batch):
    return batch


def train_and_validate(model, dataset, fit, validation, labels, config, seed, *, dry_run=False):
    """Fit on supplied indices and evaluate only after the fixed epoch budget."""
    device = model.backbone.device
    rng = np.random.default_rng(seed)
    optimized = [p for p in model.encoder.parameters() if p.requires_grad]
    params = optimized + list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": optimized, "lr": config["backbone_lr"]},
        {"params": model.head.parameters(), "lr": config["head_lr"]},
    ], weight_decay=config["weight_decay"])
    epochs = 1 if dry_run else config["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    ema = [parameter.detach().clone() for parameter in params]
    classes = model.head[-1].out_features
    prior = np.bincount(labels[fit], minlength=classes) / len(fit)
    if (prior <= 0).any():
        raise ValueError("Every training class must appear in this fold")
    offset = config["prior_tau"] * torch.as_tensor(np.log(prior), dtype=torch.float32, device=device)
    batch_size = config["batch_size"]
    losses = []
    synchronize(device)
    started = time.perf_counter()
    for _ in range(epochs):
        model.set_training_mode()
        permutation = rng.permutation(fit)
        loader = DataLoader(Subset(dataset, permutation), batch_size=batch_size,
                            collate_fn=collect_views, num_workers=0)
        epoch_loss = 0.
        for start, batch in enumerate(loader):
            images = [views[rng.integers(4)] for _, views in batch]
            rows = permutation[start * batch_size:(start + 1) * batch_size]
            targets = torch.as_tensor(labels[rows], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits + offset, targets, label_smoothing=config["smoothing"])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite fine-tuning loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, config["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for average, parameter in zip(ema, params):
                    average.lerp_(parameter, 1 - config["ema_decay"])
            epoch_loss += float(loss.detach()) * len(rows)
        scheduler.step()
        losses.append(epoch_loss / len(fit))
        print(f"epoch={len(losses)} loss={losses[-1]:.5f}", flush=True)

    with torch.no_grad():
        for parameter, average in zip(params, ema):
            parameter.copy_(average)
    synchronize(device)
    train_seconds = time.perf_counter() - started
    probabilities, validation_seconds = predict(model, dataset, validation, batch_size)
    return probabilities, {"train_seconds": train_seconds, "validation_seconds": validation_seconds,
                           "training_loss": losses,
                           "trainable_parameters": sum(parameter.numel() for parameter in params)}


def predict(model, dataset, rows, batch_size):
    model.eval()
    loader = DataLoader(Subset(dataset, rows), batch_size=batch_size,
                        collate_fn=collect_views, num_workers=0)
    synchronize(model.backbone.device)
    started = time.perf_counter()
    output = []
    with torch.inference_mode():
        for batch in loader:
            images = [view for _, views in batch for view in views]
            probabilities = model(images).softmax(-1).reshape(len(batch), 4, -1).mean(1)
            if not torch.isfinite(probabilities).all():
                raise RuntimeError("Nonfinite fine-tuning probabilities")
            output.append(probabilities.cpu().numpy())
    return np.concatenate(output), time.perf_counter() - started
