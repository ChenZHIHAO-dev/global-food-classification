"""Residual feature head with fold-local logit adjustment and Mixup."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResidualHead(nn.Module):
    def __init__(self, dimensions, hidden, classes, dropout):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(dimensions), nn.Linear(dimensions, hidden))
        self.residual = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                      nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.classifier = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout),
                                        nn.Linear(hidden, classes))

    def forward(self, features):
        projected = self.projection(features)
        return self.classifier(projected + self.residual(projected))


def fit_residual(features, labels, queries, settings, *, classes, device, seed, tau):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(features, device=device, dtype=torch.float32)
    y = torch.as_tensor(labels, device=device, dtype=torch.long)
    model = ResidualHead(x.shape[1], settings["hidden"], classes, settings["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["epochs"])
    log_prior = torch.as_tensor(np.log(np.bincount(labels, minlength=classes) / len(labels)),
                                device=device, dtype=torch.float32)
    for _ in range(settings["epochs"]):
        model.train()
        order = rng.permutation(len(labels))
        for start in range(0, len(order), settings["batch_size"]):
            batch = order[start:start + settings["batch_size"]]
            index = torch.as_tensor(batch, device=device)
            weight = float(rng.beta(settings["mixup"], settings["mixup"]))
            batch_x, batch_y = x[index], y[index]
            optimizer.zero_grad(set_to_none=True)
            logits = model(weight * batch_x + (1 - weight) * batch_x.flip(0)) + tau * log_prior
            loss = weight * F.cross_entropy(logits, batch_y, label_smoothing=settings["smoothing"])
            loss = loss + (1 - weight) * F.cross_entropy(
                logits, batch_y.flip(0), label_smoothing=settings["smoothing"])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite residual-head loss")
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.inference_mode():
        output = model(torch.as_tensor(queries, device=device, dtype=torch.float32)).softmax(1)
        if not torch.isfinite(output).all():
            raise RuntimeError("Nonfinite residual-head probabilities")
        return output.cpu().numpy()
