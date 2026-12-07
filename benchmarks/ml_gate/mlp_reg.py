"""Explicitly seeded Adam reference for scalar synthetic regression."""

import math
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from .coupled import pearson, r2
from .tasks import Data, subrng


@dataclass(frozen=True)
class MLPConfig:
    width: int = 512
    batch_size: int = 128
    learning_rates: tuple[float, ...] = (1e-3, 3e-3)
    epochs: int = 300
    patience: int = 30
    weight_decay: float = 0.0


def mlp_config(smoke: bool) -> MLPConfig:
    return MLPConfig(width=16, epochs=3) if smoke else MLPConfig()


def build_mlp(d: int, n: int, seed: int) -> nn.Sequential:
    with torch.random.fork_rng(devices=[]):
        model = nn.Sequential(
            nn.Linear(d, n, device="meta", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(n, n, device="meta", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(n, 1, device="meta", dtype=torch.float32),
        ).to_empty(device="cpu")
    rng = subrng(seed, "mlp_init")
    with torch.no_grad():
        for layer in model:
            if isinstance(layer, nn.Linear):
                bound = 1 / math.sqrt(layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=rng)
                layer.bias.uniform_(-bound, bound, generator=rng)
    return model


def fit_mlp(data: Data, seed: int, config: MLPConfig) -> dict:
    x, y = data.train.x.float(), data.train.y.float()
    xv, yv = data.val.x.float(), data.val.y.float()
    xt, yt = data.test.x.float(), data.test.y.float()
    best = None
    best_mse = float("inf")
    timings = []
    for lr in config.learning_rates:
        start = perf_counter()
        model = build_mlp(x.shape[1], config.width, seed)
        optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config.weight_decay)
        rng = subrng(seed, "mlp_batch")
        local_mse = float("inf")
        for epoch in range(1, config.epochs + 1):
            for idx in torch.randperm(len(x), generator=rng).split(config.batch_size):
                optim.zero_grad(set_to_none=True)
                (model(x[idx]) - y[idx]).square().mean().backward()
                optim.step()
            with torch.no_grad():
                mse = (model(xv) - yv).square().mean().item()
            if mse < local_mse:
                local_mse, best_epoch = mse, epoch
                state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
            elif epoch - best_epoch >= config.patience:
                break
        model.load_state_dict(state)
        seconds = perf_counter() - start
        timings.append({"lr": lr, "fit_seconds": seconds, "epochs": epoch})
        if local_mse < best_mse:
            best_mse = local_mse
            with torch.no_grad():
                pred = model(xt)
                best = {
                    "lr": lr,
                    "fit_seconds": seconds,
                    "epochs": epoch,
                    "best_epoch": best_epoch,
                    "validation_r2": r2(model(xv), yv),
                    "test_r2": r2(pred, yt),
                    "h_correlation": None if data.test.h is None else pearson(pred, data.test.h),
                }
    return {**best, "candidates": timings}
