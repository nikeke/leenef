"""Blockwise, causal predictors used by the CT-1 ideal-codelength panel."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from leenef import NEFLayer, make_encoders
from leenef.selection import prune_from_stats
from leenef.solvers import solve_from_normal_equations

from .baselines import _validate_stream
from .prequential import PrequentialResult
from .quantization import UniformQuantizer

Method = Literal["fixed", "turnover", "randkeep", "ar", "ar2"]


def sub_seed(seed: int, domain: str) -> int:
    digest = hashlib.sha256(f"ct1:{seed}:{domain}".encode()).digest()
    # CPU Torch seeds use the low 32 bits.
    return int.from_bytes(digest[:4], "little")


def _rng(seed: int, domain: str) -> torch.Generator:
    return torch.Generator().manual_seed(sub_seed(seed, domain))


@dataclass(frozen=True)
class BlockConfig:
    window: int
    width: int
    alpha: float
    initial_variance: float
    model_seed: int
    method: Method
    bank_width: int = 1600
    warmup: int = 500
    block: int = 100
    period: int = 1000
    history: int | None = None

    def __post_init__(self) -> None:
        for name in ("window", "width", "bank_width", "warmup", "block", "period"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width > self.bank_width or self.period % self.block:
            raise ValueError("width must fit the bank, and period must be a multiple of block")
        if self.history is not None and self.history < max(self.warmup, self.block):
            raise ValueError("history must cover at least one block and the warmup")
        for value in (self.alpha, self.initial_variance):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("alpha and initial_variance must be finite and positive")
        if self.method not in ("fixed", "turnover", "randkeep", "ar", "ar2"):
            raise ValueError(f"unknown method {self.method!r}")


@dataclass(frozen=True)
class BlockResult:
    scores: PrequentialResult
    retained: dict[int, Tensor]
    replay_rows: int
    factorizations: dict[int, int]
    floor_hits: int


def _mixed_bits(grid: UniformQuantizer, symbols: Tensor, mean: Tensor, variance: Tensor) -> Tensor:
    uniform = variance.new_tensor(-(10 + grid.n_bits) * math.log(2))
    weighted = grid.gaussian_log_prob(symbols, mean, variance) + math.log1p(-(2**-10))
    return -torch.logaddexp(weighted, uniform) / math.log(2)


@torch.no_grad()
def score_blocks(symbols: Tensor, grid: UniformQuantizer, cfg: BlockConfig) -> BlockResult:
    _validate_stream(symbols)
    reconstructed = grid.reconstruct(symbols)
    n_prefix = min(len(symbols), cfg.window + cfg.warmup)
    bits = torch.full((len(symbols),), grid.n_bits, dtype=torch.float64)
    mean = torch.empty(len(symbols) - n_prefix, dtype=torch.float64)
    variance = torch.empty_like(mean)
    retained: dict[int, Tensor] = {}
    factorizations: Counter[int] = Counter()
    replay_rows = floor_hits = 0
    if not mean.numel():
        return BlockResult(PrequentialResult(bits, mean, variance), retained, 0, {}, 0)

    x = reconstructed[:-1].unfold(0, cfg.window, 1)
    y = reconstructed[cfg.window :]
    layer = None
    pairs = torch.triu_indices(cfg.window, cfg.window) if cfg.method == "ar2" else None
    if cfg.method not in ("ar", "ar2"):
        layer = NEFLayer(
            cfg.window,
            cfg.bank_width,
            1,
            gain=(0.5, 2.0),
            rng=_rng(cfg.model_seed, "initial_bank"),
            centers=x[: cfg.warmup],
        ).double()
        layer.prune(torch.arange(cfg.width))

    def encode(windows: Tensor) -> Tensor:
        if layer is not None:
            return layer.encode(windows)
        intercept = windows.new_ones((len(windows), 1))
        if pairs is None:
            return torch.cat((intercept, windows), dim=1)
        square = windows[:, pairs[0]] * windows[:, pairs[1]]
        return torch.cat((intercept, windows, square), dim=1)

    def moments(start: int, stop: int) -> tuple[Tensor, Tensor]:
        features = encode(x[start:stop])
        return features.T @ features, features.T @ y[start:stop, None]

    alpha = (cfg.alpha, "trace")
    gram, cross = moments(0, cfg.warmup)
    state = cfg.initial_variance
    floor = grid.delta**2 / 12
    for start in range(cfg.warmup, len(x), cfg.block):
        stop = min(start + cfg.block, len(x))
        coeff = solve_from_normal_equations(gram, cross, alpha=alpha)
        factorizations[len(gram)] += 1
        features = encode(x[start:stop])
        predict = (features @ coeff).flatten()
        target = y[start:stop]
        scales = []
        # EWMA is scalar and strictly lagged; cell masses are evaluated in a batch.
        for error_sq in (target - predict).square().tolist():
            floor_hits += state < floor
            scales.append(max(state, floor))
            state = 0.99 * state + 0.01 * error_sq
        if not math.isfinite(state):
            raise FloatingPointError("nonfinite prediction error variance")
        var = variance.new_tensor(scales)
        token_slice = slice(cfg.window + start, cfg.window + stop)
        bits[token_slice] = _mixed_bits(grid, symbols[token_slice], predict, var)
        mean[start - cfg.warmup : stop - cfg.warmup] = predict
        variance[start - cfg.warmup : stop - cfg.warmup] = var
        if stop == len(x):
            break

        scored = stop - cfg.warmup
        first = 0 if cfg.history is None else max(0, stop - cfg.history)
        if layer is not None and cfg.method != "fixed" and scored % cfg.period == 0:
            turn = scored // cfg.period
            proposals = make_encoders(
                cfg.width, cfg.window, rng=_rng(cfg.model_seed, f"directions:{turn}")
            )
            layer.grow(
                proposals,
                centers=x[max(first, stop - cfg.period) : stop],
                rng=_rng(cfg.model_seed, f"centers_gains:{turn}"),
            )
            gram, cross = moments(first, stop)
            replay_rows += stop - first
            if cfg.method == "turnover":
                keep = prune_from_stats(
                    gram, cross, cfg.width, alpha=alpha, method="downdate", drop_fraction=0.1
                )
            elif cfg.method == "randkeep":
                rng = _rng(cfg.model_seed, f"retention:{turn}")
                keep = torch.randperm(2 * cfg.width, generator=rng)[: cfg.width].sort().values
            else:
                raise AssertionError(f"unexpected turnover method {cfg.method}")
            layer.prune(keep)
            gram, cross = gram[keep[:, None], keep], cross[keep]
            retained[cfg.window + stop] = keep
        elif cfg.history is not None:
            gram, cross = moments(first, stop)
            replay_rows += stop - first
        else:
            gram.addmm_(features.T, features)
            cross.addmm_(features.T, target[:, None])

    return BlockResult(
        PrequentialResult(bits, mean, variance),
        retained,
        replay_rows,
        dict(factorizations),
        floor_hits,
    )
