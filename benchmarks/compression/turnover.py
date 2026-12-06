"""Blockwise, causal predictors for the compression turnover panels."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor

from leenef import NEFLayer, make_encoders
from leenef.selection import prune_from_stats
from leenef.solvers import solve_from_normal_equations

from .baselines import _validate_stream
from .prequential import PrequentialResult
from .quantization import UniformQuantizer

Method = Literal["fixed", "turnover", "randkeep", "refresh", "recenter", "ar", "ar2"]
_TURNOVER = ("turnover", "randkeep")
_REFRESH = ("refresh", "recenter")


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
    candidates: int | None = None
    early_until: int = 0
    early_period: int = 200
    replay_window: int | None = None
    freeze_after: int | None = None
    refresh_after: int = 4000
    variance_alpha: float | None = None
    replay_chunk: int | None = None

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
        if self.method not in ("fixed", *_TURNOVER, *_REFRESH, "ar", "ar2"):
            raise ValueError(f"unknown method {self.method!r}")
        for name in ("candidates", "replay_window", "replay_chunk"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        if type(self.early_until) is not int or self.early_until < 0:
            raise ValueError("early_until must be a nonnegative integer")
        for name in ("early_until", "early_period", "freeze_after", "refresh_after"):
            if (name.startswith("early") and not self.early_until) or (
                name == "refresh_after" and self.method not in _REFRESH
            ):
                continue
            value = getattr(self, name)
            if value is None:
                continue
            if type(value) is not int or value < 1 or value % self.block:
                raise ValueError(f"{name} must be a positive multiple of block")
        if self.method not in _TURNOVER and (
            self.early_until
            or any(v is not None for v in (self.candidates, self.replay_window, self.freeze_after))
        ):
            raise ValueError("turnover options require a turnover method")
        if self.history is not None and (
            self.variance_alpha is not None
            or self.replay_window is not None
            or self.method in _REFRESH
        ):
            raise ValueError(
                "rolling history cannot be combined with variance, refresh or replay windows"
            )
        if self.replay_window is not None and self.replay_window < self.block:
            raise ValueError("replay_window must cover at least one block")
        if self.variance_alpha is not None and (
            not math.isfinite(self.variance_alpha) or self.variance_alpha <= 0
        ):
            raise ValueError("variance_alpha must be finite and positive")


@dataclass(frozen=True)
class BlockResult:
    scores: PrequentialResult
    retained: dict[int, Tensor]
    replay_rows: int
    factorizations: dict[int, int]
    floor_hits: int
    variance_factorizations: dict[int, int] = field(default_factory=dict)
    variance_replay_rows: int = 0
    refreshes: int = 0
    max_replay_feature_elements: int = 0


def _mixed_bits(grid: UniformQuantizer, symbols: Tensor, mean: Tensor, variance: Tensor) -> Tensor:
    uniform = variance.new_tensor(-(10 + grid.n_bits) * math.log(2))
    weighted = grid.gaussian_log_prob(symbols, mean, variance) + math.log1p(-(2**-10))
    return -torch.logaddexp(weighted, uniform) / math.log(2)


@torch.no_grad()
def score_blocks(
    symbols: Tensor,
    grid: UniformQuantizer,
    cfg: BlockConfig,
    *,
    block_finished: Callable[[int], None] | None = None,
) -> BlockResult:
    _validate_stream(symbols)
    reconstructed = grid.reconstruct(symbols)
    n_prefix = min(len(symbols), cfg.window + cfg.warmup)
    bits = torch.full((len(symbols),), grid.n_bits, dtype=torch.float64)
    mean = torch.empty(len(symbols) - n_prefix, dtype=torch.float64)
    variance = torch.empty_like(mean)
    retained: dict[int, Tensor] = {}
    factorizations: Counter[int] = Counter()
    variance_factorizations: Counter[int] = Counter()
    replay_rows = variance_replay_rows = floor_hits = refreshes = max_replay_features = turn = 0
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

    def moments(
        start: int, stop: int, labels: Tensor, *, chunk: int | None = None
    ) -> tuple[Tensor, Tensor]:
        nonlocal max_replay_features
        end = stop if chunk is None else min(start + chunk, stop)
        features = encode(x[start:end])
        gram = features.T @ features
        cross = features.T @ labels[start:end, None]
        if chunk is not None:
            max_replay_features = max(max_replay_features, features.numel())
            for lo in range(end, stop, chunk):
                hi = min(lo + chunk, stop)
                features = encode(x[lo:hi])
                gram.addmm_(features.T, features)
                cross.addmm_(features.T, labels[lo:hi, None])
        return gram, cross

    alpha = (cfg.alpha, "trace")
    gram, cross = moments(0, cfg.warmup, y)
    variance_alpha = (cfg.variance_alpha, "trace") if cfg.variance_alpha is not None else None
    log_errors = y.new_empty(len(y)) if variance_alpha is not None else None
    var_gram = var_cross = None
    state = cfg.initial_variance
    floor = grid.delta**2 / 12
    if variance_alpha is not None:
        log_floor, log_ceiling = math.log(floor) - 3, math.log(state) + 6
        if log_floor > log_ceiling:
            raise ValueError("variance shape clipping bounds are reversed")
    for start in range(cfg.warmup, len(x), cfg.block):
        stop = min(start + cfg.block, len(x))
        coeff = solve_from_normal_equations(gram, cross, alpha=alpha)
        factorizations[len(gram)] += 1
        features = encode(x[start:stop])
        predict = (features @ coeff).flatten()
        target = y[start:stop]
        scales = []
        errors = (target - predict).square()
        # EWMA is scalar and strictly lagged; cell masses are evaluated in a batch.
        if variance_alpha is not None and var_gram is not None and var_cross is not None:
            log_coeff = solve_from_normal_equations(var_gram, var_cross, alpha=variance_alpha)
            variance_factorizations[len(var_gram)] += 1
            shapes = (features @ log_coeff).flatten().clamp(log_floor, log_ceiling).exp()
            for error_sq, shape in zip(errors.tolist(), shapes.tolist(), strict=True):
                floor_hits += state * shape < floor
                scales.append(max(state * shape, floor))
                state = 0.99 * state + 0.01 * (error_sq / shape)
        else:
            for error_sq in errors.tolist():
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
            if block_finished is not None:
                block_finished(cfg.window + stop)
            break

        if log_errors is not None:
            log_errors[start:stop] = (errors + floor).log()
        scored = stop - cfg.warmup
        first = 0 if cfg.history is None else max(0, stop - cfg.history)
        period = cfg.early_period if scored <= cfg.early_until else cfg.period
        bank_changed = False
        if (
            layer is not None
            and cfg.method in _TURNOVER
            and scored % period == 0
            and (cfg.freeze_after is None or scored <= cfg.freeze_after)
        ):
            turn += 1
            candidates = cfg.width if cfg.candidates is None else cfg.candidates
            proposals = make_encoders(
                candidates, cfg.window, rng=_rng(cfg.model_seed, f"directions:{turn}")
            )
            layer.grow(
                proposals,
                centers=x[max(first, stop - cfg.period) : stop],
                rng=_rng(cfg.model_seed, f"centers_gains:{turn}"),
            )
            if cfg.replay_window is not None:
                first = max(0, stop - cfg.replay_window)
            gram, cross = moments(first, stop, y, chunk=cfg.replay_chunk)
            replay_rows += stop - first
            if cfg.method == "turnover":
                keep = prune_from_stats(
                    gram, cross, cfg.width, alpha=alpha, method="downdate", drop_fraction=0.1
                )
            else:
                rng = _rng(cfg.model_seed, f"retention:{turn}")
                keep = torch.randperm(cfg.width + candidates, generator=rng)
                keep = keep[: cfg.width].sort().values
            layer.prune(keep)
            gram, cross = gram[keep[:, None], keep], cross[keep]
            retained[cfg.window + stop] = keep
            bank_changed = True
        elif layer is not None and cfg.method in _REFRESH and scored == cfg.refresh_after:
            rng = _rng(cfg.model_seed, "refresh:centers_gains")
            if cfg.method == "refresh":
                directions = make_encoders(
                    cfg.width, cfg.window, rng=_rng(cfg.model_seed, "refresh:directions")
                )
                layer.grow(directions, centers=x[:stop], rng=rng)
                layer.prune(torch.arange(cfg.width, 2 * cfg.width))
            else:
                indices = torch.randint(stop, (cfg.width,), generator=rng)
                layer.bias.copy_(-layer.gain * (x[indices] * layer.encoders).sum(dim=1))
            gram, cross = moments(first, stop, y, chunk=cfg.replay_chunk)
            replay_rows += stop - first
            refreshes += 1
            bank_changed = True
        elif cfg.history is not None:
            gram, cross = moments(first, stop, y, chunk=cfg.replay_chunk)
            replay_rows += stop - first
        else:
            gram.addmm_(features.T, features)
            cross.addmm_(features.T, target[:, None])
        if log_errors is not None:
            if bank_changed:
                begin = max(first, cfg.warmup)
                var_gram, var_cross = moments(begin, stop, log_errors, chunk=cfg.replay_chunk)
                variance_replay_rows += stop - begin
            elif var_gram is None:
                var_gram = features.T @ features
                var_cross = features.T @ log_errors[start:stop, None]
            else:
                assert var_cross is not None
                var_gram.addmm_(features.T, features)
                var_cross.addmm_(features.T, log_errors[start:stop, None])
        if block_finished is not None:
            block_finished(cfg.window + stop)

    return BlockResult(
        PrequentialResult(bits, mean, variance),
        retained,
        replay_rows,
        dict(factorizations),
        floor_hits,
        dict(variance_factorizations),
        variance_replay_rows,
        refreshes,
        max_replay_features,
    )
