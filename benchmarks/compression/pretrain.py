"""Fit CT-3 banks and decoder priors using training streams only."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

from leenef import NEFLayer
from leenef.selection import prune_from_stats
from leenef.solvers import regularization_strength, solve_from_normal_equations

from .quantization import UniformQuantizer
from .turnover import (
    Bank,
    BlockConfig,
    DecoderStats,
    Moments,
    _rng,
    append_mutation,
    score_blocks,
)

CHUNK = 32768
ROW_LIMIT = 300_000
CENTER_COUNT = 1000


def lag_rows(
    streams: Iterable[Tensor], grid: UniformQuantizer, window: int
) -> tuple[Tensor, Tensor]:
    xs, ys = [], []
    for symbols in streams:
        if len(symbols) <= window:
            raise ValueError("training stream must be longer than its lag window")
        values = grid.reconstruct(symbols)
        xs.append(values[:-1].unfold(0, window, 1))
        ys.append(values[window:, None])
    return torch.cat(xs), torch.cat(ys)


def _random_layer(x: Tensor, width: int, seed: int, domain: str) -> NEFLayer:
    indices = torch.randint(len(x), (CENTER_COUNT,), generator=_rng(seed, f"{domain}:centers:0"))
    return NEFLayer(
        x.shape[1], width, 1, centers=x[indices], rng=_rng(seed, f"{domain}:bank")
    ).double()


def _normal_equations(
    encode: Callable[[Tensor], Tensor],
    x: Tensor,
    y: Tensor,
    width: int,
    indices: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    gram = x.new_zeros((width, width))
    cross = x.new_zeros((width, 1))
    n = len(x) if indices is None else len(indices)
    for lo in range(0, n, CHUNK):
        rows = slice(lo, lo + CHUNK) if indices is None else indices[lo : lo + CHUNK]
        features = encode(x[rows])
        gram.addmm_(features.T, features)
        cross.addmm_(features.T, y[rows])
    return gram, cross


def _round_moments(
    layer: NEFLayer, x: Tensor, y: Tensor, seed: int, turn: int
) -> tuple[Tensor, Tensor]:
    indices = None
    if len(x) > ROW_LIMIT:
        indices = torch.randperm(len(x), generator=_rng(seed, f"pretrain:rows:{turn}"))[:ROW_LIMIT]
    return _normal_equations(layer.encode, x, y, layer.n_neurons, indices)


@torch.no_grad()
def select_banks(
    x: Tensor,
    y: Tensor,
    *,
    seed: int,
    width: int,
    alpha: float,
    checkpoints: tuple[int, ...],
    rho: float = 0.3,
    checkpoint: Callable[[int, Bank], None],
    resume: tuple[int, Bank] | None = None,
    progress: Callable[[int], None] | None = None,
) -> None:
    layer = _random_layer(x, width, seed, "pretrain")
    start = 0
    if resume is not None:
        start, bank = resume
        bank.load_into(layer)
    elif 0 in checkpoints:
        checkpoint(0, Bank.from_layer(layer))
    for turn in range(start + 1, max(checkpoints) + 1):
        center_rng = _rng(seed, f"pretrain:centers:{turn}")
        centers = x[torch.randint(len(x), (CENTER_COUNT,), generator=center_rng)]
        append_mutation(layer, width, centers, seed, turn, rho, domain="pretrain:")
        gram, cross = _round_moments(layer, x, y, seed, turn)
        keep = prune_from_stats(
            gram, cross, width, alpha=(alpha, "trace"), method="downdate", drop_fraction=0.1
        )
        layer.prune(keep)
        if turn in checkpoints:
            checkpoint(turn, Bank.from_layer(layer))
        if progress is not None:
            progress(turn)


def decoder_prior(
    streams: Iterable[Tensor], grid: UniformQuantizer, cfg: BlockConfig, bank: Bank
) -> DecoderStats:
    sums: DecoderStats | None = None

    def add(a: Moments, b: Moments) -> Moments:
        return Moments(a.gram + b.gram, a.cross + b.cross, a.rows + b.rows)

    for stream in streams:
        stats = score_blocks(stream, grid, cfg, initial_bank=bank, capture_stats=True).stats
        assert stats is not None
        sums = (
            stats
            if sums is None
            else DecoderStats(add(sums.mean, stats.mean), add(sums.variance, stats.variance))
        )
    if sums is None:
        raise ValueError("decoder prior needs at least one training stream")

    def scale(col: Moments) -> Moments:
        return Moments(
            col.gram.div(col.rows).mul_(1000), col.cross.div(col.rows).mul_(1000), col.rows
        )

    return DecoderStats(scale(sums.mean), scale(sums.variance))


@dataclass(frozen=True)
class GradientRecipe:
    rate: float
    epochs: int
    batch: int = 1024
    resolve_every: int = 200
    polish_steps: int = 500


def _fold_bank(weight: Tensor, bias: Tensor, mean: Tensor, scale: Tensor) -> Bank:
    raw_weight = weight / scale
    gain = raw_weight.norm(dim=1)
    if not torch.isfinite(gain).all() or not (gain > 0).all():
        raise FloatingPointError("cannot fold degenerate gradient bank")
    bias = bias - mean * raw_weight.sum(dim=1)
    if not torch.isfinite(bias).all():
        raise FloatingPointError("cannot fold a nonfinite gradient bias")
    return Bank(raw_weight / gain[:, None], bias, gain)


def gradient_bank(
    x: Tensor,
    y: Tensor,
    *,
    width: int,
    alpha: float,
    seed: int,
    recipe: GradientRecipe,
    progress: Callable[[str, int], None] | None = None,
) -> Bank:
    mean, scale = x.mean(), x.std(correction=0)
    if not 0 < float(scale) < math.inf:
        raise FloatingPointError("gradient comparator needs finite, nonconstant lags")
    x = (x - mean) / scale
    layer = _random_layer(x, width, seed, "bp")
    weight = (layer.gain[:, None] * layer.encoders).requires_grad_()
    bias = layer.bias.clone().requires_grad_()
    policy = (alpha, "trace")

    def encode(lags: Tensor) -> Tensor:
        return (lags @ weight.T + bias).abs()

    @torch.no_grad()
    def readout() -> tuple[Tensor, Tensor]:
        gram, cross = _normal_equations(encode, x, y, width)
        dec = solve_from_normal_equations(gram, cross, alpha=policy)
        if not torch.isfinite(dec).all():
            raise FloatingPointError("nonfinite gradient-comparator readout")
        return dec, regularization_strength(gram, alpha=policy)

    dec = readout()[0].requires_grad_()
    opt = torch.optim.Adam(
        [{"params": [weight, bias]}, {"params": [dec], "lr": 10 * recipe.rate}],
        lr=recipe.rate,
    )
    steps = recipe.epochs * math.ceil(len(x) / recipe.batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = _rng(seed, "bp:shuffle")
    step = 0
    for epoch in range(1, recipe.epochs + 1):
        for indices in torch.randperm(len(x), generator=rng).split(recipe.batch):
            opt.zero_grad(set_to_none=True)
            (encode(x[indices]) @ dec - y[indices]).square().mean().backward()
            opt.step()
            schedule.step()
            step += 1
            if step % recipe.resolve_every == 0:
                with torch.no_grad():
                    dec.copy_(readout()[0])
                opt.state.pop(dec)
        if progress is not None:
            progress("adam", epoch)

    if recipe.polish_steps:
        polish = torch.optim.LBFGS(
            [weight, bias],
            max_iter=1,
            max_eval=26,  # Initial closure plus PyTorch's standard line-search budget.
            history_size=20,
            line_search_fn="strong_wolfe",
            tolerance_change=0,
            tolerance_grad=0,
        )

        cached: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
        previous = math.inf
        converged = False
        first = True

        def closure() -> Tensor:
            nonlocal first, converged
            polish.zero_grad(set_to_none=True)
            for w, b, objective, dw, db in reversed(cached):
                if torch.equal(weight, w) and torch.equal(bias, b):
                    weight.grad, bias.grad = dw.clone(), db.clone()
                    break
            else:
                read, strength = readout()
                objective = strength * read.square().sum() / len(x)
                # The detached solve and ridge give the registered envelope gradient.
                for lo in range(0, len(x), CHUNK):
                    hi = min(lo + CHUNK, len(x))
                    loss = (encode(x[lo:hi]) @ read - y[lo:hi]).square().sum() / len(x)
                    loss.backward()
                    objective.add_(loss.detach())
                dw, db = weight.grad, bias.grad
                assert dw is not None and db is not None
                if not all(torch.isfinite(v).all() for v in (objective, dw, db)):
                    raise FloatingPointError("nonfinite L-BFGS objective or gradient")
                cached.append((weight.detach().clone(), bias.detach().clone(), objective, dw, db))
            if first:
                # Keep only the current point and the trials of the upcoming line search.
                cached[:] = [(weight.detach().clone(), bias.detach().clone(), objective, dw, db)]
                first = False
                converged = (
                    math.isfinite(previous) and previous - float(objective) <= 1e-9 * previous
                )
                if converged:
                    weight.grad = torch.zeros_like(weight)
                    bias.grad = torch.zeros_like(bias)
            return objective

        for iteration in range(1, recipe.polish_steps + 1):
            first = True
            previous_loss = float(polish.step(closure))
            if converged:
                break
            if progress is not None:
                progress("lbfgs", iteration)
            previous = previous_loss
    with torch.no_grad():
        return _fold_bank(weight, bias, mean, scale)
