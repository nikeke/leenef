"""Batch squared-loss gated regression with fixed raw-input gates."""

from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor

from leenef.solvers import solve_regularized_normal_equations

from .coupled import fold_indices, pearson, r2
from .tasks import DTYPE, Data, subrng


@dataclass(frozen=True)
class GatedConfig:
    widths: tuple[int, ...] = (128, 128, 1)
    hyperplanes: int = 2
    folds: int = 5
    alphas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
    crossfit: str = "per-level, not nested"


def gated_config(smoke: bool) -> GatedConfig:
    return GatedConfig(widths=(8, 8, 1), folds=2) if smoke else GatedConfig()


def gate_codes(xs: tuple[Tensor, ...], n: int, h: int, rng: torch.Generator) -> list[Tensor]:
    d = xs[0].shape[1]
    W = torch.randn((n * h, d), dtype=DTYPE, generator=rng)
    W = torch.nn.functional.normalize(W, eps=0)
    idx = torch.randint(len(xs[0]), (n * h,), generator=rng)
    b = -(W * xs[0][idx]).sum(dim=1)
    bits = 1 << torch.arange(h)
    return [
        torch.cat(
            [
                ((torch.addmm(b, u, W.T).reshape(len(u), n, h) > 0) * bits).sum(dim=2)
                for u in x.split(512)
            ]
        )
        for x in xs
    ]


def add_intercept(pred: Tensor) -> Tensor:
    return torch.cat((pred, pred.new_ones((len(pred), 1))), dim=1)


def gated_statistics(P: Tensor, y: Tensor, gates: Tensor, contexts: int) -> tuple[Tensor, Tensor]:
    p, n = P.shape[1], gates.shape[1]
    gram = P.new_zeros((n * contexts, p * p))
    cross = P.new_zeros((n * contexts, p))
    chunk = max(1, min(512, (32 * 1024**2) // (P.element_size() * p * p)))
    for u, t, code in zip(P.split(chunk), y.split(chunk), gates.split(chunk), strict=True):
        gate = torch.nn.functional.one_hot(code, contexts).flatten(1).to(P.dtype)
        outer = (u[:, :, None] * u[:, None, :]).flatten(1)
        gram.addmm_(gate.T, outer)
        cross.addmm_(gate.T, u * t)
    return gram.view(n, contexts, p, p), cross.view(n, contexts, p, 1)


def gated_weights(gram: Tensor, cross: Tensor, alpha: float) -> Tensor:
    weights = solve_regularized_normal_equations(gram, cross, alpha=(alpha, "trace"))
    return weights.squeeze(-1).masked_fill((gram[..., -1, -1] == 0).unsqueeze(-1), 0)


def gated_predict(P: Tensor, gates: Tensor, weights: Tensor) -> Tensor:
    idx = torch.arange(gates.shape[1])
    return torch.cat(
        [
            torch.einsum("bp,bnp->bn", u, weights[idx, code])
            for u, code in zip(P.split(512), gates.split(512), strict=True)
        ]
    )


def fit_gated(data: Data, seed: int, config: GatedConfig) -> dict:
    xs = (data.train.x, data.val.x, data.test.x)
    y, yv, yt = data.train.y, data.val.y, data.test.y
    splits = [held for _, held in fold_indices(len(y), config.folds, seed)]
    codes = [
        gate_codes(xs, n, config.hyperplanes, subrng(seed, "gln", layer, n))
        for layer, n in enumerate(config.widths)
    ]
    contexts = 1 << config.hyperplanes
    best = None
    best_mse = float("inf")
    timings = []
    for alpha in config.alphas:
        start = perf_counter()
        pt, pv, ps = xs
        for gt, gv, gs in codes:
            Pt, Pv, Ps = (add_intercept(p) for p in (pt, pv, ps))
            stats = [gated_statistics(Pt[held], y[held], gt[held], contexts) for held in splits]
            gram, cross = stats[0][0].clone(), stats[0][1].clone()
            for fold_gram, fold_cross in stats[1:]:
                gram.add_(fold_gram)
                cross.add_(fold_cross)
            weights = gated_weights(gram, cross, alpha)
            pv, ps = gated_predict(Pv, gv, weights), gated_predict(Ps, gs, weights)
            pt = Pt.new_empty(gt.shape)
            for held, (fold_gram, fold_cross) in zip(splits, stats, strict=True):
                weights = gated_weights(gram - fold_gram, cross - fold_cross, alpha)
                pt[held] = gated_predict(Pt[held], gt[held], weights)

        seconds = perf_counter() - start
        timings.append({"alpha": alpha, "fit_seconds": seconds})
        mse = (pv - yv).square().mean().item()
        if mse < best_mse:
            best_mse = mse
            best = {
                "alpha": alpha,
                "fit_seconds": seconds,
                "validation_r2": r2(pv, yv),
                "test_r2": r2(ps, yt),
                "oof_train_r2": r2(pt, y),
                "h_correlation": None if data.test.h is None else pearson(ps, data.test.h),
            }
    return {**best, "candidates": timings}
