"""Absolute-value layers with analytic metrics and nested cross-fitting."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor

from leenef.solvers import inverse_from_normal_equations, solve_regularized_normal_equations

from .tasks import DTYPE, Data, subrng

ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
S_ARMS = ("S-1000", "S-2000", "S-4000", "S-8000")
ARMS = (
    *S_ARMS,
    "A",
    "B",
    "B-loo",
    "B-e-lo",
    "B-e-hi",
    "A+B",
    "AB",
    "AB-loo",
    "A-oracle",
    "B-oracle",
    "AB-oracle",
    "G",
    "MLP",
)
CHUNK = 512


@dataclass(frozen=True)
class StackConfig:
    width: int
    updates: tuple[int, ...]
    crossfit: str = "kfold"
    folds: int = 5
    rho: float = 1.0
    learned_x: bool = False
    oracle_x: bool = False
    oracle_h: bool = False
    alphas: tuple[float, ...] = ALPHAS


def stack_config(arm: str, smoke: bool = False) -> StackConfig:
    width = 24 if smoke else 1000
    folds = 2 if smoke else 5
    if arm in S_ARMS:
        return StackConfig(width * (int(arm.split("-")[1]) // 1000), (0,), folds=folds)
    updates, learned_x, oracle_x, oracle_h = {
        "A": ((3,), True, False, False),
        "B": ((0, 0, 0), False, False, False),
        "B-loo": ((0, 0, 0), False, False, False),
        "B-e-lo": ((0, 0, 0), False, False, False),
        "B-e-hi": ((0, 0, 0), False, False, False),
        "A+B": ((2, 0, 0), True, False, False),
        "AB": ((2, 2, 2), True, False, False),
        "AB-loo": ((2, 2, 2), True, False, False),
        "A-oracle": ((0,), False, True, False),
        "B-oracle": ((0, 0), False, False, True),
        "AB-oracle": ((0, 0), False, True, True),
    }[arm]
    return StackConfig(
        width,
        updates,
        "loo" if arm.endswith("-loo") else "kfold",
        folds,
        {"B-e-lo": 1 / 16, "B-e-hi": 16.0}.get(arm, 1.0),
        learned_x,
        oracle_x,
        oracle_h,
    )


def r2(pred: Tensor, y: Tensor) -> float:
    return 1 - ((pred - y).square().sum() / (y - y.mean(dim=0)).square().sum()).item()


def pearson(pred: Tensor, h: Tensor) -> float | None:
    x = pred - pred.mean()
    z = h - h.mean()
    denom = x.norm() * z.norm()
    return (x.mul(z).sum() / denom).item() if denom > 0 else None


def shared_features(seed: int, layer: int, n: int, p: int) -> tuple[Tensor, Tensor, Tensor]:
    scope = (layer, n, p)
    v = torch.randn((n, p), dtype=DTYPE, generator=subrng(seed, "directions", *scope))
    g = torch.rand(n, dtype=DTYPE, generator=subrng(seed, "gains", *scope)).mul_(1.5).add_(0.5)
    c = torch.rand(n, dtype=DTYPE, generator=subrng(seed, "centers", *scope))
    return torch.nn.functional.normalize(v, eps=0), g, c


def metric_root(M: Tensor) -> Tensor:
    vals, vecs = torch.linalg.eigh(M)
    return (vecs * vals.clamp_min(0).sqrt()) @ vecs.T


def encoders(v: Tensor, M: Tensor | None) -> Tensor:
    if M is None:
        return v
    e = v @ metric_root(M)
    norm = e.norm(dim=1, keepdim=True)
    return torch.where(norm > 0, e / torch.where(norm > 0, norm, 1), v)


def covariance(x: Tensor) -> Tensor:
    centered = x - x.mean(dim=0)
    return centered.T @ centered / len(x)


def row_energy(e: Tensor, cov: Tensor) -> Tensor:
    return ((e @ cov) * e).sum(dim=1)


def initial_block_metric(v: Tensor, M_x: Tensor, C_x: Tensor, C_h: Tensor, rho: float) -> Tensor:
    d = len(M_x)
    x = v[:, :d] @ metric_root(M_x)
    h = v[:, d:]
    x_norm, h_norm = x.square().sum(dim=1), h.square().sum(dim=1)
    x_energy, h_energy = row_energy(x, C_x), row_energy(h, C_h)
    if x_energy.sum() <= 0 or h_energy.sum() <= 0:
        raise ValueError("Cannot balance blocks with zero training energy")
    zero = (x_norm == 0) & (h_norm == 0)
    fallback_x = row_energy(v[zero, :d], C_x).sum()
    fallback_h = row_energy(v[zero, d:], C_h).sum()

    def ratio(log_s: float) -> float:
        s = math.exp(log_s)
        norm = (x_norm + s * h_norm).masked_fill(zero, 1)
        return (
            (s * h_energy / norm).sum().add(fallback_h) / (x_energy / norm).sum().add(fallback_x)
        ).item()

    center = math.log(float(x_norm.mean() / h_norm.mean()))
    lo, hi = center - 1, center + 1
    for _ in range(32):
        if ratio(lo) > rho:
            lo -= 4
        elif ratio(hi) < rho:
            hi += 4
        else:
            break
    else:
        raise ValueError(f"Cannot bracket block energy ratio {rho}")
    for _ in range(50):
        mid = (lo + hi) / 2
        if ratio(mid) < rho:
            lo = mid
        else:
            hi = mid
    s = math.exp((lo + hi) / 2)
    return torch.block_diag(M_x, s * torch.eye(len(C_h), dtype=DTYPE))


@dataclass
class AbsFit:
    W: Tensor
    b: Tensor
    D: Tensor
    alpha: float

    def preact(self, x: Tensor) -> Tensor:
        return torch.addmm(self.b, x, self.W.T)

    def predict(self, x: Tensor) -> Tensor:
        return torch.cat([self.preact(u).abs_() @ self.D for u in x.split(CHUNK)])


def gradient_metric(fit: AbsFit, x: Tensor) -> Tensor:
    gram = fit.W.new_zeros((len(fit.W), len(fit.W)))
    for u in x.split(CHUNK):
        s = fit.preact(u).sign_()
        gram.addmm_(s.T, s)
    gram.div_(len(x)).mul_(fit.D @ fit.D.T)
    updated = fit.W.T @ (gram @ fit.W)
    return (updated + updated.T) * 0.5


def loo_prediction(A: Tensor, D: Tensor, P: Tensor, y: Tensor) -> Tensor:
    leverage = ((A @ P) * A).sum(dim=1, keepdim=True)
    return (A @ D - leverage * y) / (1 - leverage).clamp_min_(1e-6)


def fit_layer(
    x: Tensor,
    y: Tensor,
    xv: Tensor,
    yv: Tensor,
    e: Tensor,
    g: Tensor,
    c: Tensor,
    alphas: tuple[float, ...],
    *,
    loo: bool = False,
) -> tuple[AbsFit, Tensor, Tensor | None]:
    W = e * g[:, None]
    b = -(W * x[(c * len(x)).long()]).sum(dim=1)
    gram = x.new_zeros((len(e), len(e)))
    cross = x.new_zeros((len(e), y.shape[1]))
    for u, t in zip(x.split(CHUNK), y.split(CHUNK), strict=True):
        a = torch.addmm(b, u, W.T).abs_()
        gram.addmm_(a.T, a)
        cross.addmm_(a.T, t)
    Ds = [solve_regularized_normal_equations(gram, cross, alpha=(a, "trace")) for a in alphas]
    pv = AbsFit(W, b, torch.cat(Ds, dim=1), alphas[0]).predict(xv)
    pv = pv.reshape(len(xv), len(alphas), y.shape[1])
    best = (pv - yv[:, None]).square().mean(dim=(0, 2)).argmin().item()
    fit = AbsFit(W, b, Ds[best], alphas[best])
    pt = None
    if loo:
        P = inverse_from_normal_equations(gram, alpha=(fit.alpha, "trace"))
        pt = torch.cat(
            [
                loo_prediction(fit.preact(u).abs_(), fit.D, P, t)
                for u, t in zip(x.split(CHUNK), y.split(CHUNK), strict=True)
            ]
        )
    return fit, pv[:, best], pt


def fold_indices(n: int, folds: int, seed: int) -> list[tuple[Tensor, Tensor]]:
    if n < folds:
        raise ValueError(f"Cannot split {n} rows into {folds} nonempty folds")
    splits = torch.randperm(n, generator=subrng(seed, "folds", n)).tensor_split(folds)
    result = []
    for held in splits:
        keep = torch.ones(n, dtype=torch.bool)
        keep[held] = False
        result.append((keep.nonzero().flatten(), held))
    return result


def metric_summary(M: Tensor, d: int, U: Tensor | None) -> dict[str, float | None]:
    eig = torch.linalg.eigvalsh(M).clamp_min_(0)
    total = eig.sum()
    pr = eig / total if total > 0 else eig
    active = pr[pr > 0]
    result = {
        "effective_rank": (-(active * active.log()).sum()).exp().item() if len(active) else 0.0,
        "top_eigenvalue_share": pr[-1].item(),
        "alignment": None,
        "min_alignment": None,
    }
    if U is not None:
        M_x = M[:d, :d]
        denom = M_x.trace()
        if denom > 0:
            in_subspace = U @ M_x @ U.T
            result["alignment"] = (in_subspace.trace() / denom).item()
            result["min_alignment"] = (
                len(U) * torch.linalg.eigvalsh(in_subspace)[0] / denom
            ).item()
    return result


def layer_input(x: Tensor, belief: Tensor | None) -> Tensor:
    return x if belief is None else torch.cat((x, belief), dim=1)


def prefix_predictions(
    stages: list[list[AbsFit]], x: Tensor, h: Tensor | None, *, all_passes: bool = True
) -> list[list[Tensor]]:
    belief = None
    out = []
    for stage in stages:
        u = layer_input(x, belief)
        pred = [fit.predict(u) for fit in (stage if all_passes else stage[-1:])]
        out.append(pred)
        belief = h if h is not None else pred[-1]
    return out


@dataclass
class StackResult:
    stages: list[list[AbsFit]]
    records: list[dict]
    training_inputs: list[Tensor]


def fit_stack(
    data: Data,
    seed: int,
    config: StackConfig,
    *,
    observe_inputs: Callable[[Tensor, int, Tensor], None] | None = None,
) -> StackResult:
    x, y, h = data.train.x, data.train.y, data.train.h
    d = x.shape[1]
    U = data.U
    identity = torch.eye(d, dtype=DTYPE)
    oracle_metric = U.T @ U if config.oracle_x else None
    xv, yv, hv = data.val.x, data.val.y, data.val.h
    xt, yt, ht = data.test.x, data.test.y, data.test.h

    def train(indices: Tensor, depth: int, *, record: bool = False) -> StackResult:
        x_fit, y_fit = x[indices], y[indices]
        h_fit = h[indices] if config.oracle_h else None
        oof_depth = 0 if config.oracle_h else depth - 1
        oof = []
        if config.crossfit == "kfold" and oof_depth:
            oof = [
                [torch.empty_like(y_fit) for _ in range(t + 1 if record else 1)]
                for t in config.updates[:oof_depth]
            ]
            for keep, held in fold_indices(len(indices), config.folds, seed):
                upstream = train(indices[keep], oof_depth)
                predictions = prefix_predictions(
                    upstream.stages,
                    x_fit[held],
                    None if h_fit is None else h_fit[held],
                    all_passes=record,
                )
                for layer_oof, layer_pred in zip(oof, predictions, strict=True):
                    for pass_oof, pass_pred in zip(layer_oof, layer_pred, strict=True):
                        pass_oof[held] = pass_pred

        stages, records, training_inputs = [], [], []
        belief = val_belief = test_belief = None
        M_x = identity
        C_x = covariance(x_fit) if record or depth > 1 else None
        for layer, updates in enumerate(config.updates[:depth]):
            u, uv = layer_input(x_fit, belief), layer_input(xv, val_belief)
            ut = layer_input(xt, test_belief) if record else None
            v, g, c = shared_features(seed, layer, config.width, u.shape[1])
            C_h = covariance(belief) if layer else None
            M = initial_block_metric(v, M_x, C_x, C_h, config.rho) if layer else oracle_metric
            stage = []
            if record:
                training_inputs.append(u)
            if observe_inputs is not None:
                observe_inputs(indices, layer, u)
            feeds_belief = layer < oof_depth
            for pass_index in range(updates + 1):
                start = perf_counter()
                e = encoders(v, M)
                need_loo = config.crossfit == "loo" and feeds_belief
                fit, pv, loo = fit_layer(u, y_fit, uv, yv, e, g, c, config.alphas, loo=need_loo)
                seconds = perf_counter() - start
                stage.append(fit)
                if record:
                    pred_test = fit.predict(ut)
                    pred_oof = (
                        (loo if need_loo else oof[layer][pass_index]) if feeds_belief else None
                    )
                    records.append(
                        {
                            "layer": layer + 1,
                            "pass": pass_index,
                            "alpha": fit.alpha,
                            "fit_seconds": seconds,
                            "validation_r2": r2(pv, yv),
                            "test_r2": r2(pred_test, yt),
                            "oof_train_r2": None if pred_oof is None else r2(pred_oof, y_fit),
                            "energy_x": row_energy(e[:, :d], C_x).mean().item(),
                            "energy_belief": None
                            if C_h is None
                            else row_energy(e[:, d:], C_h).mean().item(),
                            **metric_summary(identity if M is None else M, d, U),
                            "h_correlation": None if ht is None else pearson(pred_test, ht),
                        }
                    )
                if pass_index < updates:
                    M = gradient_metric(fit, u)
            stages.append(stage)
            if layer < depth - 1:
                if config.oracle_h:
                    belief, val_belief, test_belief = h_fit, hv, ht
                else:
                    belief = loo if config.crossfit == "loo" else oof[layer][-1]
                    val_belief = pv
                    test_belief = pred_test if record else None
                if config.oracle_x:
                    M_x = oracle_metric
                elif config.learned_x:
                    M_x = gradient_metric(fit, u)[:d, :d]
        return StackResult(stages, records, training_inputs)

    return train(torch.arange(len(x)), len(config.updates), record=True)
