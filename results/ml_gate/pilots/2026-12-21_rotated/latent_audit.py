"""Evaluation-only probes for teacher latents in frozen survivor representations."""

from dataclasses import replace

import growth as g
import torch
from run_compose import FAMILIES

CHUNK = 4000
# For the three single-latent links, duplicate h so all tasks can share a batched solve.
COLUMNS = ((0, 0), (0, 0), (0, 0), (1, 2))
HIDDEN_ROWS = 2 * len(COLUMNS)


def _latents(teacher, x):
    values = torch.stack((teacher.latents(x), teacher.latents(x @ teacher.rotation)))
    values = (values / teacher.scale)[..., list(COLUMNS)]
    return values.permute(0, 2, 1, 3).flatten(0, 1)


def _representations(raw, signals):
    yield "bank", raw
    for size, signal in signals.items():
        core = raw[:, :size]
        parts = signal.components(core)
        yield f"core_{size}", core
        yield f"parts_{size}", parts
        yield f"whole_{size}", parts.sum(1, keepdim=True)


def _fit(raw, truth, signals):
    # Center on calibration to fit the intercept without regularizing it.
    target_mean = truth.mean(1, keepdim=True)
    target = truth - target_mean
    fits = {}
    for name, features in _representations(raw, signals):
        scale, center = torch.std_mean(features, dim=2, correction=0, keepdim=True)
        # An absent activation type contributes an all-zero column.
        scale = torch.where(scale > 0, scale, 1.0)
        values = (features - center) / scale
        weights = g.solve_from_normal_equations(values @ values.mT, values @ target, alpha=g.ALPHA)
        weights = weights / scale
        fits[name] = weights, target_mean - center.mT @ weights
    return fits


@torch.no_grad()
def audit(models, teacher, calibration, test, cores):
    """Fit Light probes on calibration and report clean test R² in family order."""
    hidden = slice(-HIDDEN_ROWS, None)
    units = models["checkpoint"].bank.units[hidden]
    signals = {}
    for size in cores:
        signal = models[f"parts_{size}"].signal
        signals[size] = replace(
            signal,
            center=signal.center[hidden],
            scale=signal.scale[hidden],
            weights=signal.weights[hidden],
            covariance=signal.covariance[hidden],
        )

    raw = units.new_empty((*units.shape[:2], len(calibration)))
    for buffer, chunk in zip(raw.split(CHUNK, -1), calibration.split(CHUNK), strict=True):
        buffer.copy_(g.activities(units, chunk))
    fits = _fit(raw, _latents(teacher, calibration), signals)
    del raw, buffer

    truth = _latents(teacher, test)
    total = (truth - truth.mean(1, keepdim=True)).square().sum(1)
    errors = {name: torch.zeros_like(total) for name in fits}
    for chunk, target in zip(test.split(CHUNK), truth.split(CHUNK, 1), strict=True):
        for name, features in _representations(g.activities(units, chunk), signals):
            weights, intercept = fits[name]
            errors[name] += (features.mT @ weights + intercept - target).square().sum(1)

    scores = torch.stack([(1 - error / total).mean(1) for error in errors.values()])
    if not scores.isfinite().all():
        raise ArithmeticError("nonfinite latent audit score")
    empty_rows = [{} for _ in range(len(FAMILIES) - HIDDEN_ROWS)]
    return empty_rows + [dict(zip(fits, row, strict=True)) for row in scores.T.tolist()]
