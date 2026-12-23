"""Fit a scalar index with local feedback and an equal-size random search."""

from dataclasses import dataclass

import fitness as f
import torch

from leenef.solvers import solve_from_normal_equations

ff = f.ff
STARTS = 12
STEPS = 12
CAP = 0.25
FEEDBACK_ALPHA = (1e-3, "trace")
ARMS = ("ridge", "initial", "ridge_path", "guided", "random")


def directions(seed, width):
    """The initial and fresh directions are shared across all tasks of a seed."""
    return torch.randn(
        STARTS - 1 + STARTS * STEPS,
        width,
        dtype=f.fd.u.p.DTYPE,
        generator=f.fd.u.p.subrng(seed, "scalar_feedback_directions"),
    )


def unit_index(a, w):
    """Normalize each coefficient vector by the fit-row RMS of its index."""
    rms = (w @ a).square().mean(-1, keepdim=True).sqrt()
    if not (rms > 0).all():
        raise ValueError("scalar index has zero fit RMS")
    return w / rms


def sensitivity(z, raw, ridge, outer):
    """Differentiate the fixed readout in standardized scalar units."""
    weights = (ridge.weights / ridge.scale).mT
    if outer == "fourier":
        freq = 0.4 * torch.arange(1, 15, dtype=z.dtype, device=z.device)
        w_cos = weights[..., 1:15] * freq
        w_sin = weights[..., 15:] * freq
        extra = w_sin @ raw[..., 1:15, :] - w_cos @ raw[..., 15:, :]
    else:
        extra = weights[..., 1:] @ (z.unsqueeze(-2) - ff._CENTERS[:, None]).sign()
    return (weights[..., :1] + extra).squeeze(-2)


def tangent(a, z):
    """Return the normalized-index Jacobian and its radial coefficient."""
    radial = (z @ a.mT) / a.size(-1)
    design = a.mT.unsqueeze(1) - z.unsqueeze(-1) * radial.unsqueeze(-2)
    return design, radial


def update(a, w, z, derivative, residual):
    design, radial = tangent(a, z)
    b = derivative.unsqueeze(-1) * design
    delta = solve_from_normal_equations(
        b.mT @ b, b.mT @ residual.unsqueeze(-1), alpha=FEEDBACK_ALPHA
    )
    rms = (design @ delta).square().mean(-2).sqrt()
    tangent_delta = delta.squeeze(-1) - w * (radial.unsqueeze(-2) @ delta).squeeze(-1)
    return unit_index(a, w + tangent_delta * (CAP / rms).clamp_max(1))


@dataclass
class Candidate:
    w: torch.Tensor
    readout: ff._Ridge
    mse: torch.Tensor

    def take(self, indices):
        tasks = torch.arange(len(indices), device=indices.device)
        index = tasks[:, None], indices[:, None]
        return Candidate(
            self.w[index],
            ff._Ridge(
                self.readout.center[index], self.readout.scale[index], self.readout.weights[index]
            ),
            self.mse[index],
        )


def join(candidates):
    return Candidate(
        torch.cat([item.w for item in candidates], 1),
        ff._Ridge(
            torch.cat([item.readout.center for item in candidates], 1),
            torch.cat([item.readout.scale for item in candidates], 1),
            torch.cat([item.readout.weights for item in candidates], 1),
        ),
        torch.cat([item.mse for item in candidates], 1),
    )


@dataclass
class Search:
    center: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor
    selected: Candidate
    starts: torch.Tensor
    steps: torch.Tensor
    trajectory_mse: torch.Tensor
    fresh_mse: torch.Tensor

    def predict(self, raw, outer):
        a = (raw - self.center) / self.scale
        z = self.selected.w @ a
        pred = (
            self.selected.readout.predict(f.outer_features(z, outer)).squeeze(-2)
            + self.bias[:, None]
        )
        return z, pred

    def model_hash(self, task, arm):
        model = self.selected
        values = (
            self.center[task],
            self.scale[task],
            self.bias[task],
            model.w[task, arm],
            model.readout.center[task, arm],
            model.readout.scale[task, arm],
            model.readout.weights[task, arm],
        )
        return f.fd.u.p.digest(torch.cat([value.flatten() for value in values]))


@torch.no_grad()
def fit(fit_raw, val_raw, y, y_val, draws, outer):
    """Fit raw banks [task, activity, row] using labels [task, row]."""
    if outer not in ("fourier", "abs"):
        raise ValueError(f"unknown outer basis {outer!r}")
    bias = y.mean(-1, keepdim=True)
    target = (y - bias)[:, None, :, None]
    first = ff._Ridge.fit(fit_raw[:, None], target, ff.ALPHA)
    center, scale = first.center[:, 0], first.scale[:, 0]
    a = (fit_raw - center) / scale
    a_val = (val_raw - center) / scale

    def evaluate(w, needs_update):
        z = w @ a
        raw = f.outer_features(z, outer)
        readout = ff._Ridge.fit(raw, target, ff.OUTER_ALPHA)
        pred = readout.predict(f.outer_features(w @ a_val, outer)).squeeze(-2) + bias[:, None]
        mse = (pred - y_val[:, None]).square().mean(-1)
        candidate = Candidate(w, readout, mse)
        if needs_update:
            fitted = readout.predict(raw).squeeze(-2)
            resid = target[:, 0, :, 0].unsqueeze(1) - fitted
            w = update(a, w, z, sensitivity(z, raw, readout, outer), resid)
        return candidate, w

    initial = torch.cat((first.weights.squeeze(-1), draws[: STARTS - 1].expand(len(a), -1, -1)), 1)
    w = unit_index(a, initial)
    steps = []
    for step in range(STEPS + 1):
        candidate, w = evaluate(w, step < STEPS)
        steps.append(candidate)
    trajectory_mse = torch.stack([candidate.mse for candidate in steps], dim=1)
    path = join(steps)
    initial_best = steps[0].mse.argmin(1)
    ridge_step = trajectory_mse[:, :, 0].argmin(1)
    guided_best = path.mse.argmin(1)

    fresh = join(
        [
            evaluate(unit_index(a, chunk.expand(len(a), -1, -1)), False)[0]
            for chunk in draws[STARTS - 1 :].split(STARTS)
        ]
    )
    random = join([steps[0], fresh])
    random_best = random.mse.argmin(1)
    zeros = torch.zeros_like(initial_best)
    selected = join(
        [
            path.take(zeros),
            path.take(initial_best),
            path.take(ridge_step * STARTS),
            path.take(guided_best),
            random.take(random_best),
        ],
    )
    return Search(
        center,
        scale,
        bias,
        selected,
        torch.stack([zeros, initial_best, zeros, guided_best % STARTS, random_best], dim=1),
        torch.stack([zeros, zeros, ridge_step, guided_best // STARTS, zeros], dim=1),
        trajectory_mse,
        fresh.mse,
    )
