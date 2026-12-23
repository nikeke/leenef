"""Fit a scalar index and its encoder directions with analytic local feedback."""

import hashlib
from dataclasses import dataclass

import fitness as f
import scalar_feedback as sf
import torch
from torch import Tensor
from torch.nn.functional import normalize

from leenef.solvers import solve_from_normal_equations

ff = f.ff
OUTER = "fourier"
WAVE = f.fd.g.ACTS[2]


def _projection(x: Tensor, directions: Tensor, centers: Tensor) -> Tensor:
    return directions @ x.mT - (directions * centers).sum(-1, keepdim=True)


def _activation(phase: Tensor, kind: str) -> Tensor:
    if kind == "abs":
        return phase.abs()
    if kind == "wave":
        return WAVE(phase)
    raise ValueError(f"unknown encoder activation {kind!r}")


def activities(x: Tensor, directions: Tensor, gains: Tensor, centers: Tensor, kind: str) -> Tensor:
    """Return activities [..., width, row] for unit directions [..., width, dim]."""
    return _activation(_projection(x, directions, centers) * gains[:, None], kind)


def _direction_gradient(projected, directions, gains, centered_x, a, scale, kind):
    """Differentiate each standardized activity in its encoder's tangent plane."""
    phase = projected * gains[:, None]
    slope = phase.sign() if kind == "abs" else phase.cos() - phase.sin()
    grad = torch.addcmul(centered_x, projected.unsqueeze(-1), directions.unsqueeze(-2), value=-1)
    grad.mul_((slope * gains[:, None]).unsqueeze(-1))
    sd_gradient = (a.unsqueeze(-2) @ grad) / a.size(-1)
    return (
        grad.sub_(grad.mean(-2, keepdim=True))
        .addcmul_(a.unsqueeze(-1), sd_gradient, value=-1)
        .div_(scale.unsqueeze(-1))
    )


def _joint_design(a, w, z, gradient):
    """Return the normalized scalar Jacobian and its full radial coefficient."""
    direction_block = (w[..., None, None] * gradient).transpose(-3, -2).flatten(-2)
    design = torch.cat((a.mT, direction_block), dim=-1)
    radial = ((z.unsqueeze(-2) @ design) / a.size(-1)).squeeze(-2)
    return design.addcmul_(z.unsqueeze(-1), radial.unsqueeze(-2), value=-1), radial


def _bounded_step(delta, design, radial, w, directions):
    """Apply a common cap to the scalar RMS and largest encoder tangent step."""
    scalar_rms = (design @ delta.unsqueeze(-1)).square().mean(-2).sqrt()
    scalar_radial = (radial * delta).sum(-1, keepdim=True)
    dw = delta[..., : w.size(-1)] - w * scalar_radial
    de = delta[..., w.size(-1) :].reshape_as(directions)
    de = de - directions * (directions * de).sum(-1, keepdim=True)
    max_direction = de.norm(dim=-1).amax(-1, keepdim=True)
    shrink = (sf.CAP / torch.maximum(scalar_rms, max_direction)).clamp_max(1)
    return dw * shrink, de * shrink.unsqueeze(-1)


def _update(a, w, z, directions, gradient, sensitivity, residual):
    design, radial = _joint_design(a, w, z, gradient)
    weighted = design * sensitivity.unsqueeze(-1)
    delta = solve_from_normal_equations(
        weighted.mT @ weighted,
        weighted.mT @ residual.unsqueeze(-1),
        alpha=sf.FEEDBACK_ALPHA,
    ).squeeze(-1)
    dw, de = _bounded_step(delta, design, radial, w, directions)
    return w + dw, normalize(directions + de, dim=-1)


@dataclass
class Candidate:
    directions: Tensor
    center: Tensor
    scale: Tensor
    w: Tensor
    readout: ff._Ridge
    mse: Tensor


@dataclass
class Search:
    gains: Tensor
    centers: Tensor
    kind: str
    bias: Tensor
    selected: Candidate
    starts: Tensor
    steps: Tensor
    trajectory_mse: Tensor

    @torch.no_grad()
    def predict(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return the selected scalar index and prediction, both [task, row]."""
        model = self.selected
        raw = activities(x, model.directions, self.gains, self.centers, self.kind)
        a = (raw - model.center) / model.scale
        z = model.w.unsqueeze(-2) @ a
        pred = model.readout.predict(f.outer_features(z, OUTER)[:, 0]).squeeze(-2) + self.bias
        return z.squeeze(-2), pred

    def model_hash(self, task: int) -> str:
        model = self.selected
        values = (
            self.gains,
            self.centers,
            self.bias[task],
            model.directions[task],
            model.center[task],
            model.scale[task],
            model.w[task],
            model.readout.center[task],
            model.readout.scale[task],
            model.readout.weights[task],
        )
        digest = hashlib.sha256(self.kind.encode())
        digest.update(torch.cat([value.flatten() for value in values]).detach().numpy().tobytes())
        return digest.hexdigest()


def _select(path, steps, starts):
    task = torch.arange(len(steps), device=steps.device)

    def chosen(values):
        return torch.stack(values, dim=1)[task, steps, starts]

    return Candidate(
        chosen([item.directions for item in path]),
        chosen([item.center for item in path]),
        chosen([item.scale for item in path]),
        chosen([item.w for item in path]),
        ff._Ridge(
            chosen([item.readout.center for item in path]),
            chosen([item.readout.scale for item in path]),
            chosen([item.readout.weights for item in path]),
        ),
        chosen([item.mse for item in path]),
    )


@torch.no_grad()
def fit(
    x: Tensor,
    x_val: Tensor,
    y: Tensor,
    y_val: Tensor,
    directions: Tensor,
    gains: Tensor,
    centers: Tensor,
    kind: str,
    draws: Tensor | None,
    *,
    ridge_only: bool = False,
) -> Search:
    """Fit independent starts on fit rows and select by validation MSE."""
    tensors = (x, x_val, y, y_val, directions, gains, centers)
    if any(value.dtype != torch.float64 for value in tensors):
        raise ValueError("joint feedback requires float64 inputs")
    if directions.ndim != 3:
        raise ValueError("expected directions with shape [task, width, dim]")
    tasks, width, dim = directions.shape
    if (
        x.ndim != 2
        or x_val.ndim != 2
        or x.size(1) != dim
        or x_val.size(1) != dim
        or y.shape != (tasks, len(x))
        or y_val.shape != (tasks, len(x_val))
        or gains.shape != (width,)
        or centers.shape != (width, dim)
    ):
        raise ValueError("incompatible joint feedback input shapes")
    norms = directions.norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-12, rtol=0):
        raise ValueError("joint feedback requires unit encoder directions")
    if not ridge_only and (
        draws is None
        or draws.dtype != x.dtype
        or draws.ndim != 2
        or draws.size(0) < sf.STARTS - 1
        or draws.size(1) != width
    ):
        raise ValueError("joint feedback requires one coefficient draw per non-ridge start")

    bias = y.mean(-1, keepdim=True)
    target = (y - bias)[:, None, :, None]
    projected = _projection(x, directions, centers)
    raw = _activation(projected * gains[:, None], kind)
    first = ff._Ridge.fit(raw[:, None], target, ff.ALPHA)
    initial = first.weights.squeeze(-1)
    if not ridge_only:
        initial = torch.cat((initial, draws[: sf.STARTS - 1].expand(tasks, -1, -1)), dim=1)
    a = (raw - first.center[:, 0]) / first.scale[:, 0]
    a_val = activities(x_val, directions, gains, centers, kind) - first.center[:, 0]
    a_val.div_(first.scale[:, 0])
    w = sf.unit_index(a, initial)
    z, z_val = w @ a, w @ a_val
    start_count = w.size(1)

    directions = directions[:, None].expand(-1, start_count, -1, -1)
    projected = projected[:, None].expand(-1, start_count, -1, -1)
    a = a[:, None].expand_as(projected)
    center = first.center.expand(-1, start_count, -1, -1)
    scale = first.scale.expand_as(center)
    centered_x = x - centers[:, None]
    path = []
    for step in range(sf.STEPS + 1):
        outer_raw = f.outer_features(z, OUTER)
        readout = ff._Ridge.fit(outer_raw, target, ff.OUTER_ALPHA)
        val = readout.predict(f.outer_features(z_val, OUTER)).squeeze(-2) + bias[:, None]
        mse = (val - y_val[:, None]).square().mean(-1)
        path.append(Candidate(directions, center, scale, w, readout, mse))
        if step == sf.STEPS:
            break

        gradient = _direction_gradient(projected, directions, gains, centered_x, a, scale, kind)
        residual = target[:, 0, :, 0].unsqueeze(1) - readout.predict(outer_raw).squeeze(-2)
        w, directions = _update(
            a, w, z, directions, gradient, sf.sensitivity(z, outer_raw, readout, OUTER), residual
        )
        projected = _projection(x, directions, centers)
        raw = _activation(projected * gains[:, None], kind)
        center, scale = ff._normalizer(raw)
        a = (raw - center).div_(scale)
        w = sf.unit_index(a, w.unsqueeze(-2)).squeeze(-2)
        z = (w.unsqueeze(-2) @ a).squeeze(-2)
        a_val = (activities(x_val, directions, gains, centers, kind) - center).div_(scale)
        z_val = (w.unsqueeze(-2) @ a_val).squeeze(-2)

    trajectory = torch.stack([candidate.mse for candidate in path], dim=1)
    best = trajectory.flatten(1).argmin(dim=1)
    steps, starts = best // start_count, best % start_count
    selected = _select(path, steps, starts)
    return Search(gains, centers, kind, bias, selected, starts, steps, trajectory)
