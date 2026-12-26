"""Joint scalar and direction feedback with a linear outer readout."""

from hashlib import sha256

import joint_fit as jf
import torch

ff, sf = jf.ff, jf.sf


def index(search, x):
    model = search.selected
    raw = jf.activities(x, model.directions, search.gains, search.centers, search.kind)
    return model.w.unsqueeze(-2) @ ((raw - model.center) / model.scale)


class LinearSearch(jf.Search):
    @torch.no_grad()
    def predict(self, x):
        z = index(self, x)
        return z.squeeze(-2), self.selected.readout.predict(z).squeeze(-2) + self.bias

    def model_hash(self, task):
        original = super().model_hash(task)
        return sha256(b"linear\0" + bytes.fromhex(original)).hexdigest()


def linear_sensitivity(z, readout):
    """Differentiate the frozen linear prediction in scalar-index units."""
    return (readout.weights / readout.scale).squeeze(-1).expand_as(z)


@torch.no_grad()
def fit_linear(x, x_val, y, y_val, directions, gains, centers, kind, draws, *, ridge_only=False):
    """Reuse the joint update and fit only a linear outer basis at every step."""
    bias = y.mean(-1, keepdim=True)
    target = (y - bias)[:, None, :, None]
    projected = jf._projection(x, directions, centers)
    raw = jf._activation(projected * gains[:, None], kind)
    first = ff._Ridge.fit(raw[:, None], target, ff.ALPHA)
    initial = first.weights.squeeze(-1)
    if not ridge_only:
        initial = torch.cat((initial, draws[: sf.STARTS - 1].expand(len(y), -1, -1)), dim=1)
    a = (raw - first.center[:, 0]) / first.scale[:, 0]
    a_val = jf.activities(x_val, directions, gains, centers, kind) - first.center[:, 0]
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
        outer_raw = z.unsqueeze(-2)
        readout = ff._Ridge.fit(outer_raw, target, ff.OUTER_ALPHA)
        val = readout.predict(z_val.unsqueeze(-2)).squeeze(-2) + bias[:, None]
        mse = (val - y_val[:, None]).square().mean(-1)
        path.append(jf.Candidate(directions, center, scale, w, readout, mse))
        if step == sf.STEPS:
            break

        gradient = jf._direction_gradient(projected, directions, gains, centered_x, a, scale, kind)
        residual = target[:, 0, :, 0].unsqueeze(1) - readout.predict(outer_raw).squeeze(-2)
        w, directions = jf._update(
            a, w, z, directions, gradient, linear_sensitivity(z, readout), residual
        )
        projected = jf._projection(x, directions, centers)
        raw = jf._activation(projected * gains[:, None], kind)
        center, scale = ff._normalizer(raw)
        a = (raw - center).div_(scale)
        w = sf.unit_index(a, w.unsqueeze(-2)).squeeze(-2)
        z = (w.unsqueeze(-2) @ a).squeeze(-2)
        a_val = (jf.activities(x_val, directions, gains, centers, kind) - center).div_(scale)
        z_val = (w.unsqueeze(-2) @ a_val).squeeze(-2)

    trajectory = torch.stack([candidate.mse for candidate in path], dim=1)
    best = trajectory.flatten(1).argmin(dim=1)
    steps, starts = best // start_count, best % start_count
    return LinearSearch(
        gains, centers, kind, bias, jf._select(path, steps, starts), starts, steps, trajectory
    )


@torch.no_grad()
def fit_pair(*args, ridge_only=False):
    """Fit Fourier and linear arms on the same starts and supplied row splits."""
    return {
        "fourier": jf.fit(*args, ridge_only=ridge_only),
        "linear": fit_linear(*args, ridge_only=ridge_only),
    }


@torch.no_grad()
def fit_frozen_linear(fourier, x, y):
    """Refit the slope on fit rows of the validation-selected Fourier index."""
    return ff._Ridge.fit(index(fourier, x), (y - fourier.bias).unsqueeze(-1), ff.OUTER_ALPHA)
