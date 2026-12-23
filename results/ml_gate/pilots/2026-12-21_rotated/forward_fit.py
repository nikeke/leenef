"""Fit and select two-stage ridge predictors from a labeled prefix."""

import hashlib
from dataclasses import dataclass

import marginal_data as md
import torch

from leenef.solvers import AlphaPolicy, solve_from_normal_equations

GROUPS = ("linear", "quadratic", "abs", "wave", "whole")
PREFIX = 3000
ALPHA = (1e-6, "trace")
OUTER_ALPHA = (1e-3, "trace")

_COLUMNS = (slice(0, 3), slice(3, 9), slice(9, 15), slice(15, 21), slice(0, 21))
_WIDTH = 49
_ROWS = 4000
_CHUNK = 1024
_CENTERS = torch.linspace(-3, 3, 28, dtype=torch.float64, device="cpu")


def _features(features: torch.Tensor) -> torch.Tensor:
    x = torch.as_tensor(features, dtype=torch.float64, device="cpu")
    if x.ndim != 2 or x.shape[1] != _WIDTH:
        raise ValueError(f"expected features with shape [N, {_WIDTH}]")
    return x


def _normalizer(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale, center = torch.std_mean(x, dim=-1, correction=0, keepdim=True)
    return center, scale.masked_fill(scale == 0, 1)


def _outer_features(z: torch.Tensor, outer: str) -> torch.Tensor:
    extra = md.harmonics(z) if outer == "fourier" else (z - _CENTERS[None, :, None]).abs()
    return torch.cat((z, extra), dim=1)


@dataclass
class _Ridge:
    center: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def fit(cls, raw: torch.Tensor, targets: torch.Tensor, alpha: AlphaPolicy) -> "_Ridge":
        center, scale = _normalizer(raw)
        values = (raw - center).div_(scale)
        weights = solve_from_normal_equations(values @ values.mT, values @ targets, alpha=alpha)
        return cls(center, scale, weights)

    def predict(self, raw: torch.Tensor) -> torch.Tensor:
        return self.weights.mT @ (raw - self.center).div_(self.scale)


@dataclass
class _GroupFit:
    first: _Ridge
    z_center: torch.Tensor
    z_scale: torch.Tensor
    second: _Ridge

    def predict(
        self, raw: torch.Tensor, bias: torch.Tensor, outer: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first = self.first.predict(raw) + bias
        z = ((first - self.z_center) / self.z_scale).unsqueeze(1)
        second = self.second.predict(_outer_features(z, outer)).squeeze(1) + bias
        return first, second


@dataclass
class ForwardFit:
    outer: str
    groups: tuple[_GroupFit, ...]
    flat: _Ridge
    bias: torch.Tensor
    now: torch.Tensor
    next: torch.Tensor
    val_first: torch.Tensor
    val_second: torch.Tensor

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return first-stage, second-stage, and flat predictions in label units."""
        x = _features(features)
        n_tasks, n_rows = self.bias.size(0), x.size(0)
        first = x.new_empty((n_tasks, len(GROUPS), n_rows))
        second = torch.empty_like(first)
        flat = x.new_empty((n_tasks, n_rows))
        for start in range(0, n_rows, _CHUNK):
            rows = slice(start, start + _CHUNK)
            chunk = x[rows].T
            flat[:, rows] = self.flat.predict(chunk) + self.bias
            for i, (columns, group) in enumerate(zip(_COLUMNS, self.groups, strict=True)):
                first[:, i, rows], second[:, i, rows] = group.predict(
                    chunk[columns], self.bias, self.outer
                )
        return first, second, flat

    @torch.no_grad()
    def predict_next(self, features: torch.Tensor) -> torch.Tensor:
        """For the shuffle control, expand only the chosen scalar per task."""
        x = _features(features)
        tasks = torch.arange(len(self.bias))
        chosen = tasks, self.next

        def select(field):
            return torch.stack([getattr(g.second, field) for g in self.groups], dim=1)[chosen]

        second = _Ridge(select("center"), select("scale"), select("weights"))
        chunks = []
        for chunk in x.split(_CHUNK):
            values = [
                (group.first.predict(chunk.T[columns]) + self.bias - group.z_center)
                / group.z_scale
                for columns, group in zip(_COLUMNS, self.groups, strict=True)
            ]
            z = torch.stack(values, dim=1)[chosen].unsqueeze(1)
            chunks.append(second.predict(_outer_features(z, self.outer)).squeeze(1) + self.bias)
        return torch.cat(chunks, dim=1)

    def digest(self, j: int) -> str:
        """Hash one task's learned predictors and its two validation choices."""
        fields = [self.bias[j], self.now[j], self.next[j]]
        for group in self.groups:
            fields.extend(
                (
                    group.first.center,
                    group.first.scale,
                    group.first.weights[:, j],
                    group.z_center[j],
                    group.z_scale[j],
                    group.second.center[j],
                    group.second.scale[j],
                    group.second.weights[j],
                )
            )
        fields.extend((self.flat.center, self.flat.scale, self.flat.weights[:, j]))
        hasher = hashlib.sha256(f"{self.outer}|{','.join(GROUPS)}|".encode())
        hasher.update(torch.cat([field.flatten() for field in fields]).numpy().tobytes())
        return hasher.hexdigest()


@torch.no_grad()
def fit(
    features: torch.Tensor,
    noisy: torch.Tensor,
    outer: str,
    *,
    first_labels: torch.Tensor | None = None,
) -> ForwardFit:
    """Fit on the prefix and select independently on the last 1000 rows.

    A supplied permutation of the prefix labels affects only the first-stage fit.
    """
    if outer not in ("fourier", "abs"):
        raise ValueError(f"unknown outer basis {outer!r}")
    x = _features(features).T
    y = torch.as_tensor(noisy, dtype=torch.float64, device="cpu")
    if x.size(1) != _ROWS or y.ndim != 2 or y.size(0) != _ROWS or y.size(1) == 0:
        raise ValueError(f"fit requires {_ROWS} rows of features and at least one label column")
    y = y.T
    train, val = x[:, :PREFIX], x[:, PREFIX:]
    targets, val_targets = y[:, :PREFIX], y[:, PREFIX:]
    bias = targets.mean(1, keepdim=True)
    centered = (targets - bias).T.contiguous()
    first_targets = centered
    if first_labels is not None:
        labels = torch.as_tensor(first_labels, dtype=torch.float64, device="cpu")
        if labels.shape != centered.shape:
            raise ValueError("first_labels must have the shape of the fit-prefix labels")
        first_targets = labels - bias.T
    batched_targets = centered.T.unsqueeze(-1)
    flat = _Ridge.fit(train, centered, ALPHA)
    groups, val_first, val_second = [], [], []
    for columns in _COLUMNS:
        first = _Ridge.fit(train[columns], first_targets, ALPHA)
        prediction = first.predict(train[columns]) + bias
        z_center, z_scale = _normalizer(prediction)
        z = ((prediction - z_center) / z_scale).unsqueeze(1)
        second = _Ridge.fit(_outer_features(z, outer), batched_targets, OUTER_ALPHA)
        group = _GroupFit(first, z_center, z_scale, second)
        groups.append(group)
        pred_first, pred_second = group.predict(val[columns], bias, outer)
        val_first.append((pred_first - val_targets).square().mean(1))
        val_second.append((pred_second - val_targets).square().mean(1))
    first_mse = torch.stack(val_first, dim=1)
    second_mse = torch.stack(val_second, dim=1)
    return ForwardFit(
        outer,
        tuple(groups),
        flat,
        bias,
        first_mse.argmin(dim=1),
        second_mse.argmin(dim=1),
        first_mse,
        second_mse,
    )
