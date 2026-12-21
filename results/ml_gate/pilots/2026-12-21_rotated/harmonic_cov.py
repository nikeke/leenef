"""Exact label-weighted moment covariance for a Gaussian harmonic polynomial."""

from functools import cache

import probe_cov
import refine as r
import torch
from torch import Tensor


def _coalesce(powers: Tensor) -> tuple[Tensor, Tensor]:
    """Collect equal exponents and map ungrouped monomial coefficients to their sums."""
    distinct, index = torch.unique(powers, dim=0, return_inverse=True)
    groups = torch.arange(len(distinct))[:, None] == index
    return distinct, groups.to(torch.float64)


@cache
def _monomial_basis() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    unit = torch.eye(3, dtype=torch.long)
    quadratic = unit[:, None] + unit
    cubic = quadratic[..., None, :] + unit
    powers = torch.cat((unit, quadratic.flatten(0, 1), cubic.flatten(0, 2)))
    distinct, collect = _coalesce(powers)
    basis = torch.block_diag(unit.to(torch.float64), r.B.flatten(1).T, r.C.flatten(1).T)
    squared, collect_square = _coalesce((distinct[:, None] + distinct).flatten(0, 1))
    return distinct, collect @ basis, squared, collect_square


class MomentCovariance:
    """Precompute Gaussian feature moments at fixed mixed sine/cosine probes.

    Each row of w contains the phase frequencies in the three model coordinates.
    Each row of extra contains frequencies in independent standard Gaussian
    coordinates. The features are the linear coordinates, the five trace-free
    quadratics in refine.B, and cos(phase) + sin(phase) at each probe.
    """

    def __init__(self, w: Tensor, extra: Tensor):
        w, extra = (t.to(device="cpu", dtype=torch.float64) for t in (w, extra))
        powers, self._basis, squared_powers, self._collect_square = _monomial_basis()
        is_feature = powers.sum(-1) <= 2
        feature_powers, mixing = powers[is_feature], self._basis[is_feature, :8]
        # The first column integrates the constant term, used for label noise.
        weighted_powers = torch.cat((powers.new_zeros(1, 3), squared_powers))
        self._mean = r.design(torch.cat((w, extra), dim=1), w)

        gaussian_moment = w.new_tensor([1, 0, 1, 0, 3, 0, 15, 0, 105, 0, 945])
        pair_powers = feature_powers[:, None] + feature_powers
        raw_poly = gaussian_moment[pair_powers[..., None, :] + weighted_powers].prod(-1)
        polynomial = torch.einsum("ai,abm,bj->ijm", mixing, raw_poly, mixing)

        combined = w.new_tensor([1, 1, -1, -1])
        cosine = w.new_tensor([1, 0, -1, 0])
        sine = w.new_tensor([0, 1, 0, -1])
        cross_powers = feature_powers[:, None] + weighted_powers
        raw_cross = probe_cov._fourier_moments(w, extra, cross_powers, 8, combined)
        cross = torch.einsum("ai,kam->ikm", mixing, raw_cross)
        # (cos(s) + sin(s)) * (cos(t) + sin(t)) = cos(s - t) + sin(s + t).
        diff = probe_cov._fourier_moments(
            w[:, None] - w, extra[:, None] - extra, weighted_powers, 6, cosine
        )
        total = probe_cov._fourier_moments(
            w[:, None] + w, extra[:, None] + extra, weighted_powers, 6, sine
        )
        second = torch.cat(
            (
                torch.cat((polynomial, cross), dim=1),
                torch.cat((cross.transpose(0, 1), diff + total), dim=1),
            )
        )
        self._second = (second + second.transpose(0, 1)) * 0.5

    def gram(self) -> Tensor:
        """Return E[g g^T] under the standard Gaussian input law."""
        return self._second[..., 0].clone()

    def covariance(self, c: Tensor, noise_ratio: float) -> Tensor:
        """Return the per-observation Cov(y*g) with independent relative label noise.

        c contains the coefficients in the Gaussian-orthonormal basis
        (linear, refine.B, refine.C). The centered noise has standard deviation
        noise_ratio * norm(c).
        """
        c = c.to(device="cpu", dtype=torch.float64)
        monomial = self._basis @ c
        squared = self._collect_square @ torch.outer(monomial, monomial).flatten()
        noise_var = noise_ratio**2 * c.square().sum()
        mean = self._mean @ c
        return self._second @ torch.cat((noise_var[None], squared)) - torch.outer(mean, mean)
