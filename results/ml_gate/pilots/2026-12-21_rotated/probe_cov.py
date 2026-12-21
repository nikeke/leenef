"""Exact label-weighted moment covariance for a three-axis Gaussian model."""

import torch
from torch import Tensor


def _fourier_moments(
    w: Tensor, extra: Tensor, powers: Tensor, degree: int, phase_factors: Tensor
) -> Tensor:
    """Integrate monomials against cosine, sine, or their sum."""
    # E[Z**n exp(i*w*Z)] = i**n He_n(w) exp(-w**2/2).
    hermite = [torch.ones_like(w), w]
    for n in range(2, degree + 1):
        hermite.append(w * hermite[-1] - (n - 1) * hermite[-2])
    indices = 3 * powers + torch.arange(3)
    products = torch.stack(hermite, dim=-2).flatten(-2)[..., indices].prod(-1)
    phases = phase_factors[powers.sum(-1).remainder(4)]
    gaussian = (-0.5 * (w.square().sum(-1) + extra.square().sum(-1))).exp()
    return products * phases * gaussian.reshape(gaussian.shape + (1,) * (powers.ndim - 1))


def covariance(
    coeff: Tensor, quadratic: Tensor, w: Tensor, extra: Tensor, noise_ratio: float
) -> Tensor:
    """Return Cov(y*g) for linear, trace-free quadratic, and Fourier features.

    The coefficients multiply (Z1, Z2, Z3, Z1*Z2, Z1*Z3, Z2*Z3, Z1*Z2*Z3).
    The Fourier phases use w in the model's three coordinates and extra in
    independent standard Gaussian coordinates. The independent label noise
    has variance noise_ratio**2 times the model signal power.
    """
    coeff, quadratic, w, extra = (
        t.to(device="cpu", dtype=torch.float64) for t in (coeff, quadratic, w, extra)
    )
    unit = torch.eye(3, dtype=torch.long)
    row, col = torch.triu_indices(3, 3)
    feature_powers = torch.cat((unit, unit[row] + unit[col]))
    mixing = torch.block_diag(unit.to(coeff.dtype), quadratic[:, row, col] * (1 + (row != col)))
    model_powers = torch.cat((unit, unit[[0, 0, 1]] + unit[[1, 2, 2]], unit.sum(0, keepdim=True)))
    # Distinct square-free monomials are orthonormal under the Gaussian law.
    noise_var = noise_ratio**2 * coeff.square().sum()
    second_coeff = torch.cat((torch.outer(coeff, coeff).flatten(), noise_var[None]))
    second_powers = torch.cat(
        ((model_powers[:, None] + model_powers).flatten(0, 1), unit.new_zeros(1, 3))
    )

    gaussian_moment = coeff.new_tensor([1, 0, 1, 0, 3, 0, 15])
    mean_powers = feature_powers[:, None] + model_powers
    mean_polynomial = mixing @ (gaussian_moment[mean_powers].prod(-1) @ coeff)
    pair_powers = feature_powers[:, None] + feature_powers
    raw_polynomial = gaussian_moment[pair_powers[..., None, :] + second_powers].prod(-1)
    polynomial = mixing @ (raw_polynomial @ second_coeff) @ mixing.T

    combined = coeff.new_tensor([1, 1, -1, -1])
    cosine = coeff.new_tensor([1, 0, -1, 0])
    sine = coeff.new_tensor([0, 1, 0, -1])
    mean_probe = _fourier_moments(w, extra, model_powers, 1, combined) @ coeff
    cross_powers = feature_powers[:, None] + second_powers
    cross = mixing @ (_fourier_moments(w, extra, cross_powers, 4, combined) @ second_coeff).T
    # (cos(a) + sin(a)) * (cos(b) + sin(b)) = cos(a - b) + sin(a + b).
    diff = _fourier_moments(w[:, None] - w, extra[:, None] - extra, second_powers, 2, cosine)
    total = _fourier_moments(w[:, None] + w, extra[:, None] + extra, second_powers, 2, sine)
    probe = (diff + total) @ second_coeff
    second = torch.cat((torch.cat((polynomial, cross), 1), torch.cat((cross.T, probe), 1)))
    mean = torch.cat((mean_polynomial, mean_probe))
    return (second + second.T) * 0.5 - torch.outer(mean, mean)
