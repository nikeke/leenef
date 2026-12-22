"""Gaussian moments of degree-four Hermite labels and mixed Fourier probes."""

from functools import cache
from math import factorial, sqrt

import torch
from torch import Tensor

_FACTORIAL = torch.tensor([factorial(n) for n in range(11)], dtype=torch.float64)
_PHASE_MIXED = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
_PHASE_COS = torch.tensor([1.0, 0.0, -1.0, 0.0], dtype=torch.float64)
_PHASE_SIN = torch.tensor([0.0, 1.0, 0.0, -1.0], dtype=torch.float64)


@cache
def _basis(dim: int, degree: int) -> Tensor:
    """Return exponents through the given degree, including zero."""
    values = torch.arange(degree + 1, dtype=torch.long, device="cpu")
    powers = torch.cartesian_prod(*([values] * dim)).reshape(-1, dim)
    order = powers.sum(dim=1)
    keep = order <= degree
    return powers[keep][order[keep].argsort(stable=True)]


def indices(dim: int) -> Tensor:
    """Return multiindices of degree one through four in graded lexicographic order."""
    return _basis(dim, 4)[1:].clone()


def features(x: Tensor, alpha: Tensor) -> Tensor:
    """Evaluate products of unit-norm probabilists' Hermite polynomials."""
    if alpha.shape[0] == 0:
        return x.new_empty((x.shape[0], 0))
    alpha = alpha.to(device=x.device)
    degree = int(alpha.max())
    hermite = [torch.ones_like(x)]
    if degree:
        hermite.append(x)
    for n in range(2, degree + 1):
        hermite.append((x * hermite[-1] - sqrt(n - 1) * hermite[-2]) / sqrt(n))

    values = torch.stack(hermite, dim=-1)
    products = values[:, 0].index_select(1, alpha[:, 0])
    for axis in range(1, x.shape[1]):
        products = products * values[:, axis].index_select(1, alpha[:, axis])
    return products


def _products(
    left: Tensor, right: Tensor, contractions: Tensor, output: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return the nonzero product coefficients and their multiindex locations."""
    possible = torch.minimum(left[:, None], right)
    fits = (contractions <= possible[:, :, None]).all(dim=-1)
    i, j, k = fits.nonzero(as_tuple=True)
    a, b, r = left[i], right[j], contractions[k]
    ab = a + b - 2 * r

    # The normalized coefficient per coordinate is
    # sqrt(a! b! (a+b-2r)!) / (r! (a-r)! (b-r)!).
    numerator = (_FACTORIAL[a] * _FACTORIAL[b] * _FACTORIAL[ab]).sqrt()
    denominator = _FACTORIAL[r] * _FACTORIAL[a - r] * _FACTORIAL[b - r]
    weights = (numerator / denominator).prod(dim=-1)

    side = int(output[-1].sum()) + 1
    place = side ** torch.arange(output.shape[1])
    lookup = torch.empty(side ** output.shape[1], dtype=torch.long)
    lookup[output @ place] = torch.arange(len(output))
    return i, j, k, lookup[ab @ place], weights


@cache
def _expansions(dim: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Cache label squares and products with the polynomial test features."""
    through_two = _basis(dim, 2)
    through_four = _basis(dim, 4)
    through_eight = _basis(dim, 8)
    signal = through_four[1:]
    polynomial = through_two[1:]

    i, j, _, out, weights = _products(signal, signal, through_four, through_eight)
    square = _FACTORIAL.new_zeros(len(signal), len(signal), len(through_eight))
    square[i, j, out] = weights

    i, j, _, out, weights = _products(polynomial, polynomial, through_two, through_eight)
    pair = square.new_zeros(len(polynomial), len(polynomial), len(through_eight))
    pair[i, j, out] = weights

    i, j, k, out, weights = _products(polynomial, through_eight, through_two, _basis(dim, 10))
    cross_index = torch.zeros(
        len(polynomial), len(through_eight), len(through_two), dtype=torch.long
    )
    cross_weight = square.new_zeros(cross_index.shape)
    cross_index[i, j, k] = out
    cross_weight[i, j, k] = weights
    return square.flatten(0, 1), pair, cross_index, cross_weight


def _fourier(w: Tensor, alpha: Tensor, phase: Tensor) -> Tensor:
    # The moment against exp(i*w*x) is
    # i**sum(alpha) * w**alpha * exp(-||w||**2/2) / sqrt(alpha!).
    powers = w[..., None, :].pow(alpha).prod(dim=-1)
    normalizer = _FACTORIAL[alpha].prod(dim=-1).sqrt()
    envelope = (-0.5 * w.square().sum(dim=-1, keepdim=True)).exp()
    return powers * (phase[alpha.sum(dim=-1) % 4] / normalizer) * envelope


class Moments:
    """Precompute moments for fixed probes of a standard Gaussian input.

    The test features g contain the degree-one and degree-two normalized
    Hermites, then cos(w @ x) + sin(w @ x) for each row of w.
    """

    def __init__(self, w: Tensor):
        w = w.to(device="cpu", dtype=torch.float64)
        dim = w.shape[1]
        self.alpha = indices(dim)
        self._square, pair, cross_index, cross_weight = _expansions(dim)

        fourier = _fourier(w, _basis(dim, 10), _PHASE_MIXED)
        polynomial = torch.eye(len(self.alpha), dtype=w.dtype)[: pair.shape[0]]
        self.design = torch.cat((polynomial, fourier[:, 1 : len(self.alpha) + 1]))

        cross = torch.einsum("kijr,ijr->ikj", fourier[:, cross_index], cross_weight)
        through_eight = _basis(dim, 8)
        # (cos(s) + sin(s)) * (cos(t) + sin(t)) = cos(s - t) + sin(s + t).
        probe = _fourier(w[:, None] - w, through_eight, _PHASE_COS) + _fourier(
            w[:, None] + w, through_eight, _PHASE_SIN
        )
        second = torch.cat(
            (torch.cat((pair, cross), dim=1), torch.cat((cross.transpose(0, 1), probe), dim=1))
        )
        self._second = 0.5 * (second + second.transpose(0, 1))

    def gram(self) -> Tensor:
        """Return E[g g^T]."""
        return self._second[..., 0].clone()

    def covariance(self, c: Tensor, noise_ratio: float) -> Tensor:
        """Return Cov(y*g) for y = features(x, alpha) @ c plus centered noise.

        The independent noise has standard deviation noise_ratio * norm(c).
        """
        c = c.to(device="cpu", dtype=torch.float64)
        square = torch.outer(c, c).flatten() @ self._square
        noise_var = noise_ratio**2 * c.square().sum()
        weighted = torch.cat((square[:1] + noise_var, square[1:]))
        mean = self.design @ c
        return self._second @ weighted - torch.outer(mean, mean)
