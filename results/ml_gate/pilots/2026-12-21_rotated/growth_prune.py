"""Batched float64 CPU refit OBS for scalar-output ridge models."""

import torch
from torch import Tensor

from leenef.solvers import AlphaPolicy, inverse_from_normal_equations


@torch.no_grad()
def saliency(gram: Tensor, cross: Tensor, alpha: AlphaPolicy) -> Tensor:
    """Compute single-deletion ridge objective increases at the current alpha."""
    gram = gram.to(device="cpu", dtype=torch.float64)
    cross = cross.to(device="cpu", dtype=torch.float64)
    inverse = inverse_from_normal_equations(gram, alpha=alpha)
    diagonal = inverse.diagonal(dim1=-2, dim2=-1)
    if not ((diagonal > 0) & diagonal.isfinite()).all():
        raise RuntimeError("OBS saliency requires a finite, positive inverse diagonal")
    decoders = inverse @ cross
    return decoders.square().squeeze(-1) / diagonal


@torch.no_grad()
def prune(gram: Tensor, cross: Tensor, width: int, alpha: AlphaPolicy) -> Tensor:
    """Refit after dropping 10% per round and return ascending original indices."""
    batch, n, _ = gram.shape
    if not 1 <= width <= n:
        raise ValueError(f"width must be between 1 and {n}, got {width}")
    gram = gram.to(device="cpu", dtype=torch.float64)
    cross = cross.to(device="cpu", dtype=torch.float64)
    keep = torch.arange(n, device=gram.device).expand(batch, -1)
    rows = torch.arange(batch, device=gram.device)

    while n > width:
        n_drop = min(max(1, int(0.1 * n)), n - width)
        order = saliency(gram, cross, alpha).argsort(dim=-1, stable=True)
        survivors = order[:, n_drop:].sort(dim=-1).values
        keep = keep.gather(-1, survivors)
        n -= n_drop
        if n > width:
            gram = gram[rows[:, None, None], survivors[:, :, None], survivors[:, None, :]]
            cross = cross[rows[:, None], survivors]
    return keep
