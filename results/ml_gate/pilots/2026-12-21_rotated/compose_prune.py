"""OBS pruning with a protected prefix in each candidate pool."""

import growth_prune
import torch
from torch import Tensor

from leenef.solvers import AlphaPolicy


@torch.no_grad()
def prune(gram: Tensor, cross: Tensor, width: int, alpha: AlphaPolicy, protected: int) -> Tensor:
    """Return ascending original indices, always retaining the first protected units."""
    batch, n, _ = gram.shape
    if not 1 <= width <= n:
        raise ValueError(f"width must be between 1 and {n}, got {width}")
    if not 0 <= protected <= width:
        raise ValueError(f"protected must be between 0 and {width}, got {protected}")

    gram = gram.to(device="cpu", dtype=torch.float64)
    cross = cross.to(device="cpu", dtype=torch.float64)
    keep = torch.arange(n, device=gram.device).expand(batch, -1)
    prefix = keep[:, :protected]
    rows = torch.arange(batch, device=gram.device)

    while n > width:
        n_drop = min(max(1, n // 10), n - width)
        scores = growth_prune.saliency(gram, cross, alpha)[:, protected:]
        order = scores.argsort(dim=-1, stable=True)
        eligible = order[:, n_drop:].sort(dim=-1).values + protected
        survivors = torch.cat((prefix, eligible), dim=-1)
        keep = keep.gather(-1, survivors)
        n -= n_drop
        if n > width:
            gram = gram[rows[:, None, None], survivors[:, :, None], survivors[:, None, :]]
            cross = cross[rows[:, None], survivors]
    return keep
