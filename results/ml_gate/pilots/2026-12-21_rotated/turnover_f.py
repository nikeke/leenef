"""Unregularized nested-bank diagnostic for centered activity and labels."""

import math

import torch

SINGULAR_TOL = 1e-12


def partial_f(old, new, y):
    """Return batched partial F, added rank, and full-model residual degrees of freedom.

    Activity tensors have shape (batch, width, rows) and unit column RMS over
    rows. The response has shape (batch, rows). Inputs are finite, centered,
    CPU float64. The fitted intercept uses one residual degree of freedom.

    Singular directions count when their singular value exceeds
    `SINGULAR_TOL * sqrt(rows)`, relative to a standardized predictor's
    norm. Apply this cutoff first to the old bank and then to the part
    of the new bank orthogonal to the retained old span.

    The statistic is NaN if no directions are added, there are no residual
    degrees of freedom, or the full residual norm is at most
    `SINGULAR_TOL * norm(y)`.
    """
    if (
        old.ndim != 3
        or new.ndim != 3
        or y.ndim != 2
        or (old.size(0), old.size(2)) != y.shape
        or (new.size(0), new.size(2)) != y.shape
        or y.size(1) == 0
    ):
        raise ValueError("expected old and new (batch, width, rows) and y (batch, rows)")
    if old.dtype != new.dtype or old.dtype != y.dtype or y.dtype != torch.float64:
        raise ValueError("partial F requires float64 inputs")
    if old.device.type != "cpu" or new.device.type != "cpu" or y.device.type != "cpu":
        raise ValueError("partial F requires CPU inputs")

    design = torch.cat((old, new, y[:, None]), dim=1)
    lo, hi = torch.aminmax(design, dim=2)
    if not (torch.isfinite(lo) & torch.isfinite(hi)).all():
        raise ValueError("partial F requires finite inputs")

    # QR preserves projection norms in a space with at most old + new + 1 rows.
    # Work on its triangular factor to avoid forming a large orthogonal basis.
    r = torch.linalg.qr(design.mT, mode="r").R
    width = old.size(1)
    tolerance = SINGULAR_TOL * math.sqrt(y.size(1))
    old_basis, old_singulars, _ = torch.linalg.svd(r[:, :width, :width])
    occupied = old_singulars > tolerance
    top = old_basis.mT @ r[:, :width, width:]
    top = top.masked_fill(occupied[:, :, None], 0)
    conditional = torch.cat((top, r[:, width:, width:]), dim=1)

    # In the new left-singular basis, the response splits into the added fit
    # and full-model residual. Squaring each piece avoids subtracting two RSSs.
    new_basis, new_singulars, _ = torch.linalg.svd(conditional[:, :, :-1])
    df1 = (new_singulars > tolerance).sum(1)
    df2 = y.size(1) - 1 - occupied.sum(1) - df1
    added = torch.arange(r.size(1))[None, :] < df1[:, None]
    response_power = (new_basis.mT @ conditional[:, :, -1:]).squeeze(2).square()
    improvement = response_power.masked_fill(~added, 0).sum(1)
    rss = response_power.masked_fill(added, 0).sum(1)
    resolution = (SINGULAR_TOL * r[:, :, -1].norm(dim=1)).square()
    valid = (df1 > 0) & (df2 > 0) & (rss > resolution)
    stat = (improvement / df1) / (rss / df2)
    return stat.masked_fill(~valid, torch.nan), df1, df2
