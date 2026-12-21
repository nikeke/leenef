"""Replay-free estimation of measurement weights without a candidate tree."""

from dataclasses import dataclass

import harmonic_cov
import pilot as p
import refine as r
import torch


def frame(m, h):
    if m.numel() == 3:
        return r.IDENTITY
    # Retain the deliberate rank-three restriction of the hidden-axis control.
    return torch.linalg.eigh(h @ h + torch.outer(m, m)).eigenvectors[:, -3:].T


@dataclass
class Problem:
    axes: torch.Tensor
    design: torch.Tensor
    target: torch.Tensor
    moments: harmonic_cov.MomentCovariance

    @classmethod
    def from_means(cls, m, h, w, probes):
        h = (h + h.T) / 2
        axes = frame(m, h)
        local = w @ axes.T
        b = torch.cat((axes @ m, (r.B * (axes @ h @ axes.T)).sum((1, 2)), probes))
        return cls(
            axes, r.design(w, local), b, harmonic_cov.MomentCovariance(local, w - local @ axes)
        )

    def solve(self, cov=None):
        matrix, b = self.design, self.target
        floored = 0
        if cov is not None:
            vals, vecs = torch.linalg.eigh(cov)
            floor = vals[-1] * r.RCOND
            if vals[0] < -floor or vals[-1] <= 0:
                raise ValueError("invalid moment covariance")
            floored = int((vals < floor).sum())
            whitening = vecs.T / vals.clamp_min(floor).sqrt()[:, None]
            matrix, b = whitening @ matrix, whitening @ b
        inverse, diag = r.inverse_map(matrix)
        return inverse @ b, dict(**diag, floored=floored)

    def reweight(self, initial):
        if not torch.count_nonzero(initial):
            # The zero working model specifies no relative precision.
            return self.solve()
        return self.solve(self.moments.covariance(initial, p.NOISE))

    def fit(self):
        """One unweighted solve, then one fitted-covariance solve on the same sums."""
        plain, diag = self.solve()
        final, weighted_diag = self.reweight(plain)
        return r.polynomial(final, self.axes), r.polynomial(plain, self.axes), diag, weighted_diag
