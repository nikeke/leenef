"""Choose Gaussian polynomial components from a fixed bank of label moments."""

import hermite_cov as hc
import pilot as p
import poly_weight as pw
import refine as r
import torch

NAMES = ("1", "2h", "2t", "3h", "3t", "4h", "4t")
MASKS = torch.arange(1, 2 ** len(NAMES))[:, None].bitwise_and(2 ** torch.arange(len(NAMES))) > 0
ARMS = (
    "plain",
    "weighted",
    "full_i",
    "full_g",
    "full_v",
    "pick_g",
    "freeze",
    "pick_v",
    "poly",
    "direct",
)


def projectors(alpha):
    """Split each chaos into the kernel of the Laplacian and its orthogonal complement."""
    degree = alpha.sum(1)
    dim = alpha.size(1)
    target = torch.cat((alpha.new_zeros(1, dim), alpha[degree <= 2]))
    lowered = alpha[:, None] - 2 * torch.eye(dim, dtype=torch.long)
    match = (target[:, None, None] == lowered).all(-1)
    lap = (match * (alpha * (alpha - 1)).to(p.DTYPE).sqrt()).sum(-1)
    trace = torch.linalg.pinv(lap, rtol=r.RCOND) @ lap
    trace = (trace + trace.T) / 2
    whole = torch.diag_embed((degree == torch.arange(1, 5)[:, None]).to(p.DTYPE))
    complement = whole[1:] @ trace @ whole[1:]
    split = torch.stack((whole[1:] - complement, complement), 1)
    return torch.cat((whole[:1], split.flatten(0, 1)))


class Bank:
    def __init__(self, w):
        self.w = w
        self.moments = hc.Moments(w)
        self.alpha = self.moments.alpha
        self.low = self.alpha[self.alpha.sum(1) <= 2]
        self.a = self.moments.design
        self.blocks = projectors(self.alpha)
        self.sizes = self.blocks.diagonal(dim1=1, dim2=2).sum(1).round().long()
        self.counts = MASKS.long() @ self.sizes
        # Each nonempty subset gets one unit of prior power, shared by its coordinates.
        weights = MASKS.to(p.DTYPE) / self.counts[:, None]
        self.cross = (weights @ (self.blocks @ self.a.T).flatten(1)).view(-1, *self.a.T.shape)
        self.signal = self.a @ self.cross
        self.gram = self.moments.gram() * (1 + p.NOISE**2)
        self.plain, self.diagnostics = r.inverse_map(self.a)

    def measurements(self, x):
        phase = x @ self.w.T
        return torch.cat((hc.features(x, self.low), phase.cos() + phase.sin()), 1)

    def candidates(self, b, n, v, full_only=False):
        """Profile out signal power in the Gaussian working model for the moment means."""
        start = -1 if full_only else 0
        k = self.signal[start:] + v / n
        # Gaussian marginal likelihood of the moment vector, unrelated to NEF ridge.
        chol = torch.linalg.cholesky((k + k.mT) / 2)
        precision_b = torch.cholesky_solve(b[:, None].expand(len(k), -1, -1), chol)
        energy = (b @ precision_b).flatten()
        criterion = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(1) + len(b) * energy.log()
        return (self.cross[start:] @ precision_b).squeeze(-1), criterion

    def fit(self, b, n):
        """All inputs to model selection are contained in the sample means and count."""
        plain = self.plain @ b
        if not torch.count_nonzero(b):
            # No fitted direction. Report the fallback Gram-whitened design
            # even when there is no component selection to summarize.
            chol = torch.linalg.cholesky(self.gram)
            _, diag = r.inverse_map(torch.linalg.solve_triangular(chol, self.a, upper=False))
            return dict.fromkeys(ARMS[:-2], plain), dict(gram=0, fitted=0, weighted=diag)
        gram, first = self.candidates(b, n, self.gram)
        initial = gram[-1]
        v = self.gram
        if torch.count_nonzero(initial):
            v = self.moments.covariance(initial / initial.norm(), p.NOISE)
        final, second = self.candidates(b, n, v)
        g, f = int(first.argmin()), int(second.argmin())
        unweighted, _ = self.candidates(
            b, n, torch.eye(len(b), dtype=b.dtype) * (1 + p.NOISE**2), True
        )
        chol = torch.linalg.cholesky((v + v.T) / 2)
        white = torch.linalg.solve_triangular(chol, self.a, upper=False)
        inv, diag = r.inverse_map(white)
        weighted = inv @ torch.linalg.solve_triangular(chol, b[:, None], upper=False).flatten()
        return dict(
            plain=plain,
            weighted=weighted,
            full_i=unweighted[-1],
            full_g=initial,
            full_v=final[-1],
            pick_g=gram[g],
            freeze=final[g],
            pick_v=final[f],
        ), dict(gram=g + 1, fitted=f + 1, weighted=diag)

    def previous(self, b):
        """The earlier 15-coefficient estimator, using the same low moments."""
        linear = self.low.sum(1) == 1
        m = self.low[linear].to(b.dtype).T @ b[: len(self.low)][linear]
        pairs = torch.eye(len(m), dtype=torch.long)
        index = pairs[:, None] + pairs
        lookup = (index[:, :, None] == self.low).all(-1).long().argmax(-1)
        h = b[lookup] * (1 + torch.eye(len(m), dtype=b.dtype)).sqrt()
        return pw.Problem.from_means(m, h, self.w, b[len(self.low) :]).fit()[0]
