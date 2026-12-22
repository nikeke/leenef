"""Estimate a fixed bank's measurement map and working covariance on unlabeled inputs."""

import space as s
import torch

from leenef.solvers import solve_from_normal_equations

RIDGE = (1e-2, "trace")
LIGHT = (1e-6, "trace")


def probes(x, w):
    phase = x @ w.T
    low = s.hc.indices(x.shape[1])
    polynomial = s.hc.features(x, low[low.sum(1) <= 2])
    return torch.cat((polynomial, phase.cos() + phase.sin()), 1)


def groups(sizes):
    labels = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    return torch.diag_embed((torch.arange(len(sizes))[:, None] == labels).to(s.p.DTYPE))


class Reference:
    """The empirical expectations use no training rows, labels or evaluation inputs."""

    def __init__(self, g, raw, standardize):
        self.g = g
        self.center = raw.mean(0) if standardize else raw.new_zeros(raw.size(1))
        self.scale = raw.std(0, correction=0) if standardize else raw.new_ones(raw.size(1))
        if not (self.scale > 0).all():
            raise ValueError("constant activity in reference sample")
        self.phi = self.transform(raw)
        self.design = g.T @ self.phi / len(g)
        self.second = g.T @ g / len(g)
        self.activity_gram = self.phi.T @ self.phi / len(g)

    def transform(self, raw):
        return (raw - self.center) / self.scale

    def gram(self):
        return self.second

    def covariance(self, c, noise_ratio):
        # The working model has unit prediction power under this reference law.
        # Neuron features can be correlated even after standardization.
        prediction = self.phi @ c
        rms = prediction.square().mean().sqrt()
        if rms == 0:
            return (1 + noise_ratio**2) * self.second
        z = prediction / rms
        mean = self.g.T @ z / len(z)
        return (
            self.g.T @ (self.g * z.square()[:, None]) / len(z)
            - torch.outer(mean, mean)
            + noise_ratio**2 * self.second
        )


class Empirical(s.Bank):
    """Reuse the frozen profile likelihood, posterior means and two-stage rule."""

    def __init__(self, reference, blocks):
        self.moments = reference
        self.a = reference.design
        self.gram = (1 + s.p.NOISE**2) * reference.gram()
        self.blocks = blocks
        self.sizes = blocks.diagonal(dim1=1, dim2=2).sum(1).round().long()
        self.counts = s.MASKS.long() @ self.sizes
        weights = s.MASKS.to(self.a.dtype) / self.counts[:, None]
        self.cross = (weights @ (blocks @ self.a.T).flatten(1)).view(-1, *self.a.T.shape)
        self.signal = self.a @ self.cross
        self.plain, self.diagnostics = s.r.inverse_map(self.a)


def decoders(reference, train, y):
    """Direct neuron sums with either a reference Gram or the matched training Gram."""
    cross = train.T @ y
    observed = train.T @ train
    external = len(train) * reference.activity_gram
    return {
        "ref_ridge": solve_from_normal_equations(external, cross, alpha=RIDGE),
        "ridge": solve_from_normal_equations(observed, cross, alpha=RIDGE),
        "light": solve_from_normal_equations(observed, cross, alpha=LIGHT),
    }
