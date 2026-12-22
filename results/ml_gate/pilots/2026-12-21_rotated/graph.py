"""Fixed-width turnover with train-standardized single-neuron inputs."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import compose as c
import growth as g
import growth_prune
import torch

from benchmarks.ml_gate.tasks import subrng


class Links(NamedTuple):
    parent: torch.Tensor
    depth: torch.Tensor
    angle: torch.Tensor

    @classmethod
    def roots(cls, units):
        shape = units.shape[:-1]
        return cls(
            units.new_full(shape, -1, dtype=torch.long),
            units.new_zeros(shape, dtype=torch.long),
            units.new_zeros(shape),
        )


def _route_draws(seed, i):
    u = torch.rand(g.WIDTH, dtype=g.of.DTYPE, generator=subrng(seed, "graph_parent", i))
    theta = torch.rand(g.WIDTH, dtype=g.of.DTYPE, generator=subrng(seed, "composition_angle", i))
    return u, (theta - 0.5) * math.pi


def _route(units, incumbent, u, theta, stride, recursive):
    links = Links.roots(units)
    slots = slice(1, None, stride)
    eligible = torch.ones_like(incumbent.parent, dtype=torch.bool)
    if not recursive:
        eligible = incumbent.parent < 0
    order = (~eligible).long().argsort(dim=1, stable=True)
    rank = (eligible.sum(1, keepdim=True) * u[slots]).long()
    chosen = order.gather(1, rank)
    links.parent[:, slots] = chosen
    links.depth[:, slots] = incumbent.depth.gather(1, chosen) + 1
    links.angle[:, slots] = theta[slots]
    return links


def _affine(units, x):
    flat = units.reshape(-1, 6)
    return (flat[:, :3] @ x.T - flat[:, 4:5]).reshape(*units.shape[:-1], len(x))


def _activate(units, affine):
    v = (affine * units[..., 3:4]).flatten(0, -2)
    kinds = units[..., 5].flatten()
    raw = torch.empty_like(v)
    for kind, act in enumerate(g.ACTS):
        idx = torch.where(kinds == kind)[0]
        raw.index_copy_(0, idx, act(v.index_select(0, idx)))
    return raw.view_as(affine)


def _mix(affine, parent, theta):
    return theta.cos()[:, None] * affine + theta.sin()[:, None] * parent


def _proposal_activities(units, x, values, links):
    affine = _affine(units, x)
    row, child = torch.where(links.parent >= 0)
    parent = values[row, links.parent[row, child]]
    affine[row, child] = _mix(affine[row, child], parent, links.angle[row, child])
    return _activate(units, affine)


def _prune(gram, cross, width, parent):
    """Apply the existing OBS schedule with a new leaf mask each deletion batch."""
    batch, n, _ = gram.shape
    keep = torch.arange(n, device=gram.device).expand(batch, -1)
    rows = torch.arange(batch, device=gram.device)
    while n > width:
        n_drop = min(max(1, n // 10), n - width)
        # Parent references stay in original pool coordinates throughout pruning.
        live_parent = parent.gather(1, keep)
        protected = (live_parent[:, :, None] == keep[:, None, :]).any(1)
        scores = growth_prune.saliency(gram, cross, g.ALPHA).masked_fill(protected, torch.inf)
        order = scores.argsort(dim=1, stable=True)
        survivors = order[:, n_drop:].sort(dim=1).values
        keep = keep.gather(1, survivors)
        n -= n_drop
        if n > width:
            gram = gram[rows[:, None, None], survivors[:, :, None], survivors[:, None, :]]
            cross = cross[rows[:, None], survivors]
    return keep


def _compact(links, keep):
    parent = links.parent.gather(1, keep)
    # Each kept pool index is unique, and protected parents must also be kept.
    remap = torch.full_like(links.parent, -1)
    remap.scatter_(1, keep, torch.arange(keep.size(1), device=keep.device).expand_as(keep))
    return Links(
        remap.gather(1, parent.clamp_min(0)).masked_fill(parent < 0, -1),
        links.depth.gather(1, keep),
        links.angle.gather(1, keep),
    )


def _select(candidate, old, accept):
    mask = accept.view(-1, *([1] * (candidate.ndim - 1)))
    return torch.where(mask, candidate, old)


def _step(bank, incumbent, units, raw, routes, y):
    new = (units, *g.standardize(raw))
    pool = tuple(
        torch.cat(pair, 1)
        for pair in zip((bank.units, bank.values, bank.center, bank.scale), new, strict=True)
    )
    links = Links(*(torch.cat(pair, 1) for pair in zip(incumbent, routes, strict=True)))
    values = pool[1]
    keep = _prune(values @ values.mT, values @ y[:, :, None], g.WIDTH, links.parent)
    trial = g.Bank.fit(*(v.gather(1, keep[:, :, None].expand(-1, -1, v.size(2))) for v in pool), y)
    accept = trial.objective < bank.objective
    for name, old in vars(bank).items():
        setattr(trial, name, _select(getattr(trial, name), old, accept))
    compact = _compact(links, keep)
    return trial, Links(*(_select(*pair, accept) for pair in zip(compact, incumbent, strict=True)))


@dataclass
class Model:
    bank: g.Bank
    bias: torch.Tensor
    parent: torch.Tensor
    depth: torch.Tensor
    angle: torch.Tensor
    plain_bank: g.Bank

    def _values(self, x):
        bank = self.bank
        if self.plain_bank is bank:
            return (g.activities(bank.units, x) - bank.center) / bank.scale
        affine = _affine(bank.units, x)
        values = torch.empty_like(affine)
        for level in range(int(self.depth.max()) + 1):
            row, child = torch.where(self.depth == level)
            v = affine[row, child]
            if level:
                parent = values[row, self.parent[row, child]]
                v = _mix(v, parent, self.angle[row, child])
            raw = _activate(bank.units[row, child], v)
            values[row, child] = (raw - bank.center[row, child]) / bank.scale[row, child]
        return values

    def predict(self, x):
        return (self._values(x).mT @ self.bank.readout).squeeze(2) + self.bias[:, None]

    def plain_predict(self, x):
        return self.plain_bank.predict(x) + self.bias[:, None]


@torch.no_grad()
def fit(x, noisy, initial, seed, strides):
    """Fit all arms on the same labeled rows, with a shared first ordinary round."""
    bias, y = c.s.labels(noisy)
    start = g.Bank.start(initial[c.ORDER], x, y)
    roots = Links.roots(start.units)
    models = {"initial": Model(start, bias, *roots, start)}

    def propose(bank, random):
        return g.proposals("gain", bank.units, initial, x, bank.residual, random)[0]

    units = propose(start, g.draw(seed, 0, len(x)))
    free = c.step(start, units, g.activities(units, x), y, 0)
    arms = {
        f"{mode}_{stride}": (stride, mode == "recursive")
        for stride in strides
        for mode in ("shallow", "recursive")
    }
    states = dict.fromkeys(arms, (free, roots))
    for i in range(1, g.ROUNDS):
        random = g.draw(seed, i, len(x))
        units = propose(free, random)
        free = c.step(free, units, g.activities(units, x), y, 0)
        u, theta = _route_draws(seed, i)
        for name, (stride, recursive) in arms.items():
            bank, links = states[name]
            units = propose(bank, random)
            routes = _route(units, links, u, theta, stride, recursive)
            raw = _proposal_activities(units, x, bank.values, routes)
            states[name] = _step(bank, links, units, raw, routes, y)

    models["free"] = Model(free, bias, *roots, free)
    for name, (bank, links) in states.items():
        models[name] = Model(bank, bias, *links, c.s.refit(bank.units, x, y))
    return models
