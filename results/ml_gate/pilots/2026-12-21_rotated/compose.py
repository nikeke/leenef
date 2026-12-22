"""Mutations with optional inputs from a frozen subset of the same population."""

import math
from dataclasses import dataclass

import compose_prune
import growth as g
import run_stopping as s
import torch

from benchmarks.ml_gate.tasks import subrng

PREFIX = 1000
CORE = g.WIDTH // 2
ORDER = torch.cat((torch.arange(0, g.WIDTH, 2), torch.arange(1, g.WIDTH, 2)))
GROUP = torch.nn.functional.one_hot(g.TYPES[::2], 4).to(g.of.DTYPE)
DEEP = ("whole", "parts", "null_whole", "null_parts")
PATHS = ("initial", "free", "free3", "locked", *DEEP)
ARMS = (*PATHS, "plain_whole", "plain_parts")


@dataclass
class Signal:
    center: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor
    covariance: torch.Tensor

    @classmethod
    def fit(cls, raw, y):
        """Use only the prefix, with one joint ridge fit per target."""
        values, center, scale = g.standardize(raw)
        gram = values @ values.mT
        decoder = g.solve_from_normal_equations(gram[0], values[0] @ y.T, alpha=g.ALPHA)
        weights = decoder.T[:, :, None] * GROUP
        covariance = (weights.mT @ gram @ weights) / raw.size(2)
        return cls(center, scale, weights, covariance)

    def components(self, raw):
        return self.weights.mT @ ((raw - self.center) / self.scale)


def signals(base, x, noisy, seed):
    raw = g.activities(base[None, :CORE], x)
    _, y = s.labels(noisy)
    perm = torch.randperm(len(x), generator=subrng(seed, "composition_permute"))
    return Signal.fit(raw, y), Signal.fit(raw, y[:, perm])


def routes(seed, i, signal, parts):
    """Return coefficients on the raw affine input and four decoded contributions."""
    theta = torch.rand(g.WIDTH, generator=subrng(seed, "composition_angle", i), dtype=g.of.DTYPE)
    theta = (theta - 0.5) * math.pi
    theta[::2] = 0
    signs = torch.ones(g.WIDTH, 4, dtype=g.of.DTYPE)
    if parts:
        draw = torch.randint(2, signs.shape, generator=subrng(seed, "composition_sign", i))
        signs = (2 * draw - 1).to(signs)
    variance = ((signs @ signal.covariance) * signs).sum(2)
    if not (variance > 0).all():
        raise ArithmeticError("zero decoded variance")
    mixing = theta.sin()[None, :, None] * signs / variance.sqrt()[:, :, None]
    return torch.cat((theta.cos()[None, :, None].expand_as(mixing[:, :, :1]), mixing), 2)


def plain(units):
    return torch.nn.functional.pad(units, (0, 5)).index_fill(-1, torch.tensor([6]), 1.0)


def activities(units, x, components):
    """First six entries are the inherited raw template, then five routing weights."""
    v = units[:, :, :3] @ x.T - units[:, :, 4:5]
    v = (units[:, :, 6:7] * v + units[:, :, 7:] @ components) * units[:, :, 3:4]
    flat = v.flatten(0, 1)
    kinds = units[:, :, 5].flatten()
    result = torch.empty_like(flat)
    for kind, act in enumerate(g.ACTS):
        idx = torch.where(kinds == kind)[0]
        result.index_copy_(0, idx, act(flat.index_select(0, idx)))
    return result.view_as(v)


def step(bank, children, raw, y, protected):
    fields = (bank.units, bank.values, bank.center, bank.scale)
    new = (children, *g.standardize(raw))
    pool = [torch.cat(pair, 1) for pair in zip(fields, new, strict=True)]
    values = pool[1]
    keep = compose_prune.prune(
        values @ values.mT, values @ y[:, :, None], g.WIDTH, g.ALPHA, protected
    )
    trial = g.Bank.fit(*(v.gather(1, keep[:, :, None].expand(-1, -1, v.size(2))) for v in pool), y)
    accept = trial.objective < bank.objective
    for name, old in vars(bank).items():
        candidate = getattr(trial, name)
        mask = accept.view(-1, *([1] * (candidate.ndim - 1)))
        setattr(trial, name, torch.where(mask, candidate, old))
    return trial


@dataclass
class Model:
    bank: g.Bank
    bias: torch.Tensor
    signal: Signal | None

    def predict(self, x):
        b = self.bank
        if self.signal is None:
            return b.predict(x) + self.bias[:, None]
        # The protected neurons are shared by the skip and the hidden decoder.
        core = g.activities(b.units[:1, :CORE, :6], x)
        z = self.signal.components(core)
        raw = torch.cat((core.expand(len(z), -1, -1), activities(b.units[:, CORE:], x, z)), 1)
        values = (raw - b.center) / b.scale
        return (values.mT @ b.readout).squeeze(2) + self.bias[:, None]

    def count(self):
        return (self.bank.units[:, :, 7:] != 0).any(2).sum(1)


def evolve(arm, x, noisy, base, seed, signal=None):
    bias, y = s.labels(noisy)
    bank = g.Bank.start(base, x, y)
    if arm == "initial":
        return Model(bank, bias, None), None
    # Restore proposal-slot order for fallback parents of extinct types.
    fallback = base[ORDER.argsort()]
    protected = 0 if arm in ("free", "free3") else CORE
    if signal is not None:
        z = signal.components(g.activities(base[None, :CORE], x))
        bank.units = plain(bank.units)
    diagnostic = None
    for i in range(g.ROUNDS):
        template, _ = g.proposals(
            "gain", bank.units[:, :, :6], fallback, x, bank.residual, g.draw(seed, i, len(x))
        )
        if i == 0 or signal is None:
            raw = g.activities(template, x)
            children = template if signal is None else plain(template)
            if i == 0 and arm == "locked":
                stats = s.turnover_f.partial_f(bank.values, g.standardize(raw)[0], y)
                diagnostic = torch.stack(stats, 1)
        else:
            route = routes(seed, i, signal, arm.endswith("parts"))
            children = torch.cat((template, route), 2)
            raw = activities(children, x, z)
        bank = step(bank, children, raw, y, protected)
    return Model(bank, bias, signal), diagnostic


def fit(x, noisy, initial, seed):
    base = initial[ORDER]
    signal, null = signals(base, x[:PREFIX], noisy[:PREFIX], seed)
    models = {}
    for arm in PATHS:
        channel = None
        if arm in DEEP:
            channel = null if arm.startswith("null") else signal
        first = 0 if arm in ("free", "initial") else PREFIX
        models[arm], stats = evolve(arm, x[first:], noisy[first:], base, seed, channel)
        if arm == "locked":
            diagnostic = stats
    # Remove routes without selecting any replacements. Refit on the same suffix.
    bias, y = s.labels(noisy[PREFIX:])
    for arm in ("whole", "parts"):
        units = models[arm].bank.units[:, :, :6]
        models["plain_" + arm] = Model(s.refit(units, x[PREFIX:], y), bias, None)
    passed = s.screen(diagnostic[:, None])["start"] > 0
    return models, diagnostic, passed
