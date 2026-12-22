"""Fixed-width candidate generation and selection with labeled replay."""

from dataclasses import dataclass

import growth_prune
import ordinary_features as of
import torch
from torch.nn.functional import normalize

from benchmarks.ml_gate.tasks import subrng
from leenef.activations import make_activation
from leenef.solvers import regularization_strength, solve_from_normal_equations

METHODS = ("fresh", "mutate", "frequency", "gain", "phd", "guided", "shuffled")
ROUNDS = 12
WIDTH = sum(of.SIZES)
RHO = 0.3
ALPHA = (1e-6, "trace")
KINDS = ("square", "abs", "cos_sin", "gauss")
ACTS = tuple(map(make_activation, KINDS))
TYPES = torch.repeat_interleave(torch.arange(4), torch.tensor([4, 10, 10, 10]))


def initial(parameters):
    """Rows are unit direction, gain, center along the direction, and type."""
    return torch.cat(
        (
            parameters["feature_encoders"],
            *(
                torch.repeat_interleave(parameters[k], torch.tensor(of.SIZES))[:, None]
                for k in ("feature_gains", "feature_centers")
            ),
            TYPES[:, None],
        ),
        1,
    )


def activities(units, x):
    """Return population-by-neuron-by-row activities, batching each activation type."""
    flat = units.reshape(-1, 6)
    v = flat[:, :3] @ x.T
    v.sub_(flat[:, 4:5]).mul_(flat[:, 3:4])
    out = torch.empty_like(v)
    for kind, act in enumerate(ACTS):
        idx = torch.where(flat[:, 5] == kind)[0]
        out.index_copy_(0, idx, act(v.index_select(0, idx)))
    return out.view(*units.shape[:-1], len(x))


def draw(seed, round_id, n):
    def rng(name):
        return subrng(seed, "turnover_" + name, round_id)

    def uniform(name):
        return torch.rand(WIDTH, dtype=of.DTYPE, generator=rng(name))

    return dict(
        direction=torch.randn(WIDTH, 3, generator=rng("direction"), dtype=of.DTYPE),
        gain=torch.randn(WIDTH, generator=rng("gain"), dtype=of.DTYPE),
        parent=uniform("parent"),
        center=uniform("center"),
        permutation=torch.randperm(n, generator=rng("shuffle")),
    )


def centers(method, residual, random):
    n = residual.size(1)
    quantiles = random["center"].expand(len(residual), -1)
    uniform = (quantiles * n).long()
    if method not in ("guided", "shuffled"):
        return uniform
    weights = residual.abs()
    if method == "shuffled":
        weights = weights[:, random["permutation"]]
    cumulative = weights.cumsum(1)
    total = cumulative[:, -1:]
    rows = torch.searchsorted(cumulative, total * quantiles, right=True).clamp_max(n - 1)
    return torch.where(total > 0, rows, uniform)


def parents(units, base, random):
    # One uniform parent within type per proposal slot. Stable sorting puts
    # all eligible parents first without changing their original order.
    same = units[:, None, :, 5] == TYPES[None, :, None]
    count = same.sum(-1)
    rank = (count * random["parent"]).long()
    order = (~same).long().argsort(dim=-1, stable=True)
    indices = order.gather(2, rank[:, :, None]).squeeze(2)
    chosen = units.gather(1, indices[:, :, None].expand(-1, -1, 6))
    return torch.where(count[:, :, None] > 0, chosen, base), (count == 0).sum(1)


def proposals(method, units, base, x, residual, random):
    if method not in METHODS:
        raise ValueError(method)
    local = method not in ("fresh", "phd")
    fallback = TYPES.new_zeros(len(units))
    if local:
        source, fallback = parents(units, base, random)
    else:
        source = base.expand_as(units)
    z = random["direction"].expand(len(units), -1, -1)
    direction = normalize(z, dim=2)
    if method == "phd":
        # Spectral shaping of residual moments, independent of the ridge solver.
        centered = x - x.mean(0)
        moment = (centered.T * residual[:, None, :]) @ centered / len(x)
        eigen, basis = torch.linalg.eigh((moment + moment.mT) / 2)
        root = (basis * eigen.abs().sqrt()[:, None, :]) @ basis.mT
        shaped = z @ root
        threshold = 1e-10 * residual.square().mean(1).sqrt()
        lost = moment.flatten(1).norm(dim=1) <= threshold
        fallback = lost.long() * WIDTH
        direction = torch.where(lost[:, None, None], direction, normalize(shaped, dim=2))
    if local:
        direction = normalize(source[:, :, :3] + RHO * direction, dim=2)
    offset = (x[centers(method, residual, random)] * direction).sum(2)
    if local:
        offset = source[:, :, 4].lerp(offset, RHO)
    gain = source[:, :, 3]
    if method != "mutate":
        # The square and absolute-value responses lose pure gain changes under scaling.
        vary = (TYPES == 2) if method == "frequency" else (TYPES >= 2)
        gain = torch.where(vary, (gain * (RHO * random["gain"]).exp()).clamp(0.25, 6.0), gain)
    result = torch.cat((direction, gain[:, :, None], offset[:, :, None], source[:, :, 5:6]), 2)
    return result, fallback


def standardize(raw):
    scale, center = torch.std_mean(raw, dim=2, correction=0, keepdim=True)
    if not (scale > 0).all():
        raise ValueError("zero variance activity")
    return (raw - center) / scale, center, scale


@dataclass
class Bank:
    units: torch.Tensor
    values: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    readout: torch.Tensor
    residual: torch.Tensor
    objective: torch.Tensor

    @classmethod
    def start(cls, base, x, y):
        raw = activities(base[None], x)
        return cls.fit(
            base.expand(len(y), -1, -1), *(v.expand(len(y), -1, -1) for v in standardize(raw)), y
        )

    @classmethod
    def fit(cls, units, values, center, scale, y):
        gram = values @ values.mT
        decoder = solve_from_normal_equations(gram, values @ y[:, :, None], alpha=ALPHA)
        residual = y - (values.mT @ decoder).squeeze(2)
        loss = residual.square().sum(1) + regularization_strength(
            gram, alpha=ALPHA
        ) * decoder.square().sum((1, 2))
        return cls(units, values, center, scale, decoder, residual, loss)

    def predict(self, x):
        values = (activities(self.units, x) - self.center) / self.scale
        return (values.mT @ self.readout).squeeze(2)


def step(bank, children, x, y):
    new = standardize(activities(children, x))
    fields = (bank.units, bank.values, bank.center, bank.scale)
    pool = [torch.cat((old, add), 1) for old, add in zip(fields, (children, *new), strict=True)]
    values = pool[1]
    keep = growth_prune.prune(values @ values.mT, values @ y[:, :, None], WIDTH, ALPHA)
    reduced = [v.gather(1, keep[:, :, None].expand(-1, -1, v.size(2))) for v in pool]
    trial = Bank.fit(*reduced, y)
    accept = trial.objective < bank.objective
    # Keep the incumbent on ties or if the greedy batch deletion overshoots.
    for field, old in vars(bank).items():
        value = getattr(trial, field)
        mask = accept.view(-1, *([1] * (value.ndim - 1)))
        setattr(trial, field, torch.where(mask, value, old))
    return trial, (keep >= WIDTH).sum(1) * accept
