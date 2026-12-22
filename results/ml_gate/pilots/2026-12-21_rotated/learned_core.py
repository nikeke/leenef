"""Learn frozen cores by prefix turnover and nested OBS pruning."""

from dataclasses import dataclass

import run_compose as t
import torch

c, g, s = t.c, t.g, t.s
PREFIX = c.PREFIX
WARM = 4
CORES = (c.CORE, 4)
FLAT = ("initial", "free", "checkpoint", "continue")
CORE_ARMS = ("locked", "whole", "parts", "null_parts", "plain_parts")


def arms(cores):
    return (*FLAT, *(f"{arm}_{k}" for k in cores for arm in CORE_ARMS))


@dataclass
class Model(c.Model):
    core_size: int

    def predict(self, x):
        b = self.bank
        k = self.core_size
        core = g.activities(b.units[:, :k, :6], x)
        components = self.signal.components(core)
        raw = torch.cat((core, c.activities(b.units[:, k:], x, components)), 1)
        values = (raw - b.center) / b.scale
        return (values.mT @ b.readout).squeeze(2) + self.bias[:, None]


def evolve(bank, x, y, fallback, seed, rounds, protected=0, signal=None, parts=False):
    if signal is not None:
        components = signal.components(g.activities(bank.units[:, :protected], x))
        # The checkpoint is used by every arm. Wrap its fields in a routed bank.
        bank = g.Bank(**(vars(bank) | {"units": c.plain(bank.units)}))
    for i in rounds:
        template, _ = g.proposals(
            "gain", bank.units[:, :, :6], fallback, x, bank.residual, g.draw(seed, i, len(x))
        )
        if signal is None:
            children = template
            raw = g.activities(template, x)
        else:
            route = c.routes(seed, i, signal, parts)
            children = torch.cat((template, route), 2)
            raw = c.activities(children, x, components)
        bank = c.step(bank, children, raw, y, protected)
    return bank


def order_survivors(bank, y):
    """Preserve original order within the nested survivor and discarded blocks."""
    wide, narrow = CORES
    values = bank.values
    keep_wide = c.compose_prune.prune(values @ values.mT, values @ y[:, :, None], wide, g.ALPHA, 0)
    values = values.gather(1, keep_wide[:, :, None].expand(-1, -1, values.size(2)))
    keep_narrow = c.compose_prune.prune(
        values @ values.mT, values @ y[:, :, None], narrow, g.ALPHA, 0
    )
    blocks = torch.full_like(bank.units[:, :, 5], 2, dtype=torch.long)
    blocks.scatter_(1, keep_wide, 1)
    blocks.scatter_(1, keep_wide.gather(1, keep_narrow), 0)
    order = blocks.argsort(dim=1, stable=True)
    return bank.units.gather(1, order[:, :, None].expand_as(bank.units))


def signals(units, x, y, seed):
    """Group a joint prefix ridge decoder by the survivor types for each target."""
    raw = g.activities(units, x)
    values, center, scale = g.standardize(raw)
    gram = values @ values.mT
    group = torch.nn.functional.one_hot(units[:, :, 5].long(), len(g.ACTS)).to(values)
    perm = torch.randperm(len(x), generator=c.subrng(seed, "composition_permute"))

    def fit_channel(labels):
        decoder = g.solve_from_normal_equations(gram, values @ labels[:, :, None], alpha=g.ALPHA)
        weights = decoder * group
        covariance = (weights.mT @ gram @ weights) / len(x)
        return c.Signal(center.clone(), scale.clone(), weights, covariance)

    return fit_channel(y), fit_channel(y[:, perm])


@torch.no_grad()
def fit(x, noisy, initial, seed, cores):
    base = initial[c.ORDER]
    models = {arm: c.evolve(arm, x, noisy, base, seed)[0] for arm in ("initial", "free")}

    prefix_x, suffix_x = x[:PREFIX], x[PREFIX:]
    _, prefix_y = s.labels(noisy[:PREFIX])
    bias, suffix_y = s.labels(noisy[PREFIX:])
    warm = g.Bank.start(base, prefix_x, prefix_y)
    warm = evolve(warm, prefix_x, prefix_y, initial, seed, range(WARM))
    units = order_survivors(warm, prefix_y)
    checkpoint = s.refit(units, suffix_x, suffix_y)
    models["checkpoint"] = c.Model(checkpoint, bias.clone(), None)
    rounds = range(WARM, g.ROUNDS)
    models["continue"] = c.Model(
        evolve(checkpoint, suffix_x, suffix_y, initial, seed, rounds), bias.clone(), None
    )

    for k in cores:
        signal, null = signals(units[:, :k], prefix_x, prefix_y, seed)
        models[f"locked_{k}"] = c.Model(
            evolve(checkpoint, suffix_x, suffix_y, initial, seed, rounds, protected=k),
            bias.clone(),
            None,
        )
        for arm, channel in (("whole", signal), ("parts", signal), ("null_parts", null)):
            bank = evolve(
                checkpoint, suffix_x, suffix_y, initial, seed, rounds, k, channel, arm != "whole"
            )
            frozen = c.Signal(*(field.clone() for field in vars(channel).values()))
            models[f"{arm}_{k}"] = Model(bank, bias.clone(), frozen, k)
        plain = models[f"parts_{k}"].bank.units[:, :, :6].clone()
        models[f"plain_parts_{k}"] = c.Model(
            s.refit(plain, suffix_x, suffix_y), bias.clone(), None
        )
    return models
