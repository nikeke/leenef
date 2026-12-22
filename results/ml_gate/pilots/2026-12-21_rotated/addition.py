"""One additional proposal on a frozen checkpoint of ordinary Gain turnover."""

import math
from dataclasses import dataclass

import run_compose as t
import torch
from torch.nn.functional import one_hot

from leenef.solvers import regularization_strength, solve_from_normal_equations

c, g, s = t.c, t.g, t.s
AGES = (0, 4, 12)
ARMS = ("raw", "single", "whole", "parts", "null_whole", "null_parts")


def arms(gentle):
    half = tuple(f"{arm}_half" for arm in ARMS[1:]) if gentle else ()
    return ("base", *ARMS, *half)


@dataclass
class Frozen:
    units: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor

    def values(self, x):
        return (g.activities(self.units, x) - self.center) / self.scale


@dataclass
class Extra:
    units: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor

    def values(self, x, frozen):
        if self.units.size(2) == 6:
            raw = g.activities(self.units, x)
        else:
            raw = c.activities(self.units, x, frozen)
        return (raw - self.center) / self.scale


@dataclass
class Model:
    frozen: Frozen
    extra: Extra | None
    readout: torch.Tensor
    objective: torch.Tensor
    slot: torch.Tensor

    def _predict(self, x, values):
        prediction = (values.mT @ self.readout[:, : g.WIDTH]).squeeze(2)
        if self.extra is not None:
            prediction = prediction + (
                self.extra.values(x, values) * self.readout[:, -1:]
            ).squeeze(1)
        return prediction + self.frozen.bias[:, None]

    def predict(self, x):
        return self._predict(x, self.frozen.values(x))

    def digest(self, j):
        frozen = self.frozen
        fields = [frozen.units, frozen.center, frozen.scale, frozen.bias, self.readout]
        if self.extra is not None:
            fields.extend((self.extra.units, self.extra.center, self.extra.scale))
        return t.u.p.digest(torch.cat([field[j].flatten() for field in fields]))


def predict(models, x):
    """Predict all arms at one age using the same standardized survivor activities."""
    values = models["base"].frozen.values(x)
    return {arm: model._predict(x, values) for arm, model in models.items()}


def routing(bank, gram, y, seed, age):
    """Return the shared angles and unit-RMS weights on the frozen survivor activities."""
    theta = torch.rand(g.WIDTH, generator=c.subrng(seed, "composition_angle", age), dtype=y.dtype)
    theta = (theta - 0.5) * math.pi
    indices = torch.randint(
        g.WIDTH, (g.WIDTH,), generator=c.subrng(seed, "composition_single", age)
    )
    signs = torch.randint(
        2, (g.WIDTH, len(g.ACTS)), generator=c.subrng(seed, "composition_sign", age)
    )
    signs = (2 * signs[:, bank.units[:, :, 5].long()] - 1).transpose(0, 1)
    perm = torch.randperm(y.size(1), generator=c.subrng(seed, "composition_permute", age))
    null = solve_from_normal_equations(gram, bank.values @ y[:, perm, None], alpha=g.ALPHA)
    whole = bank.readout.mT.expand_as(signs)
    null_whole = null.mT.expand_as(signs)
    weights = {
        "single": one_hot(indices, g.WIDTH).to(y).expand_as(signs),
        "whole": whole,
        "parts": whole * signs,
        "null_whole": null_whole,
        "null_parts": null_whole * signs,
    }
    for arm, w in weights.items():
        ms = ((w @ gram) * w).sum(2, keepdim=True) / y.size(1)
        if not (ms > 0).all():
            raise ArithmeticError(f"zero route power for {arm} at age {age}")
        weights[arm] = w / ms.sqrt()
    return theta, weights


def routed(template, theta, weights):
    """Pack the affine-input coefficient and the routed survivor coefficients."""
    cos = theta.cos()[None, :, None].expand(len(template), -1, -1)
    sin = theta.sin()[None, :, None]
    return torch.cat((template, cos, sin * weights), 2)


def reductions(bank, gram, values):
    """Ridge objective reductions for adjoining each column separately."""
    # Every standardized column has squared norm n. The trace per column
    # (and hence the effective ridge penalty) is the same at widths 34 and 35.
    cross = bank.values @ values.mT
    direction = solve_from_normal_equations(gram, cross, alpha=g.ALPHA)
    ridge = regularization_strength(gram, alpha=g.ALPHA)[:, None]
    schur = values.square().sum(2) + ridge - (cross * direction).sum(1)
    if not (schur > 0).all():
        raise ArithmeticError("nonpositive ridge Schur complement")
    gain = (values @ bank.residual[:, :, None]).squeeze(2)
    return gain.square() / schur


def select(bank, frozen, y, gram, units, raw):
    values, center, scale = g.standardize(raw)
    slot = reductions(bank, gram, values).argmax(1)
    targets = torch.arange(len(y))
    winner, column, mean, sd = [v[targets, slot][:, None] for v in (units, values, center, scale)]
    extended = g.Bank.fit(
        torch.cat((bank.units, winner[:, :, :6]), 1),
        torch.cat((bank.values, column), 1),
        torch.cat((bank.center, mean), 1),
        torch.cat((bank.scale, sd), 1),
        y,
    )
    return Model(frozen, Extra(winner, mean, sd), extended.readout, extended.objective, slot)


def checkpoint(bank, bias, x, y, seed, age, template, raw, gentle):
    frozen = Frozen(bank.units, bank.center, bank.scale, bias)
    base = Model(frozen, None, bank.readout, bank.objective, g.TYPES.new_full((len(y),), -1))
    gram = bank.values @ bank.values.mT
    models = {"base": base, "raw": select(bank, frozen, y, gram, template, raw)}
    theta, weights = routing(bank, gram, y, seed, age)
    for arm, w in weights.items():
        units = routed(template, theta, w)
        models[arm] = select(bank, frozen, y, gram, units, c.activities(units, x, bank.values))
    if gentle:
        for arm, w in weights.items():
            units = routed(template, theta / 2, w)
            models[f"{arm}_half"] = select(
                bank, frozen, y, gram, units, c.activities(units, x, bank.values)
            )
    return models


@torch.no_grad()
def fit(x, noisy, base, seed, gentle=False):
    """Fit independent marginal arms from a single ordinary trajectory.

    The incoming initial templates are in canonical proposal-slot order.
    """
    bias, y = s.labels(noisy)
    bank = g.Bank.start(base[c.ORDER], x, y)
    models = {}
    for age in range(g.ROUNDS + 1):
        template, _ = g.proposals(
            "gain", bank.units, base, x, bank.residual, g.draw(seed, age, len(x))
        )
        raw = g.activities(template, x)
        if age in AGES:
            models[age] = checkpoint(bank, bias, x, y, seed, age, template, raw, gentle)
        if age < g.ROUNDS:
            bank = c.step(bank, template, raw, y, protected=0)
    return models
