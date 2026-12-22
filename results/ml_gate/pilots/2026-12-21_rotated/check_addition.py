"""Check the marginal fits, frozen routes, and deployment on smoke seeds."""

import math
from unittest.mock import patch

import addition as a
import torch
from torch.nn.functional import one_hot

from leenef.solvers import regularization_strength, solve_from_normal_equations

t, c, g, s = a.t, a.c, a.g, a.s
close = torch.testing.assert_close


def data(seed):
    x, noise, _ = t.u.p.streams(seed, 3, 256)
    pop = t.u.neurons.Population(seed)
    teacher = t.Teachers(pop, t.u.inputs(seed, "calibration", 512))
    noisy = teacher.targets(x)[:, [2, 10, 17]] + 0.1 * noise[:, None]
    return x, noisy, g.initial(pop.parameters()), t.u.inputs(seed, "test", 79)


def replay(x, noisy, base, seed, age):
    base = base[c.ORDER]
    if age == 0:
        model, _ = c.evolve("initial", x, noisy, base, seed)
    else:
        with patch.object(g, "ROUNDS", age):
            model, _ = c.evolve("free", x, noisy, base, seed)
    return model.bank


def reference_routes(bank, y, seed, age):
    theta = torch.rand(g.WIDTH, generator=c.subrng(seed, "composition_angle", age), dtype=y.dtype)
    theta = (theta - 0.5) * math.pi
    chosen = torch.randint(
        g.WIDTH, (g.WIDTH,), generator=c.subrng(seed, "composition_single", age)
    )
    signs = torch.randint(2, (g.WIDTH, 4), generator=c.subrng(seed, "composition_sign", age))
    signs = (2 * signs - 1).to(y)
    perm = torch.randperm(y.size(1), generator=c.subrng(seed, "composition_permute", age))
    null = g.Bank.fit(bank.units, bank.values, bank.center, bank.scale, y[:, perm])
    groups = one_hot(bank.units[:, :, 5].long(), len(g.ACTS)).to(y)

    def components(readout):
        return (readout * groups).mT @ bank.values

    real, shuffled = components(bank.readout), components(null.readout)
    signals = {
        "single": bank.values[:, chosen],
        "whole": real.sum(1, keepdim=True).expand(-1, g.WIDTH, -1),
        "parts": signs @ real,
        "null_whole": shuffled.sum(1, keepdim=True).expand(-1, g.WIDTH, -1),
        "null_parts": signs @ shuffled,
    }
    return theta, {arm: z / z.square().mean(2, keepdim=True).sqrt() for arm, z in signals.items()}


def activated(template, x, theta, z):
    affine = template[:, :, :3] @ x.T - template[:, :, 4:5]
    mixed = theta.cos()[:, :, None] * affine + theta.sin()[:, :, None] * z
    pre = template[:, :, 3:4] * mixed
    kinds = template[:, :, 5:6]
    out = torch.zeros_like(pre)
    for kind, func in enumerate(g.ACTS):
        out = torch.where(kinds == kind, func(pre), out)
    return out


def exhaustive(bank, values, y):
    """Direct width-35 normal equations for every proposal in one batch."""
    candidates = values.unsqueeze(2)
    frozen = bank.values[:, None].expand(-1, values.size(1), -1, -1)
    design = torch.cat((frozen, candidates), 2)
    gram = design @ design.mT
    decoder = solve_from_normal_equations(gram, design @ y[:, None, :, None], alpha=g.ALPHA)
    residual = y[:, None] - (design.mT @ decoder).squeeze(3)
    ridge = regularization_strength(gram, alpha=g.ALPHA)
    objective = residual.square().sum(2) + ridge * decoder.square().sum((2, 3))
    return decoder, objective


def check_checkpoint(models, bank, x, noisy, base, seed, age, test, check_exhaustive):
    bias, y = s.labels(noisy)
    targets = torch.arange(len(y))
    template, _ = g.proposals(
        "gain", bank.units, base, x, bank.residual, g.draw(seed, age, len(x))
    )
    start = models["base"]
    close(start.frozen.units, bank.units, rtol=0, atol=0)
    close(start.frozen.center, bank.center)
    close(start.frozen.scale, bank.scale)
    close(start.readout, bank.readout)
    close(start.objective, bank.objective)
    assert (start.slot == -1).all()
    close(start.predict(test), bank.predict(test) + bias[:, None])
    close(start.predict(x), noisy.T - bank.residual)

    gram = bank.values @ bank.values.mT
    theta, weights = a.routing(bank, gram, y, seed, age)
    ref_theta, signals = reference_routes(bank, y, seed, age)
    close(theta, ref_theta, rtol=0, atol=0)
    assert (theta[::2] != 0).all() and (theta[1::2] != 0).all()
    for arm, w in weights.items():
        close(w @ bank.values, signals[arm])

    with patch.object(g, "activities", wraps=g.activities) as ordinary:
        with patch.object(c, "activities", wraps=c.activities) as routed:
            predictions = a.predict(models, test)
    assert ordinary.call_count == 2
    assert ordinary.call_args_list[0].args[0].size(1) == g.WIDTH
    assert ordinary.call_args_list[1].args[0].size(1) == 1
    assert routed.call_count == len(models) - 2
    assert all(call.args[0].size(1) == 1 for call in routed.call_args_list)
    chunks = [a.predict(models, q) for q in test.split(22)]

    for arm, model in models.items():
        close(model.predict(test), predictions[arm])
        close(predictions[arm], torch.cat([chunk[arm] for chunk in chunks], 1))
        assert model.frozen is start.frozen
        assert len(model.digest(0)) == 64 and int(model.digest(0), 16) > 0
        if arm == "base":
            continue

        slot = model.slot
        assert ((0 <= slot) & (slot < g.WIDTH)).all()
        assert model.readout.size(1) == g.WIDTH + 1
        assert (model.objective <= start.objective).all()
        close(model.extra.units[:, 0, :6], template[targets, slot], rtol=0, atol=0)
        if arm == "raw":
            raw = g.activities(template, x)
        else:
            channel = arm.removesuffix("_half")
            angle = ref_theta / 2 if arm.endswith("_half") else ref_theta
            raw = activated(template, x, angle[None], signals[channel])
            assert model.extra.units.size(2) == g.WIDTH + 7
            close(model.extra.units[:, 0, 6], angle[slot].cos())
            close(
                model.extra.units[:, :, 7:] @ bank.values,
                (angle.sin()[None, :, None] * signals[channel])[targets, slot][:, None],
            )
        normalized, center, scale = g.standardize(raw)
        close(model.extra.center, center[targets, slot][:, None])
        close(model.extra.scale, scale[targets, slot][:, None])
        chosen = normalized[targets, slot][:, None]
        train = torch.cat((bank.values, chosen), 1)
        close(model.predict(x), (train.mT @ model.readout).squeeze(2) + bias[:, None])

        extra = model.extra
        if arm == "raw":
            test_raw = g.activities(extra.units, test)
        else:
            test_frozen = (g.activities(bank.units, test) - bank.center) / bank.scale
            z = (weights[channel] @ test_frozen)[targets, slot][:, None]
            test_raw = activated(extra.units, test, angle[slot][:, None], z)
        close(
            extra.values(test, start.frozen.values(test)), (test_raw - extra.center) / extra.scale
        )

        if check_exhaustive:
            decoders, losses = exhaustive(bank, normalized, y)
            close(a.reductions(bank, gram, normalized), bank.objective[:, None] - losses)
            close(slot, losses.argmin(1), rtol=0, atol=0)
            close(model.readout, decoders[targets, slot])
            close(model.objective, losses[targets, slot])


def checks():
    for seed in range(995, 999):
        x, noisy, base, test = data(seed)
        regular = a.fit(x, noisy, base, seed)
        gentle = a.fit(x, noisy, base, seed, gentle=True)
        assert tuple(regular) == tuple(gentle) == a.AGES
        for age in a.AGES:
            assert tuple(regular[age]) == a.arms(False)
            assert tuple(gentle[age]) == a.arms(True)
            for arm, model in regular[age].items():
                other = gentle[age][arm]
                close(model.slot, other.slot)
                close(model.objective, other.objective, rtol=0, atol=0)
                assert [model.digest(j) for j in range(noisy.size(1))] == [
                    other.digest(j) for j in range(noisy.size(1))
                ]
            check_checkpoint(
                gentle[age],
                replay(x, noisy, base, seed, age),
                x,
                noisy,
                base,
                seed,
                age,
                test,
                check_exhaustive=seed == 997,
            )


if __name__ == "__main__":
    t.r.configure()
    state = torch.random.get_rng_state()
    checks()
    assert torch.equal(state, torch.random.get_rng_state())
    print(
        "Frozen replay, exact objective, matched routes, prediction, gentle, and RNG checks passed"
    )
