"""Check prefix discovery, nested locks and learned-channel deployment."""

from unittest.mock import patch

import learned_core as m
import run_compose as t
import torch

c, g, s, u = t.c, t.g, t.s, t.u
close = torch.testing.assert_close
SEED = 997


def exact(actual, expected):
    close(actual, expected, rtol=0, atol=0)


def match(model, reference):
    for name, field in vars(reference.bank).items():
        exact(getattr(model.bank, name), field)
    exact(model.bias, reference.bias)
    if reference.signal is not None:
        for name, field in vars(reference.signal).items():
            exact(getattr(model.signal, name), field)


def ordering(models, x, noisy, initial):
    _, y = s.labels(noisy)
    base = initial[c.ORDER]
    warm = g.Bank.start(base, x, y)
    for i in range(m.WARM):
        proposal, _ = g.proposals(
            "gain", warm.units, initial, x, warm.residual, g.draw(SEED, i, len(x))
        )
        warm, _ = g.step(warm, proposal, x, y)
    assert not torch.equal(warm.units, base.expand_as(warm.units))
    for row, values in enumerate(warm.values):
        wide = c.compose_prune.prune(
            (values @ values.T)[None], (values @ y[row, :, None])[None], 17, g.ALPHA, 0
        ).squeeze(0)
        subset = values[wide]
        narrow = c.compose_prune.prune(
            (subset @ subset.T)[None], (subset @ y[row, :, None])[None], 4, g.ALPHA, 0
        ).squeeze(0)
        small = wide[narrow]
        indices = torch.arange(g.WIDTH)
        order = torch.cat(
            (small, wide[~torch.isin(wide, small)], indices[~torch.isin(indices, wide)])
        )
        exact(models["checkpoint"].bank.units[row], warm.units[row, order])


def deployment(models, x, noisy, k):
    start = m.PREFIX
    checkpoint = models["checkpoint"].bank
    core = checkpoint.units[:, :k]
    true_parts, null_parts = (models[f"{key}_{k}"].signal for key in ("parts", "null_parts"))
    exact(true_parts.center, null_parts.center)
    exact(true_parts.scale, null_parts.scale)
    exact(models[f"whole_{k}"].signal.weights, true_parts.weights)
    assert not torch.equal(true_parts.weights, null_parts.weights)

    raw = g.activities(core, x[:start])
    _, y = s.labels(noisy[:start])
    perm = torch.randperm(start, generator=c.subrng(SEED, "composition_permute"))
    for channel, labels in ((true_parts, y), (null_parts, y[:, perm])):
        ref = s.refit(core, x[:start], labels)
        parts = channel.components(raw)
        close(parts.sum(1), ref.predict(x[:start]), rtol=1e-9, atol=1e-9)
        kind = core[:, :, 5]
        mask = kind[:, :, None] != torch.arange(len(g.ACTS))
        assert (channel.weights[mask] == 0).all()
        close(channel.covariance, (parts @ parts.mT) / start, rtol=1e-9, atol=1e-9)
        route = c.routes(SEED, m.WARM, channel, True)
        mix = route[:, :, 1:] @ parts
        close(mix.square().mean(2) + route[:, :, 0].square(), torch.ones_like(mix[:, :, 0]))

    for arm in m.CORE_ARMS:
        model = models[f"{arm}_{k}"]
        b = model.bank
        exact(b.units[:, :k, :6], core)
        assert (b.objective <= checkpoint.objective).all() or arm == "plain_parts"
        if model.signal is None:
            assert (model.count() == 0).all()
        else:
            assert (b.units[:, :k, 7:] == 0).all()
            assert (model.count() <= g.WIDTH - k).all()
            assert model.count().max() > 0
            z = model.signal.components(g.activities(core, x[start:]))
            raw = c.activities(b.units, x[start:], z)
            close((raw - b.center) / b.scale, b.values, rtol=1e-9, atol=1e-9)
    plain = models[f"plain_parts_{k}"].bank
    routed = models[f"parts_{k}"].bank
    exact(plain.units, routed.units[:, :, :6])
    assert plain.units.untyped_storage().data_ptr() != routed.units.untyped_storage().data_ptr()
    _, y = s.labels(noisy[start:])
    exact(plain.readout, s.refit(plain.units, x[start:], y).readout)


def splits(models, x, noisy, initial):
    altered = noisy.clone()
    altered[: m.PREFIX, 0] = altered[: m.PREFIX, 0].flip(0)
    altered[m.PREFIX :, 1] = altered[m.PREFIX :, 1].flip(0)
    others = m.fit(x, altered, initial, SEED, (4,))
    a, b = (v["checkpoint"].bank.units for v in (models, others))
    assert not torch.equal(a[0], b[0])
    exact(a[1:], b[1:])
    for arm in ("whole_4", "parts_4", "null_parts_4"):
        signal, other = (v[arm].signal for v in (models, others))
        assert not torch.equal(signal.weights[0], other.weights[0])
        exact(signal.weights[1:], other.weights[1:])
    for arm, other in others.items():
        exact(models[arm].bank.units[2], other.bank.units[2])
        exact(models[arm].predict(x[:100])[2], other.predict(x[:100])[2])


def fallback(x, initial):
    units = initial[:1].expand(2, g.WIDTH, -1)
    residual = torch.zeros((len(units), len(x)), dtype=x.dtype)
    draw = g.draw(SEED, 0, len(x))
    parents, missing = g.parents(units, initial, draw)
    assert (missing == (g.TYPES != 0).sum()).all()
    exact(parents[:, g.TYPES != 0], initial[g.TYPES != 0].expand(len(units), -1, -1))
    proposals, _ = g.proposals("gain", units, initial, x, residual, draw)
    exact(proposals[:, :, 5], g.TYPES.expand(len(units), -1).to(x.dtype))


def checks():
    x, noise, _ = u.p.streams(SEED, 3, u.N)
    pop = u.neurons.Population(SEED)
    initial = g.initial(pop.parameters())
    teacher = t.Teachers(pop, u.inputs(SEED, "calibration", u.CAL))
    noisy = teacher.targets(x)[:, [2, 10, 17]] + 0.1 * noise[:, None]
    with patch.object(g, "proposals", wraps=g.proposals) as proposals:
        models = m.fit(x, noisy, initial, SEED, m.CORES)
    assert tuple(models) == m.arms(m.CORES)
    for call in proposals.call_args_list:
        exact(call.args[2], initial)
    fallback(x, initial)

    baseline = initial[c.ORDER]
    for arm in ("initial", "free"):
        match(models[arm], c.evolve(arm, x, noisy, baseline, SEED)[0])
    ordering(models, x[: m.PREFIX], noisy[: m.PREFIX], initial)
    for arm, model in models.items():
        start = 0 if arm in ("initial", "free") else m.PREFIX
        assert model.bank.units.size(1) == g.WIDTH
        close(
            model.predict(x[start:]), noisy[start:].T - model.bank.residual, rtol=1e-9, atol=1e-9
        )
        close(model.predict(x[:30]), model.predict(x[:500])[:, :30], rtol=1e-9, atol=1e-9)
    for k in m.CORES:
        deployment(models, x, noisy, k)

    for chosen in ((17,), (4,)):
        repeated = m.fit(x, noisy, initial, SEED, chosen)
        assert tuple(repeated) == m.arms(chosen)
        for arm, model in repeated.items():
            match(model, models[arm])
    splits(models, x, noisy, initial)


if __name__ == "__main__":
    t.r.configure()
    state = torch.random.get_rng_state()
    checks()
    exact(torch.random.get_rng_state(), state)
    print(
        "Passed nested selection, prefix and suffix isolation, matched arms, deployment, and RNG"
    )
