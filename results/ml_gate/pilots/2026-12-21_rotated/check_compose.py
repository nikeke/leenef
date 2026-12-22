"""Check the frozen prediction, matched routes, guarded choice and deployed model."""

import run_compose as t
import torch

c, g, s, u = t.c, t.g, t.s, t.u
close = torch.testing.assert_close
SEED = 997


def channels(base, x, noisy):
    raw = g.activities(base[None, : c.CORE], x)
    signal, null = c.signals(base, x, noisy, SEED)
    _, y = s.labels(noisy)
    ref = g.Bank.start(base[: c.CORE], x, y)
    parts = signal.components(raw)
    close(parts.sum(1), ref.predict(x))
    perm = torch.randperm(len(x), generator=c.subrng(SEED, "composition_permute"))
    shuffled = g.Bank.start(base[: c.CORE], x, y[:, perm])
    close(null.components(raw).sum(1), shuffled.predict(x))
    assert not torch.equal(signal.weights, null.weights)
    for separate in (True, False):
        route = c.routes(SEED, 1, signal, separate)
        mix = route[:, :, 1:] @ parts
        close(mix.square().mean(2) + route[:, :, 0].square(), torch.ones_like(mix[:, :, 0]))
        assert (mix[:, ::2] == 0).all() and (mix[:, 1::2].norm(dim=2) > 0).all()
        if not separate:
            close(route[:, :, 1:], route[:, :, 1:2].expand_as(route[:, :, 1:]))
        templates = base.expand(len(y), -1, -1)
        z = c.activities(torch.cat((templates, route), 2), x, parts)
        close(z[:, ::2], g.activities(templates[:, ::2], x))
        close(c.activities(c.plain(templates), x, parts), g.activities(templates, x))


def checks():
    x, noise, _ = u.p.streams(SEED, 3, u.N)
    pop = u.neurons.Population(SEED)
    initial = g.initial(pop.parameters())
    base = initial[c.ORDER]
    teacher = t.Teachers(pop, u.inputs(SEED, "calibration", u.CAL))
    targets = teacher.targets(x)
    close(targets[:, :10], pop.targets(x))
    close(targets[:, 14:], teacher.targets(x @ teacher.rotation)[:, 10:14])
    noisy = targets[:, [2, 10, 17]] + 0.1 * noise[:, None]
    channels(base, x[: c.PREFIX], noisy[: c.PREFIX])
    models, stats, passed = c.fit(x, noisy, initial, SEED)
    assert passed.tolist() == [False, True, True]
    for arm, model in models.items():
        b = model.bank
        start = 0 if arm in ("initial", "free") else c.PREFIX
        close(model.predict(x[start:]), noisy[start:].T - b.residual, rtol=1e-9, atol=1e-9)
        assert b.units.size(1) == g.WIDTH
        if arm not in ("free", "free3"):
            close(b.units[:, : c.CORE, :6], base[: c.CORE].expand(len(b.units), -1, -1))
        if arm in c.DEEP:
            assert (model.count() <= c.CORE).all() and model.count().max() > 0
            assert (b.units[:, : c.CORE, 7:] == 0).all()
            close(model.predict(x[:30]), model.predict(x[:500])[:, :30])
        else:
            assert (model.count() == 0).all()

    for arm in ("whole", "parts"):
        flat = models["plain_" + arm].bank
        close(flat.units, models[arm].bank.units[:, :, :6])
        raw = g.activities(flat.units, x[c.PREFIX :])
        close(flat.values, g.standardize(raw)[0])
        assert not torch.equal(flat.values, models[arm].bank.values)

    # Unprotected path must agree with original Gain, including fallback slots.
    _, y = s.labels(noisy)
    current = g.Bank.start(base, x, y)
    for i in range(g.ROUNDS):
        child, _ = g.proposals(
            "gain", current.units, initial, x, current.residual, g.draw(SEED, i, len(x))
        )
        current, _ = g.step(current, child, x, y)
    close(models["free"].bank.units, current.units, rtol=0, atol=0)

    # Prefix labels affect the hidden decoder. The locked flat arm and
    # common start check use the suffix alone. Other targets are independent.
    altered = noisy.clone()
    altered[: c.PREFIX, 0] = altered[: c.PREFIX, 0].flip(0)
    altered[c.PREFIX :, 1] = altered[c.PREFIX :, 1].flip(0)
    others, other_stats, _ = c.fit(x, altered, initial, SEED)
    close(stats[0], other_stats[0])
    close(others["locked"].bank.units[0], models["locked"].bank.units[0])
    for arm in c.DEEP:
        signal = models[arm].signal
        assert not torch.equal(signal.weights[0], others[arm].signal.weights[0])
        close(signal.weights[1], others[arm].signal.weights[1])
    for arm in c.ARMS:
        close(others[arm].bank.units[2], models[arm].bank.units[2], rtol=0, atol=0)
        close(others[arm].predict(x[:100])[2], models[arm].predict(x[:100])[2])


if __name__ == "__main__":
    t.r.configure()
    state = torch.random.get_rng_state()
    checks()
    assert torch.equal(torch.random.get_rng_state(), state)
    print("Decoder parity, routes, raw replay, deployment, isolated splits and RNG passed")
