"""Check prefix decisions, isolation and agreement with the preceding turnover pilot."""

import run_stopping as s
import torch

g, u = s.g, s.u
close = torch.testing.assert_close
SEED = 993


def select(loss):
    return s.validate(s.validation_margins(loss))


def rules():
    stats = torch.tensor([1.0, 33, 3932], dtype=torch.float64).repeat(4, g.ROUNDS, 1)
    stats[1:, :, 0] = 4
    stats[2, 2, 0] = 1
    stats[3, 0, 0] = 1
    choices = s.screen(stats)
    assert choices["start"].tolist() == [0, 12, 12, 0]
    assert choices["stop"].tolist() == [0, 12, 2, 0]
    loss = torch.tensor([[1.0, 1, 1, 1], [0, 0, 4, 0], [0, 0, 0, 0]])
    assert select(torch.stack((loss, loss * 0, loss.flip(0)))).tolist() == [1, 0, 0]
    # Pairing removes common difficulty across examples.
    assert select((loss + torch.arange(4) * 100)[None]).item() == 1


def isolation():
    x, noise, _ = u.p.streams(SEED, 3, u.N)
    pop = u.neurons.Population(SEED)
    base = g.initial(pop.parameters())
    targets = pop.targets(x)
    assert s.r.FAMILIES[1:4] == ("abs", "wave", "bump")
    assert s.r.FAMILIES[6:9] == u.BETWEEN
    augmented = s.augment(targets, torch.ones(10))
    close(augmented[:, :10], targets)
    close(
        augmented[:, 10:],
        torch.cat([targets[:, 1:4] + a * targets[:, 6:9] for a in s.STRENGTHS], 1),
    )
    noisy = targets[:, [2, 7]] + 0.1 * noise[:, None]
    bundle = s.fit(x, noisy, base, SEED)
    units, choices, bias, y, stats, _, _ = bundle
    close(bias, noisy.mean(0))
    assert stats.shape == (2, g.ROUNDS, 3)
    ref = s.r.fit(x, noisy, base, SEED)[1]
    for arm, old in (("initial", "initial"), ("twelve", "gain")):
        model = s.refit(units[arm], x, y)
        close(model.units, ref[old].units, rtol=0, atol=0)
        close(model.predict(x), ref[old].predict(x))
    # Modifying validation labels cannot affect the path fitted to the prefix.
    altered = noisy.clone()
    altered[s.PREFIX :] += 100
    other = s.fit(x, altered, base, SEED)
    close(other[0]["split"], units["split"], rtol=0, atol=0)
    assert not torch.equal(other[-1], bundle[-1])
    _, prefix = s.labels(noisy[: s.PREFIX])
    checkpoints, predictions = s.path(x[: s.PREFIX], prefix, base, SEED, x[s.PREFIX :])
    loss = (
        predictions + noisy[: s.PREFIX].mean(0)[:, None, None] - noisy[s.PREFIX :].T[:, None]
    ).square()
    close(loss.mean(2), bundle[-1])
    close(checkpoints[torch.arange(2), select(loss)], units["validate"])
    # Other output labels may change arbitrarily, including validation labels.
    altered[:, 0] = noisy[:, 0]
    other = s.fit(x, altered, base, SEED)
    for arm in s.ARMS:
        close(units[arm][0], other[0][arm][0], rtol=0, atol=0)
        close(choices[arm][0], other[1][arm][0])
    close(stats[0], other[4][0])
    assert choices["start"].tolist() == [0, 12]


if __name__ == "__main__":
    s.r.configure()
    state = torch.random.get_rng_state()
    rules()
    isolation()
    assert torch.equal(torch.random.get_rng_state(), state)
    print("Decision rules, endpoint parity, split and task isolation, RNG passed")
