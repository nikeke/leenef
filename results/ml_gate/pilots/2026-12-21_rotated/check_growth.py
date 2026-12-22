"""Check saliency, fixed-width evolution, randomness and teacher isolation."""

import run_growth as r
import torch

g, u = r.g, r.u
close = torch.testing.assert_close
SEED = 992


def check_costs():
    # Explicitly refit each possible single deletion in one batch.
    rng = u.p.subrng(SEED, "costs")
    x = torch.randn(3, 100, 9, generator=rng, dtype=u.p.DTYPE)
    y = torch.randn(3, 100, 1, generator=rng, dtype=u.p.DTYPE)
    gram = x.mT @ x
    cross = x.mT @ y
    alpha = (0.6, "fixed")

    def objective(a, b):
        c = g.solve_from_normal_equations(a.mT @ a, a.mT @ b, alpha=alpha)
        return ((a @ c - b) ** 2).sum((-1, -2)) + 0.6 * c.square().sum((-1, -2))

    keep = torch.where(~torch.eye(9, dtype=torch.bool))[1].reshape(9, 8)
    reduced = x[:, :, keep].transpose(1, 2)
    costs = objective(reduced, y[:, None]) - objective(x, y)[:, None]
    close(costs, g.growth_prune.saliency(gram, cross, alpha), atol=1e-11, rtol=1e-10)
    ties = g.growth_prune.prune(gram, torch.zeros_like(cross), 4, alpha)
    assert torch.equal(ties, torch.arange(5, 9).expand(3, 4))
    print("All single deletion objectives and tied pruning passed")


def check_growth():
    x, noise, _ = u.p.streams(SEED, 3, u.N)
    pop = u.neurons.Population(SEED)
    params = pop.parameters()
    base = g.initial(
        {k: v for k, v in params.items() if k.startswith("feature_") and k != "feature_means"}
    )
    close(g.activities(base[None], x)[0].T, pop.features(x))
    y = pop.targets(x)[:, 6:9] + 0.1 * noise[:, None]
    labels = (y - y.mean(0)).T.contiguous()
    start = g.Bank.start(base, x, labels)
    draws = g.draw(SEED, 0, len(x))
    proposals = {
        k: g.proposals(k, start.units, base, x, start.residual, draws)[0] for k in g.METHODS
    }
    for units in proposals.values():
        close(units[:, :, 5], base[:, 5].expand(len(labels), -1))
        close(units[:, :, :3].norm(dim=2), torch.ones_like(units[:, :, 3]))
    for other in ("gain", "frequency"):
        close(proposals[other][:, :, :3], proposals["mutate"][:, :, :3])
        close(proposals[other][:, :, 4:], proposals["mutate"][:, :, 4:])
    close(proposals["frequency"][:, g.TYPES != 2], proposals["mutate"][:, g.TYPES != 2])
    close(proposals["frequency"][:, g.TYPES == 2], proposals["gain"][:, g.TYPES == 2])
    assert not torch.equal(proposals["frequency"], proposals["mutate"])
    for method in ("guided", "shuffled"):
        close(proposals["gain"][:, :, :4], proposals[method][:, :, :4])
        close(g.centers(method, labels * 0, draws), g.centers("gain", labels, draws))
    spike = torch.zeros_like(labels)
    spike[:, 17] = 1
    assert (g.centers("guided", spike, draws) == 17).all()
    assert (draws["permutation"][g.centers("shuffled", spike, draws)] == 17).all()
    no_abs = start.units.clone()
    no_abs[:, :, 5] = 0
    parents, miss = g.parents(no_abs, base, draws)
    assert (miss == 30).all()
    close(parents[:, 4:], base[None, 4:].expand(len(labels), -1, -1))
    close(g.proposals("phd", start.units, base, x, labels * 0, draws)[0], proposals["fresh"])
    selected, accepted = g.step(start, proposals["gain"], x, labels)
    assert (accepted <= 34).all() and (selected.objective <= start.objective).all()
    close(selected.values, (g.activities(selected.units, x) - selected.center) / selected.scale)
    close(labels - selected.residual, selected.predict(x))
    close(
        g.regularization_strength(selected.values @ selected.values.mT, alpha=g.ALPHA),
        labels.new_full((3,), 0.004),
    )
    # Changing unrelated teacher columns cannot change another family's final fit.
    small = r.fit(x, y, base, SEED)
    altered = y.clone()
    altered[:, 1:] = y[:, 1:].roll(17, 0)
    other = r.fit(x, altered, base, SEED)
    isolated = r.fit(x, y[:, :1], base, SEED)
    for arm, model in small[1].items():
        close(model.units[0], other[1][arm].units[0], rtol=0, atol=0)
        close(model.readout[0], other[1][arm].readout[0], rtol=0, atol=0)
        # pHd repeatedly transforms a small fitted residual moment. Changing
        # batch shape changes the roundoff of the underlying matrix products.
        tol = 2e-6 if arm == "phd" else 1e-9
        close(model.units[0], isolated[1][arm].units[0], rtol=0, atol=tol)
        close(model.predict(x)[0], isolated[1][arm].predict(x)[0], rtol=0, atol=tol)
        if arm != "initial":
            trajectory = small[2][arm]
            assert (trajectory[:, 1:, 0] <= trajectory[:, :-1, 0]).all()
    print(
        "Population, proposal controls, replay, monotone objectives and batch independence passed"
    )


if __name__ == "__main__":
    r.configure()
    state = torch.random.get_rng_state()
    check_costs()
    check_growth()
    assert torch.equal(torch.random.get_rng_state(), state)
    print("Default RNG preserved")
