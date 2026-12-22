"""Compare the nested-bank diagnostic with direct least-squares projections."""

import growth as g
import run_ordinary as u
import torch
from turnover_f import partial_f

SEED = 992
DTYPE = torch.float64
close = torch.testing.assert_close


def direct_f(old, new, y):
    """Reference via two tall SVDs including an explicit intercept."""

    def fit(activities):
        design = torch.cat((torch.ones_like(y[:, None, :]), activities), dim=1).mT
        basis, singulars, _ = torch.linalg.svd(design, full_matrices=False)
        rank = singulars > 1e-12 * y.size(1) ** 0.5
        basis = basis * rank[:, None, :]
        residual = y[:, :, None] - basis @ (basis.mT @ y[:, :, None])
        return residual.square().sum((1, 2)), rank.sum(1)

    reduced_rss, reduced_rank = fit(old)
    full_rss, full_rank = fit(torch.cat((old, new), dim=1))
    df1 = full_rank - reduced_rank
    df2 = y.size(1) - full_rank
    valid = (df1 > 0) & (df2 > 0) & (full_rss > 1e-24 * y.square().sum(1))
    statistic = ((reduced_rss - full_rss) / df1) / (full_rss / df2)
    return statistic.masked_fill(~valid, torch.nan), df1, df2


def check_synthetic():
    rng = torch.Generator().manual_seed(SEED)
    old, new = torch.randn(2, 4, 34, 4000, dtype=DTYPE, generator=rng)
    old[1, 4:] = old[1, 0]
    new[1, :4] = old[1, :4]
    new[1, 30:] = new[1, 4]
    new[2] = old[2]
    old, new = g.standardize(old)[0], g.standardize(new)[0]
    y = 2 * old[:, 0] + 3 * new[:, 4] + torch.randn(4, 4000, dtype=DTYPE, generator=rng)
    y[3] = 2 * old[3, 0] + 3 * new[3, 4]
    y = y - y.mean(1, keepdim=True)
    statistic, df1, df2 = partial_f(old, new, y)
    close((statistic, df1, df2), direct_f(old, new, y), rtol=2e-10, atol=2e-10, equal_nan=True)
    close(df1, torch.tensor([34, 26, 0, 34]))
    close(df2, torch.tensor([3931, 3969, 3965, 3931]))
    assert (statistic[:2] > 100).all()
    assert statistic[2:].isnan().all()

    # A saturated centered design uses all degrees of freedom.
    a = g.standardize(torch.tensor([[[1, -1, 0]]], dtype=DTYPE))[0]
    b = g.standardize(torch.tensor([[[1, 1, -2]]], dtype=DTYPE))[0]
    statistic, df1, df2 = partial_f(a, b, (a + b).squeeze(1))
    assert statistic.isnan().all() and df1.item() == 1 and df2.item() == 0


def check_growth():
    x, z, _ = u.p.streams(SEED, 3, u.N)
    pop = u.neurons.Population(SEED)
    base = g.initial(pop.parameters())
    noisy = pop.targets(x) + u.p.NOISE * z[:, None]
    y = (noisy - noisy.mean(0)).mT.contiguous()
    bank = g.Bank.start(base, x, y)
    random = g.draw(SEED, 0, len(x))
    for method in ("fresh", "gain"):
        units, _ = g.proposals(method, bank.units, base, x, bank.residual, random)
        new = g.standardize(g.activities(units, x))[0]
        observed = partial_f(bank.values, new, y)
        close(observed, direct_f(bank.values, new, y), rtol=1e-8, atol=1e-8)
        assert observed[0].isfinite().all()


if __name__ == "__main__":
    torch.set_num_threads(2)
    state = torch.random.get_rng_state()
    check_synthetic()
    check_growth()
    assert torch.equal(torch.random.get_rng_state(), state)
    print("Nested-bank F, numerical rank, and RNG checks passed")
