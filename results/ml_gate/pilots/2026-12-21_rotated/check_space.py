"""Check the new moment map, component spaces and prediction path independently."""

import run_space as u
import torch

s, hc, p = u.s, u.hc, u.p
close = torch.testing.assert_close


def integrals(dim):
    rng = u.old.subrng(992, "check_space", dim)
    w = 0.15 * torch.randn(3, dim, dtype=p.DTYPE, generator=rng)
    w[0].zero_()
    bank = s.Bank(w)
    c = torch.randn(len(bank.alpha), dtype=p.DTYPE, generator=rng)
    x, weights = p.quadrature(dim, 16)
    phi = hc.features(x, bank.alpha)
    g = bank.measurements(x)
    f = phi @ c
    moment = g.T @ (weights * f)
    close((phi.T * weights) @ phi, torch.eye(len(c), dtype=p.DTYPE))
    close(bank.a, (g.T * weights) @ phi, rtol=1e-9, atol=1e-9)
    close(bank.moments.gram(), (g.T * weights) @ g, rtol=1e-9, atol=1e-9)
    cov = (g.T * (weights * (f.square() + p.NOISE**2 * (c @ c)))) @ g - torch.outer(moment, moment)
    close(bank.moments.covariance(c, p.NOISE), cov, rtol=1e-9, atol=1e-9)
    assert bank.sizes.tolist() == ([3, 5, 1, 7, 3, 9, 6] if dim == 3 else [4, 9, 1, 16, 4, 25, 10])
    close(bank.blocks.sum(0), torch.eye(len(c), dtype=p.DTYPE))
    close(bank.blocks @ bank.blocks, bank.blocks)
    close(bank.blocks.flatten(1) @ bank.blocks.flatten(1).T, torch.diag(bank.sizes.to(p.DTYPE)))
    print(dim, "quadrature and projectors passed")


def predict(dim):
    seed = 992
    x, noise, w = p.streams(seed, dim, 2048)
    bank = s.Bank(w)
    phi = hc.features(x, bank.alpha)
    nodes, project = u.grid(dim, bank.alpha)
    zero, fallback = bank.fit(w.new_zeros(len(bank.a)), len(x))
    assert fallback["weighted"]["rank"] == bank.diagnostics["rank"]
    assert fallback["gram"] == fallback["fitted"] == 0
    assert all(not c.any() for c in zero.values())
    for family in u.FAMILIES:
        if (dim == 4) != (family == "hidden"):
            continue
        y, truth = u.training(seed, family, x, phi, noise, bank.alpha, nodes, project)
        close(phi @ truth, y - noise * p.NOISE * truth.norm(), rtol=1e-10, atol=1e-9)
        b = y @ bank.measurements(x) / len(x)
        merged = sum(
            y[a:z] @ bank.measurements(x[a:z]) for a, z in ((0, 203), (203, 1579), (1579, len(x)))
        ) / len(x)
        close(b, merged)
        fits, diag = bank.fit(b, len(x))
        n, m, h, _, probe, _ = p.accumulate(x, y, w)
        previous = s.pw.Problem.from_means(m / n, h / n, w, probe / n).fit()[0]
        close(bank.previous(b).evaluate(nodes), previous.evaluate(nodes), rtol=1e-8, atol=1e-8)
        scaled, other = bank.fit(-2 * merged, len(x))
        for key in ("gram", "fitted"):
            assert other[key] == diag[key]
        for name, c in fits.items():
            close(-2 * c, scaled[name], rtol=1e-8, atol=1e-8)
        if diag["gram"] == diag["fitted"]:
            close(fits["freeze"], fits["pick_v"], rtol=0, atol=0)
        if dim == 3:
            close(bank.plain @ (bank.a @ truth), truth, rtol=1e-9, atol=1e-9)
        row = u.score(bank, fits, diag, truth)
        expected = {"trace3": 16, "hidden": 43, "all": 127}
        if family not in u.VARIED or family in expected:
            assert row["true_mask"] == expected.get(family, 11)
        for arm, c in fits.items():
            err = (c - truth).square().sum() / truth.square().sum()
            close(1 - err, c.new_tensor(row["metrics"][arm]["r2"]))
        if dim == 4:
            assert row["support_rank"] == 45 and row["support_size"] == 54
            close(fits["weighted"], fits["plain"], rtol=1e-8, atol=1e-8)
        # Independently compute the working score and posterior on the chosen Gram support.
        keep = s.MASKS[diag["gram"] - 1]
        prior = bank.blocks[keep].sum(0) / bank.sizes[keep].sum()
        k = bank.a @ prior @ bank.a.T + bank.gram / n
        # This checks a Gaussian moment likelihood, independent of NEF ridge.
        precision = torch.linalg.solve(k, b)
        predicted = prior @ bank.a.T @ precision
        close(predicted, fits["pick_g"], rtol=1e-8, atol=1e-8)
        _, scores = bank.candidates(b, n, bank.gram)
        close(scores.min(), torch.linalg.slogdet(k).logabsdet + len(b) * (b @ precision).log())
    print(dim, "targets, score, earlier Poly, additivity, rescaling and ranks passed")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    for dim in (3, 4):
        integrals(dim)
        predict(dim)
