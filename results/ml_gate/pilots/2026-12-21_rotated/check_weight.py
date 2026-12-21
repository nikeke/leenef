"""Population integration, reference parity and streaming checks for run_weight."""

from unittest.mock import patch

import run_weight as u
import torch

r, p, pw = u.r, u.p, u.pw
close = torch.testing.assert_close


def check_moments():
    # Include a zero probe (constant), a perpendicular component, and dense cubics.
    w = r.IDENTITY.new_tensor(
        [[0.0, 0.0, 0.0, 0.0], [0.42, -0.27, 0.38, 0.15], [-0.17, 0.22, 0.12, -0.39]]
    )
    rng = u.subrng(995, "poly_check")
    c = torch.randn(15, dtype=p.DTYPE, generator=rng)
    moments = pw.harmonic_cov.MomentCovariance(w[:, :3], w[:, 3:])
    x, weight = p.quadrature(4, 16)
    z = x[:, :3]
    phase = x @ w.T
    features = torch.cat(
        (z, torch.einsum("ni,nj,bij->nb", z, z, r.B), phase.cos() + phase.sin()), 1
    )
    f = r.polynomial(c, r.IDENTITY).evaluate(z)
    avg = features.T @ (weight * f)
    cov = (features.T * (weight * (f.square() + p.NOISE**2 * (c @ c)))) @ features - torch.outer(
        avg, avg
    )
    close(moments.gram(), (features.T * weight) @ features, rtol=1e-10, atol=1e-10)
    close(moments.covariance(c, p.NOISE), cov, rtol=1e-9, atol=1e-9)
    coeff = c[:7]
    close(
        moments.covariance(r.encode(coeff, r.IDENTITY), p.NOISE),
        r.probe_cov.covariance(coeff, r.B, w[:, :3], w[:, 3:], p.NOISE),
        rtol=1e-10,
        atol=1e-10,
    )
    print("General covariance, Gram, and square-free reference passed")


def check_family(family):
    x, noise, w = p.streams(995, 4 if family == "hidden" else 3, 2048)
    y, truth = u.training(995, family, x, noise)
    bank = p.accumulate(x, y, w)
    n, m, h, energy, probes, third = bank
    fits, direct, _ = u.estimates(bank, w)
    grid, weight = p.quadrature(x.shape[1], 5)
    base, old_direct, trees, *_ = p.fit(bank, w)
    close(direct.evaluate(grid), old_direct.evaluate(grid))
    if family == "harmonic":
        close(truth.powers(), x.new_tensor([14, 61, 144, 0]))
        with patch.object(r, "C", r.C.roll(1, 0)):
            close(u.training(995, family, x, noise)[0], y, atol=0, rtol=0)
    shards = [p.accumulate(x[a:b], y[a:b], w) for a, b in ((0, 311), (311, 1274), (1274, n))]
    merged = tuple(map(sum, zip(*shards, strict=True)))
    close(merged, bank, rtol=1e-10, atol=1e-9)
    replay = u.estimates(merged, w)[0]
    with patch.object(p.solver, "enumerate_trees", return_value=([], {})):
        control = u.estimates((n, m, h, energy * 5, probes, third * 7), w)[0]
    for k in u.WIDTHS:
        scores = fits[str(k)]
        old, _, _ = r.refine(trees, base, m / n, h / n, probes[:k] / n, w[:k])
        close(scores["tree"].evaluate(grid), old["free"].evaluate(grid), rtol=1e-6, atol=1e-6)
        close(control[str(k)]["tree"].evaluate(grid), base.evaluate(grid))
        for arm, poly in scores.items():
            pred = poly.evaluate(grid)
            close(pred, replay[str(k)][arm].evaluate(grid), rtol=1e-6, atol=1e-6)
            if arm != "tree":
                close(pred, control[str(k)][arm].evaluate(grid), rtol=1e-10, atol=1e-10)
            if k <= 7 and (arm != "tree" or trees):
                close(pred, scores["plain"].evaluate(grid), rtol=1e-6, atol=1e-6)
            if family != "hidden":
                close(
                    poly.error(truth).sum(),
                    weight @ (pred - truth.evaluate(grid)).square(),
                    rtol=1e-8,
                    atol=1e-8,
                )
    if family != "hidden":
        with patch.object(p.solver, "enumerate_trees", side_effect=AssertionError):
            result = pw.Problem.from_means(truth.m, truth.h, w, truth.evaluate(w, True)).fit()[0]
        close(result.evaluate(grid), truth.evaluate(grid), rtol=1e-9, atol=1e-9)
    print(f"{family}: tree parity, no-tree independence and shard replay passed")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    check_moments()
    for name in (*u.PRIMARY, *u.CONTROLS):
        check_family(name)
