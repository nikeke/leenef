"""Check the change of measurements, the comparison solvers and the oracle diagnostic."""

import run_activity as a
import torch

u, rb = a.u, a.rb
close = torch.testing.assert_close


def check():
    seed = 992
    x, noise, w = a.p.streams(seed, 3, u.N)
    z = u.inputs(seed, "reference", a.PRIMARY)
    pop = u.neurons.Population(seed)
    raw, reference = pop.features(x), pop.features(z)
    g, h = rb.probes(x, w), rb.probes(z, w)
    clean = pop.targets(x)[:, 8].contiguous()
    y = clean + 0.1 * noise
    for m in u.REFS:
        panel = a.Panel(raw, reference[:m], g, h[:m], m == a.PRIMARY)
        ref = panel.reference
        train = panel.train
        bank = panel.banks["activity"]
        close(bank.a, ref.activity_gram)
        close(bank.gram, (1 + a.p.NOISE**2) * bank.a)
        close(panel.banks["matched"].a, panel.banks["generic"].a[:34])
        fits, diagnostics = panel.fit(y)
        # The generic arm and all three direct controls must reproduce the frozen runner.
        previous = u.empirical(panel.banks["generic"], g.T @ y / u.N, raw, y, clean, raw)
        for arm, score in previous["r2"].items():
            c = fits.get("generic/" + arm, fits.get(arm))
            close(
                1 - (train @ c - clean).square().sum() / (clean - clean.mean()).square().sum(),
                clean.new_tensor(score),
            )

        b = train.T @ y / u.N
        merged = (
            sum(train[start:r].T @ y[start:r] for start, r in ((0, 243), (243, 3073), (3073, u.N)))
            / u.N
        )
        replay, _ = bank.fit(merged, u.N)
        for arm, c in replay.items():
            close(c, fits["activity/" + arm], rtol=1e-7, atol=1e-7)
        # For activity measurements, every G subset is a reference ridge solve.
        gram_candidates, _ = bank.candidates(b, u.N, bank.gram)
        for index in (0, 5, 81, diagnostics["activity"]["selection"]["gram"] - 1, 126):
            mask = u.s.MASKS[index]
            subset = bank.blocks[mask].sum(0).diagonal().bool()
            design = ref.phi[:, subset]
            q = design.size(1)
            alpha = (1 + a.p.NOISE**2) * q / u.N
            direct = rb.solve_from_normal_equations(
                u.N * (design.T @ design / m), u.N * b[subset], alpha=(alpha, "trace")
            )
            close(gram_candidates[index][subset], direct, rtol=1e-7, atol=1e-8)
            assert not gram_candidates[index][~subset].any()

        if m == a.PRIMARY:
            # An independent QR projection verifies the SVD residual intervention.
            q = torch.linalg.qr(train).Q
            altered = q @ (q.T @ clean) + (y - clean)
            close(train.T @ altered, train.T @ y, rtol=1e-9, atol=1e-9)
            assert (g.T @ (altered - y)).norm() > 1
            score = panel.score(y, clean, clean, raw)
            diagnostic, _ = panel.banks["generic"].fit(g.T @ altered / u.N, u.N)
            for arm, s in u.evaluate(diagnostic, clean, train).items():
                close(
                    clean.new_tensor(s),
                    clean.new_tensor(score["r2"]["projected/" + arm]),
                    rtol=1e-7,
                    atol=1e-7,
                )
            altered_score = panel.score(y, 2 * clean, clean, raw)
            for name in fits:
                assert score["r2"][name] == altered_score["r2"][name]
        print(m, "activity Gram, matched prefix, generic parity, shards and ridge identity passed")
    print("Oracle isolation and projection passed")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    state = torch.random.get_rng_state()
    check()
    assert torch.equal(state, torch.random.get_rng_state())
