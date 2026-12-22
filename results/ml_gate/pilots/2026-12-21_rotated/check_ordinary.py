"""Guard the unlabeled substitution, literal activations and separation of data roles."""

from unittest.mock import patch

import run_ordinary as u
import torch

p, s, rb = u.p, u.s, u.rb
close = torch.testing.assert_close
SEED = 992


def check_reference():
    x, noise, w = p.streams(SEED, 3, u.N)
    g = rb.probes(x, w)
    exact = s.Bank(w)
    close(g, exact.measurements(x))
    phi = s.hc.features(x, exact.alpha)
    ref = rb.Reference(g, phi, False)
    bank = rb.Empirical(ref, exact.blocks)
    c = torch.linspace(-1, 1, 34, dtype=p.DTYPE)
    prediction = phi @ c
    product = g * (prediction / prediction.square().mean().sqrt())[:, None]
    close(
        ref.covariance(c, p.NOISE),
        torch.cov(product.T, correction=0) + p.NOISE**2 * (g.T @ g) / u.N,
    )
    close(ref.design, g.T @ phi / u.N)
    close(ref.covariance(-2 * c, p.NOISE), ref.covariance(c, p.NOISE))
    close(bank.gram, (1 + p.NOISE**2) * (g.T @ g) / u.N)
    # Substitute the exact map and moments to isolate the shared selection code.
    with (
        patch.object(ref, "design", exact.a),
        patch.object(ref, "gram", exact.moments.gram),
        patch.object(ref, "covariance", exact.moments.covariance),
    ):
        clone = rb.Empirical(ref, exact.blocks)
        b = g.T @ (prediction + noise) / u.N
        original, diag = exact.fit(b, u.N)
        replay, other = clone.fit(b, u.N)
        close(original, replay)
        assert diag == other
    print("Independent covariance, scale, measurement and exact-bank checks passed")


def check_neurons():
    population = u.neurons.Population(SEED)
    x, noise, w = p.streams(SEED, 3, u.N)
    raw = population.features(x)
    t = population.parameters()
    z = (x @ t["feature_encoders"].T).split(u.neurons.SIZES, dim=1)
    close(
        raw,
        torch.cat(
            (
                z[0].square(),
                (z[1] + 0.7).abs(),
                (z[2] - 0.7).abs(),
                torch.cos(z[3] * 1.25) + torch.sin(z[3] * 1.25),
                torch.cos(z[4] * 2.5) + torch.sin(z[4] * 2.5),
                torch.exp(-2 * (z[5] + 0.7).square()),
                torch.exp(-2 * (z[6] - 0.7).square()),
            ),
            1,
        ),
    )
    g = rb.probes(x, w)
    h = u.inputs(SEED, "reference", u.N)
    ref = rb.Reference(rb.probes(h, w), population.features(h), True)
    close(ref.phi.mean(0), x.new_zeros(34))
    close(ref.phi.square().mean(0), x.new_ones(34))
    bank = rb.Empirical(ref, rb.groups(u.neurons.SIZES))
    assert bank.sizes.tolist() == list(u.neurons.SIZES)
    y = population.targets(x)[:, 4] + p.NOISE * noise
    b = g.T @ y / u.N
    pieces = ((0, 481), (481, 1012), (1012, u.N))
    merged = sum(rb.probes(x[a:z], w).T @ y[a:z] for a, z in pieces) / u.N
    close(merged, b)
    f, diag = bank.fit(b, u.N)
    replay, other = bank.fit(merged, u.N)
    close(f, replay, rtol=1e-7, atol=1e-7)
    assert diag["fitted"] == other["fitted"] and diag["gram"] == other["gram"]
    design = ref.transform(raw)
    direct = rb.decoders(ref, design, y)
    close(direct["ridge"], rb.solve_from_normal_equations(design.T @ design, design.T @ y))
    close(direct["ref_ridge"], rb.solve_from_normal_equations(ref.phi.T @ ref.phi, design.T @ y))
    print("Registry outputs, normalization, shard merge and reference decoder passed")


def check_isolation():
    inputs = u.inputs

    def alternate(seed, name, n):
        return inputs(seed + 1 if name == "test" else seed, name, n)

    def capture(draw):
        x, noise, w = p.streams(SEED, 3, u.N)
        h = inputs(SEED, "reference", max(u.REFS))
        predictions = []
        original = u.evaluate

        def evaluate(fits, truth, test):
            predictions.append(torch.stack(list(fits.values())))
            return original(fits, truth, test)

        with patch.object(u, "inputs", draw), patch.object(u, "evaluate", evaluate):
            rows = list(u.ordinary(SEED, x, noise, w, rb.probes(x, w), h, rb.probes(h, w)))
        for row in rows:
            for item in row["fits"].values():
                sel = item["selection"]
                if sel["gram"] == sel["fitted"]:
                    assert item["r2"]["freeze"] == item["r2"]["pick_v"]
        return torch.stack(predictions), rows

    first, a = capture(inputs)
    second, b = capture(alternate)
    close(first, second, atol=0, rtol=0)
    assert a[-1]["fits"]["64000"]["r2"] != b[-1]["fits"]["64000"]["r2"]
    print("Changed test inputs leave all fitted coefficients identical")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    state = torch.random.get_rng_state()
    check_reference()
    check_neurons()
    check_isolation()
    assert torch.equal(state, torch.random.get_rng_state())
    print("Default RNG state preserved")
