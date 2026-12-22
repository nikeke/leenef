"""Structural checks and smoke fits for dependency-constrained turnover."""

from types import SimpleNamespace

import graph
import pytest
import run_compose as old
import torch

from benchmarks.ml_gate.tasks import subrng

g, c = graph.g, graph.c
SEED = 995
STRIDES = (2, 6)


@pytest.fixture(scope="module")
def data():
    u = old.u
    x, noise, _ = u.p.streams(SEED, 3, u.N)
    pop = u.neurons.Population(SEED)
    cal = u.inputs(SEED, "calibration", u.CAL)
    teacher = old.Teachers(pop, cal)
    cols = [0, 1, 12]
    rms = teacher.targets(cal)[:, cols].square().mean(0).sqrt()
    noisy = teacher.targets(x)[:, cols] + u.p.NOISE * noise[:, None] * rms
    # The final target gives an exact objective tie in every round.
    noisy[:, -1] = 0
    return x, noisy, g.initial(pop.parameters()), u.inputs(SEED, "test", 73)


@pytest.fixture(scope="module")
def models(data):
    x, noisy, base, _ = data
    rng = torch.get_rng_state()
    result = graph.fit(x, noisy, base, SEED, STRIDES)
    assert torch.equal(rng, torch.get_rng_state())
    return result


def _banks_equal(left, right, rows=slice(None)):
    for field, value in vars(left).items():
        torch.testing.assert_close(value[rows], getattr(right, field)[rows], atol=0, rtol=0)


def _models_equal(left, right, rows=slice(None)):
    for name in ("parent", "depth", "angle", "bias"):
        torch.testing.assert_close(
            getattr(left, name)[rows], getattr(right, name)[rows], atol=0, rtol=0
        )
    _banks_equal(left.bank, right.bank, rows)
    _banks_equal(left.plain_bank, right.plain_bank, rows)


def test_prune_protects_shared_parents_and_releases_leaves():
    # 0 has children 2 and 3, while the other branch is 1 -> 4 -> 5.
    parent = torch.tensor([[-1, -1, 0, 0, 1, 4, -1, -1]])
    gram = torch.eye(8, dtype=g.of.DTYPE)[None]
    cross = torch.tensor([1, 2, 3, 5, 7, 6, 8, 9], dtype=g.of.DTYPE).view(1, -1, 1)
    for width, expected in (
        (7, [[0, 1, 3, 4, 5, 6, 7]]),
        (6, [[0, 1, 4, 5, 6, 7]]),
        (5, [[1, 4, 5, 6, 7]]),
        (2, [[6, 7]]),
    ):
        assert graph._prune(gram, cross, width, parent).tolist() == expected

    # A two-deletion batch protects 0 until the next refit even when its
    # children occupy the two lowest unprotected scores.
    larger_parent = torch.nn.functional.pad(parent, (0, 12), value=-1)
    larger_gram = torch.eye(20, dtype=g.of.DTYPE)[None]
    larger_cross = torch.cat((cross, torch.arange(10.0, 22.0, dtype=g.of.DTYPE)[None, :, None]), 1)
    assert graph._prune(larger_gram, larger_cross, 18, larger_parent).tolist() == [
        [0, 1, *range(4, 20)]
    ]
    assert graph._prune(larger_gram, larger_cross, 17, larger_parent).tolist() == [
        [1, *range(4, 20)]
    ]


def test_compaction_keeps_ascending_order_and_remaps_chains():
    links = graph.Links(
        torch.tensor([[-1, -1, 1, -1, 2, -1], [-1, 0, -1, 2, 3, -1]]),
        torch.tensor([[0, 0, 1, 0, 2, 0], [0, 1, 0, 1, 2, 0]]),
        torch.tensor([[0, 0, 0.1, 0, -0.2, 0], [0, 0.1, 0, -0.2, 0.3, 0]]),
    )
    keep = torch.tensor([[1, 2, 4, 5], [0, 2, 3, 4]])
    result = graph._compact(links, keep)
    assert result.parent.tolist() == [[-1, 0, 1, -1], [-1, -1, 1, 2]]
    assert result.depth.tolist() == [[0, 1, 2, 0], [0, 0, 1, 2]]
    assert torch.equal(result.angle, links.angle.gather(1, keep))


def test_route_draws_and_nested_slots():
    seed, round_id = 996, 4
    u, theta = graph._route_draws(seed, round_id)
    expected_u = torch.rand(
        g.WIDTH, dtype=torch.float64, generator=subrng(seed, "graph_parent", round_id)
    )
    old_route = c.routes(
        seed, round_id, SimpleNamespace(covariance=torch.eye(4, dtype=g.of.DTYPE)[None]), False
    )
    assert torch.equal(u, expected_u)
    assert torch.equal(theta[1::2].cos(), old_route[0, 1::2, 0])
    assert torch.equal(theta[1::2].sin() / 2, old_route[0, 1::2, 1])

    units = torch.empty((2, g.WIDTH, 6), dtype=g.of.DTYPE)
    parents = torch.zeros((2, g.WIDTH), dtype=torch.long)
    roots0 = torch.tensor([0, 3, 7, 20])
    roots1 = torch.tensor([0, 2, 6])
    parents[0, roots0] = -1
    parents[1, roots1] = -1
    old_links = graph.Links(
        parents, (parents >= 0).long(), torch.zeros_like(parents, dtype=g.of.DTYPE)
    )
    for recursive in (False, True):
        dense = graph._route(units, old_links, u, theta, 2, recursive)
        sparse = graph._route(units, old_links, u, theta, 6, recursive)
        for stride, routes in ((2, dense), (6, sparse)):
            routed = routes.parent >= 0
            assert torch.equal(routed, (torch.arange(g.WIDTH) % stride == 1).expand_as(routed))
            if recursive:
                chosen = (u[1::stride] * g.WIDTH).long().expand(2, -1)
            else:
                chosen = torch.stack(
                    [roots[(u[1::stride] * len(roots)).long()] for roots in (roots0, roots1)]
                )
            assert torch.equal(routes.parent[:, 1::stride], chosen)
            assert torch.equal(routes.depth[:, 1::stride], old_links.depth.gather(1, chosen) + 1)
            assert torch.equal(routes.angle[:, 1::stride], theta[1::stride].expand_as(chosen))
        for dense_field, sparse_field in zip(dense, sparse, strict=True):
            assert torch.equal(dense_field[:, 1::6], sparse_field[:, 1::6])


def test_initial_and_free_match_previous_composition(data, models):
    x, noisy, base, test = data
    for name in ("initial", "free"):
        expected, _ = c.evolve(name, x, noisy, base[c.ORDER], SEED)
        actual = models[name]
        _banks_equal(actual.bank, expected.bank)
        torch.testing.assert_close(actual.predict(test), expected.predict(test), atol=0, rtol=0)


def test_all_arms_share_first_ordinary_round(data, monkeypatch):
    x, noisy, base, _ = data
    monkeypatch.setattr(g, "ROUNDS", 1)
    models = graph.fit(x, noisy, base, 997, STRIDES)
    free = models.pop("free")
    models.pop("initial")
    for model in models.values():
        _banks_equal(free.bank, model.bank)
        for field in ("parent", "depth", "angle"):
            assert torch.equal(getattr(free, field), getattr(model, field))


def test_structure_inference_fallback_and_ablation(data, models):
    x, noisy, _, test = data
    bias, y = c.s.labels(noisy)
    assert models["recursive_2"].depth.max() >= 2
    for name, model in models.items():
        bank, parent, depth, angle = model.bank, model.parent, model.depth, model.angle
        roots = parent == -1
        assert bank.units.shape == (len(y), 34, 6)
        assert parent.dtype == depth.dtype == torch.long
        assert angle.dtype == torch.float64
        assert torch.equal(roots, depth == 0)
        assert (angle[roots] == 0).all()
        assert (angle.abs() <= torch.pi / 2).all()
        assert (parent < torch.arange(g.WIDTH)).all()
        assert (parent >= -1).all()
        parent_depth = depth.gather(1, parent.clamp_min(0))
        assert (depth[~roots] == parent_depth[~roots] + 1).all()
        if name in ("initial", "free"):
            assert roots.all()
        elif name.startswith("shallow"):
            assert depth.max() <= 1

        torch.testing.assert_close(model._values(x), bank.values, atol=2e-13, rtol=2e-13)
        torch.testing.assert_close(model.predict(x), (y - bank.residual) + bias[:, None])
        torch.testing.assert_close(
            model.predict(test), torch.cat([model.predict(chunk) for chunk in test.split(17)], 1)
        )
        _banks_equal(model.bank, models["initial"].bank, [-1])
        assert roots[-1].all()

        ablated = c.s.refit(bank.units, x, y)
        if name in ("initial", "free"):
            assert model.plain_bank is bank
        else:
            _banks_equal(model.plain_bank, ablated)
        torch.testing.assert_close(
            model.plain_predict(test), ablated.predict(test) + bias[:, None]
        )
        if (~roots).any():
            assert not torch.allclose(model.predict(test), model.plain_predict(test))


def test_determinism_stride_isolation_and_task_independence(data, models):
    x, noisy, base, test = data
    repeat = graph.fit(x, noisy, base, SEED, (6,))
    for name, model in repeat.items():
        _models_equal(model, models[name])

    changed = noisy.clone()
    changed[:, 1] = (x[:, 0] + 2).square()
    perturbation = graph.fit(x, changed, base, SEED, STRIDES)
    untouched = [0, 2]
    for name, model in perturbation.items():
        _models_equal(model, models[name], untouched)
        assert torch.equal(model.predict(test)[untouched], models[name].predict(test)[untouched])
        assert not torch.allclose(model.predict(test)[1], models[name].predict(test)[1])
