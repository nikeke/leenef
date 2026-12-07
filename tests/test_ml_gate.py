import importlib
import json
import math
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from benchmarks.ml_gate import analyze_gate, coupled, run_gate
from benchmarks.ml_gate.coupled import (
    ARMS,
    S_ARMS,
    AbsFit,
    StackConfig,
    covariance,
    encoders,
    fit_stack,
    fold_indices,
    gradient_metric,
    initial_block_metric,
    loo_prediction,
    r2,
    row_energy,
    shared_features,
    stack_config,
)
from benchmarks.ml_gate.gln import (
    GatedConfig,
    add_intercept,
    fit_gated,
    gate_codes,
    gated_predict,
    gated_statistics,
    gated_weights,
)
from benchmarks.ml_gate.tasks import DTYPE, TASK_TABLE, Data, Split, make_data, smoke_task, subrng
from leenef.solvers import (
    inverse_from_normal_equations,
    regularization_strength,
    regularized_normal_matrix,
    solve_regularized_normal_equations,
    solve_spd,
)


@pytest.fixture(scope="module", autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def normal(shape, scope=0, *, dtype=DTYPE):
    return torch.randn(shape, dtype=dtype, generator=subrng(17, "test", scope))


def smoke_cell(arms=ARMS):
    task = smoke_task(TASK_TABLE["t3_sub_sin"])
    return run_gate.cells_for({task.name: task}, mode="smoke", arms=arms)[0]


def test_metric_update():
    x, W, b, D = (normal(shape, i) for i, shape in enumerate(((38, 5), (13, 5), (13,), (13, 3))))
    fit = AbsFit(W, b, D, 1e-3)
    s = fit.preact(x).sign()
    jac = D.T @ (s[:, :, None] * W)
    auto = torch.vmap(torch.func.jacrev(lambda u: (u @ W.T + b).abs() @ D))(x)
    actual = gradient_metric(fit, x)
    torch.testing.assert_close(actual, (jac.mT @ jac).mean(dim=0), rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(actual, (auto.mT @ auto).mean(dim=0), rtol=1e-13, atol=1e-13)


def test_leave_one_out():
    A, y = normal((22, 8)).abs(), normal((22, 2), 1)
    gram, cross = A.T @ A, A.T @ y
    alpha = (1e-2, "trace")
    reg = regularization_strength(gram, alpha=alpha)
    D = solve_regularized_normal_equations(gram, cross, alpha=alpha)
    P = inverse_from_normal_equations(gram, alpha=alpha)
    keep = ~torch.eye(len(A), dtype=torch.bool)
    X = A.expand(len(A), -1, -1)[keep].view(len(A), len(A) - 1, -1)
    Y = y.expand(len(A), -1, -1)[keep].view(len(A), len(A) - 1, -1)
    expected = solve_spd(X.mT @ X + reg * torch.eye(A.shape[1], dtype=DTYPE), X.mT @ Y)
    assert (A @ D - y).norm() > 0
    torch.testing.assert_close(loo_prediction(A, D, P, y), (A[:, None] @ expected).squeeze(1))


def test_encoders():
    v, _, _ = shared_features(0, 0, 120, 9)
    U, _ = torch.linalg.qr(normal((9, 3)))
    assert encoders(v, None) is v
    e = encoders(v, U @ U.T)
    torch.testing.assert_close(e.norm(dim=1), torch.ones(120, dtype=DTYPE))
    torch.testing.assert_close(e, (e @ U) @ U.T, atol=1e-7, rtol=0)
    assert torch.equal(encoders(v, torch.zeros((9, 9), dtype=DTYPE)), v)


def test_shared_streams(monkeypatch):
    cell = smoke_cell()
    data = make_data(cell.task, cell.n, cell.seed)
    calls = {}
    fits = []

    def track_features(seed, layer, n, p):
        features = shared_features(seed, layer, n, p)
        calls.setdefault((layer, n, p), []).append(features)
        return features

    original_fit = coupled.fit_layer

    def track_fit(x, y, xv, yv, e, g, c, *args, **kwargs):
        fits.append((e, g, c))
        return original_fit(x, y, xv, yv, e, g, c, *args, **kwargs)

    monkeypatch.setattr(coupled, "shared_features", track_features)
    monkeypatch.setattr(coupled, "fit_layer", track_fit)
    for arm in ("A", "B", "AB"):
        fit_stack(data, cell.seed, stack_config(arm, smoke=True))
    for scope, feature_sets in calls.items():
        assert len(feature_sets) > 1
        other_seed = shared_features(cell.seed + 1, *scope)
        for sample in feature_sets:
            assert all(torch.equal(a, b) for a, b in zip(sample, feature_sets[0], strict=True))
            assert all(not torch.equal(a, b) for a, b in zip(sample, other_seed, strict=True))
    assert torch.equal(fits[-2][1], fits[-1][1])
    assert torch.equal(fits[-2][2], fits[-1][2])
    assert not torch.equal(fits[-2][0], fits[-1][0])


def test_initial_block_metric():
    v, _, _ = shared_features(3, 1, 115, 9)
    transform = normal((7, 3), 1)
    M_x = transform @ transform.T
    C_x, C_h = covariance(normal((75, 7), 2)), covariance(normal((75, 2), 3) * 3.0)
    for rho in (1 / 16, 1.0, 16.0):
        e = encoders(v, initial_block_metric(v, M_x, C_x, C_h, rho))
        realized = row_energy(e[:, 7:], C_h).mean() / row_energy(e[:, :7], C_x).mean()
        assert realized.item() == pytest.approx(rho, rel=1e-6)


def test_no_label_leak_under_kfold():
    cell = replace(smoke_cell(), task=smoke_task(TASK_TABLE["t1b_smooth"]), seed=1)
    data = make_data(cell.task, cell.n, cell.seed)
    _, held = fold_indices(cell.n, 2, cell.seed)[0]
    y = data.train.y.clone()
    y[held] += 0.1 * normal((len(held), 1))
    changed = replace(data, train=replace(data.train, y=y))
    for arm in ("B", "AB"):
        config = stack_config(arm, smoke=True)
        left = fit_stack(data, cell.seed, config).training_inputs
        right = fit_stack(changed, cell.seed, config).training_inputs
        assert len(left) == len(right) == 3, arm
        for a, b in zip(left[1:], right[1:], strict=True):
            assert torch.equal(a[held], b[held]), arm
            assert not torch.equal(a, b), arm

        outer_keep, _ = fold_indices(cell.n, config.folds, cell.seed)[0]
        _, inner_held = fold_indices(len(outer_keep), config.folds, cell.seed)[0]
        inner_y = data.train.y.clone()
        inner_y[outer_keep[inner_held]] += 0.1 * normal((len(inner_held), 1))
        inner_changed = replace(data, train=replace(data.train, y=inner_y))

        def nested_layer_two(inputs):
            matches = []

            def observe(indices, layer, u):
                if layer == 1 and torch.equal(indices, outer_keep):
                    matches.append(u)

            fit_stack(inputs, cell.seed, config, observe_inputs=observe)
            assert len(matches) == 1
            return matches[0]

        a, b = nested_layer_two(data), nested_layer_two(inner_changed)
        assert torch.equal(a[inner_held], b[inner_held]), f"{arm}: nested fold label leak"
        assert not torch.equal(a, b), arm


def capture_stack_fits(monkeypatch, validation_offset=None):
    original = coupled.fit_layer
    fits = {}
    calls = []
    indices = layer = None

    def observe(rows, layer_index, _u):
        nonlocal indices, layer
        indices, layer = tuple(rows.tolist()), layer_index

    def track(x, y, xv, yv, *args, **kwargs):
        candidate = original(x, y, xv, yv, *args, **kwargs)
        captures = fits.setdefault((indices, layer), [])
        if validation_offset is not None:
            offset = validation_offset(indices, layer, len(captures))
            candidate = replace(candidate, validation=yv + offset)
        captures.append((candidate, x, xv))
        calls.append(kwargs["loo"])
        return candidate

    monkeypatch.setattr(coupled, "fit_layer", track)
    return observe, fits, calls


def test_crossfit_only_layers_feeding_a_belief(monkeypatch):
    cell = smoke_cell()
    data = make_data(cell.task, cell.n, cell.seed)
    observe, fits, calls = capture_stack_fits(monkeypatch, lambda _, layer, p: 12 - 4 * layer - p)
    for arm, folds, expected in (
        ("S-1000", 2, 1),
        ("A", 2, 4),
        ("B-oracle", 2, 2),
        ("AB-oracle", 2, 2),
        ("B", 2, 11),
        ("B", 5, 38),
        ("AB-loo", 2, 9),
    ):
        calls.clear()
        fits.clear()
        config = replace(stack_config(arm, smoke=True), folds=folds)
        result = fit_stack(data, cell.seed, config, observe_inputs=observe)
        assert len(calls) == expected, (arm, folds)
        for record in result.records:
            score = record["oof_train_r2"]
            layer = record["layer"] - 1
            if (
                config.oracle_h
                or layer == len(config.updates) - 1
                or record["pass"] != config.updates[layer]
            ):
                assert score is None, record
            else:
                assert math.isfinite(score), record
        assert sum(calls) == (6 if arm == "AB-loo" else 0)


def test_gated_surrogate():
    cell = smoke_cell()
    data = make_data(cell.task, cell.n, cell.seed)
    P, y = add_intercept(data.train.x), data.train.y
    alpha = 1e-3

    def plain(u, t):
        return solve_regularized_normal_equations(u.T @ u, u.T @ t, alpha=(alpha, "trace"))

    gates = gate_codes((data.train.x,), 3, 2, subrng(3, "gln"))[0]
    gates[:, -1] = 0  # Guarantee empty contexts.
    gram, cross = gated_statistics(P, y, gates, 4)
    weights = gated_weights(gram, cross, alpha)
    reference = torch.stack(
        [
            torch.stack(
                [plain(P[gates[:, i] == j], y[gates[:, i] == j]).squeeze(-1) for j in range(4)]
            )
            for i in range(3)
        ]
    )
    torch.testing.assert_close(weights, reference)

    codes = gate_codes((data.train.x,), 3, 0, subrng(3, "gln"))[0]
    gram, cross = gated_statistics(P, y, codes, 1)
    point = gated_predict(P, codes, gated_weights(gram, cross, alpha))
    torch.testing.assert_close(point, (P @ plain(P, y)).expand_as(point))

    widths = (3, 2, 1)
    record = fit_gated(data, cell.seed, GatedConfig(widths, 0, 2, (alpha,)))
    splits = fold_indices(len(P), 2, cell.seed)
    pt, pv, ps = data.train.x, data.val.x, data.test.x
    for width in widths:
        T, V, S = (add_intercept(u) for u in (pt, pv, ps))
        D = plain(T, y)
        pv, ps = (V @ D).expand(-1, width), (S @ D).expand(-1, width)
        pt = y.new_empty((len(T), width))
        for keep, held in splits:
            pt[held] = T[held] @ plain(T[keep], y[keep])
    assert record["validation_r2"] == pytest.approx(r2(pv, data.val.y), abs=1e-12)
    assert record["test_r2"] == pytest.approx(r2(ps, data.test.y), abs=1e-12)
    assert record["oof_train_r2"] == pytest.approx(r2(pt, y), abs=1e-12)


def test_solvers_batched_and_unchanged_2d():
    for dtype in (torch.float32, torch.float64):
        X = normal((2, 3, 9, 5), dtype=dtype)
        grams = X.mT @ X * torch.arange(6, dtype=dtype).reshape(2, 3, 1, 1)
        rhs = normal((2, 3, 5, 1), 2, dtype=dtype)
        for mode in ("trace", "fixed"):
            alpha = (0.05, mode)
            expected_regs, expected_matrices = [], []
            for gram in grams.flatten(0, 1):
                base = torch.as_tensor(alpha[0], dtype=dtype)
                reg = (
                    base if mode == "fixed" else torch.maximum(base * torch.trace(gram) / 5, base)
                )
                old = gram.clone()
                old.diagonal().add_(reg)
                assert torch.equal(regularization_strength(gram, alpha=alpha), reg)
                assert torch.equal(regularized_normal_matrix(gram, alpha=alpha), old)
                expected_matrices.append(old)
                expected_regs.append(reg)
            torch.testing.assert_close(
                regularization_strength(grams, alpha=alpha),
                torch.stack(expected_regs).view(2, 3),
            )
            batch = regularized_normal_matrix(grams.clone(), alpha=alpha, copy=False)
            torch.testing.assert_close(batch, torch.stack(expected_matrices).view_as(grams))
            stacked = torch.stack(
                [
                    solve_regularized_normal_equations(g, b, alpha=alpha)
                    for g, b in zip(grams.flatten(0, 1), rhs.flatten(0, 1), strict=True)
                ]
            ).view_as(rhs)
            torch.testing.assert_close(
                solve_regularized_normal_equations(grams, rhs, alpha=alpha),
                stacked,
            )


def without_timing(value):
    if isinstance(value, dict):
        return {key: without_timing(v) for key, v in value.items() if not key.endswith("_seconds")}
    if isinstance(value, list):
        return [without_timing(v) for v in value]
    return value


def test_determinism():
    cell = smoke_cell()
    before = torch.random.get_rng_state()
    first, second = (run_gate.run_cell((cell, 1, "test")) for _ in range(2))
    assert len(first) == len(ARMS)
    assert without_timing(first) == without_timing(second)
    assert torch.equal(before, torch.random.get_rng_state())


def single_index_data():
    U = torch.nn.functional.normalize(normal((1, 10), 40))
    splits = [
        Split(x, (x @ U.T).square(), None)
        for x in (normal((n, 10), scope) for n, scope in ((500, 41), (100, 50), (150, 43)))
    ]
    return Data(*splits, U)


def test_learning_sanity():
    result = fit_stack(single_index_data(), 2, StackConfig(300, (2,)))
    assert [r["accepted"] for r in result.records] == [True, True, True]
    before, after = result.records[0]["alignment"], result.output_record["alignment"]
    assert after > max(0.5, before)


def test_acceptance_rejects_harmful_metric_and_preserves_row_headline(monkeypatch):
    cell = smoke_cell(("A",))
    data = single_index_data()
    base = fit_stack(data, cell.seed, StackConfig(300, (0,)))
    q = torch.eye(10, dtype=DTYPE)[0] - data.U[0, 0] * data.U[0]
    updates = []

    def harmful(fit, _x):
        updates.append(fit)
        return torch.outer(q, q)

    monkeypatch.setattr(coupled, "gradient_metric", harmful)
    monkeypatch.setattr(run_gate, "make_data", lambda *_: data)
    monkeypatch.setattr(run_gate, "stack_config", lambda *_: StackConfig(300, (3,)))
    [row] = run_gate.run_cell((cell, 1, "test"))
    initial, rejected = row["fits"]
    assert len(updates) == 1
    assert initial["accepted"] and not rejected["accepted"]
    assert rejected["validation_r2"] < initial["validation_r2"]
    for key in ("validation_r2", "test_r2"):
        assert row[key] == initial[key] == base.output_record[key]


def test_acceptance_stops_harmful_layer_and_propagates_used_metric(monkeypatch):
    cell = smoke_cell()
    data = make_data(cell.task, cell.n, cell.seed)
    offsets = ((3, 2, 2), (7, 6, 6))
    observe, _, _ = capture_stack_fits(monkeypatch, lambda _, layer, p: offsets[layer][p])
    metrics = []
    propagated = []
    original_block = coupled.initial_block_metric

    def update(_fit, x):
        metric = torch.diag(torch.arange(1, x.shape[1] + 1, dtype=DTYPE)) + len(metrics)
        metrics.append(metric)
        return metric

    def capture_block(v, M_x, *args):
        propagated.append(M_x)
        return original_block(v, M_x, *args)

    monkeypatch.setattr(coupled, "gradient_metric", update)
    monkeypatch.setattr(coupled, "initial_block_metric", capture_block)
    result = fit_stack(data, cell.seed, stack_config("AB-loo", True), observe_inputs=observe)
    assert len(result.layers) == 1
    assert len(result.training_inputs) == 2
    assert [r["accepted"] for r in result.records] == [True, True, False, False, False, False]
    assert result.output_record is result.records[1]
    assert all(r["oof_train_r2"] is None for r in result.records)
    assert len(metrics) == 4
    assert len(propagated) == 1 and torch.equal(propagated[0], metrics[0])


def test_acceptance_fold_falls_back_to_last_accepted_layer(monkeypatch):
    cell = smoke_cell()
    data = make_data(cell.task, cell.n, cell.seed)
    (keep, held), (other_keep, other_held) = fold_indices(cell.n, 2, cell.seed)
    stopped = tuple(keep.tolist())
    other = tuple(other_keep.tolist())

    def validation_offset(indices, layer, _pass):
        return 4 if indices == stopped and layer == 1 else 3 - layer

    observe, fits, _ = capture_stack_fits(monkeypatch, validation_offset)
    result = fit_stack(data, cell.seed, stack_config("B", True), observe_inputs=observe)
    assert len(result.layers) == 3
    x = data.train.x
    fallback = fits[stopped, 0][0][0].output.predict(x[held])
    other_layer1 = fits[other, 0][0][0].output.predict(x[other_held])
    other_layer2 = fits[other, 1][0][0].output.predict(torch.cat((x[other_held], other_layer1), 1))
    assert torch.equal(result.training_inputs[2][held, -1:], fallback)
    assert torch.equal(result.training_inputs[2][other_held, -1:], other_layer2)


def test_b_smooth_forwarded_belief_uses_next_alpha(monkeypatch):
    task = smoke_task(TASK_TABLE["t1b_smooth"])
    n, seed = 64, 1
    data = make_data(task, n, seed)
    config = stack_config("B-smooth", True)
    observe, fits, _ = capture_stack_fits(monkeypatch)
    result = fit_stack(data, seed, config, observe_inputs=observe)
    root = tuple(range(n))
    first, _, _ = fits[root, 0][0]
    second, _, validation_inputs = fits[root, 1][0]
    assert first.output.alpha < 1 == second.output.alpha
    assert result.records[0]["alpha"] == first.output.alpha
    assert result.records[0]["validation_r2"] == r2(first.validation, data.val.y)
    assert result.records[0]["test_r2"] == r2(first.output.predict(data.test.x), data.test.y)

    def smooth_reference(candidate, train_x, y, x):
        fit = candidate.output
        A = fit.preact(train_x).abs()
        alpha = min(10 * fit.alpha, 1)
        decoder = solve_regularized_normal_equations(A.T @ A, A.T @ y, alpha=(alpha, "trace"))
        return fit.preact(x).abs() @ decoder

    def check_folds(indices):
        parent = tuple(indices.tolist())
        _, layer_two_inputs, _ = fits[parent, 1][0]
        for keep, held in fold_indices(len(indices), config.folds, seed):
            keep_rows = indices[keep]
            candidate, train_x, _ = fits[tuple(keep_rows.tolist()), 0][0]
            expected = smooth_reference(
                candidate, train_x, data.train.y[keep_rows], data.train.x[indices[held]]
            )
            torch.testing.assert_close(
                layer_two_inputs[held, -1:], expected, rtol=1e-12, atol=1e-12
            )

    indices = torch.arange(n)
    check_folds(indices)
    for keep, _ in fold_indices(n, config.folds, seed):
        check_folds(indices[keep])
    expected_val = smooth_reference(first, data.train.x, data.train.y, data.val.x)
    torch.testing.assert_close(validation_inputs[:, -1:], expected_val, rtol=1e-12, atol=1e-12)
    expected_test = smooth_reference(first, data.train.x, data.train.y, data.test.x)
    test_inputs = torch.cat((data.test.x, expected_test), dim=1)
    assert result.records[1]["test_r2"] == pytest.approx(
        r2(second.output.predict(test_inputs), data.test.y)
    )
    assert second.forward is second.output


def test_resume(monkeypatch):
    cell = smoke_cell(("S-1000",))
    path = Path(__file__).with_name(f".ml_gate_resume_{os.getpid()}.json")
    try:
        args = {"workers": 1, "threads": 1, "identity": "test"}
        assert run_gate.run_cells([cell], path, {"rows": []}, **args) == 1
        saved = path.read_bytes()

        def unexpected(_job):
            pytest.fail("A matching row was recomputed")

        monkeypatch.setattr(run_gate, "run_cell", unexpected)
        assert run_gate.run_cells([cell], path, run_gate.load_results(path), **args) == 0
        assert path.read_bytes() == saved
    finally:
        path.unlink(missing_ok=True)


def test_analyzer_paired_interval_verdict_logic():
    seeds = (0, 1, 2)
    baseline = (0.37, 0.69, 0.42)

    def compare(deltas, **kwargs):
        rows = [
            {"arm": "S", "seed": s, "test_r2": b} for s, b in zip(seeds, baseline, strict=True)
        ]
        rows.extend(
            {"arm": "A", "seed": s, "test_r2": b + delta}
            for s, b, delta in zip(seeds, baseline, deltas)
        )
        return analyze_gate.paired_comparison(rows[::-1], "A", "S", seeds, **kwargs)

    result = compare((0.19, 0.20, 0.21), superiority=0.1)
    assert result.status == "PASS"
    expected_half = 4.30265273 * 0.01 / math.sqrt(3)
    assert (result.mean, result.lower, result.upper) == pytest.approx(
        (0.2, 0.2 - expected_half, 0.2 + expected_half)
    )
    assert compare((0.02, 0.03, 0.04), superiority=0.1).status == "FAIL"
    assert compare((0.02, 0.04, 0.19), superiority=0.1).status == "INCONCLUSIVE"
    assert compare((0.19, 0.21), superiority=0.1).status == "INCOMPLETE"
    assert compare((0.01, 0.02, 0.03), margin=0.02).status == "PASS"
    assert compare((-0.12, -0.10, -0.08), margin=0.02).status == "FAIL"
    assert compare((-0.04, -0.02, 0.02), margin=0.02).status == "INCONCLUSIVE"


def test_calibration_floor_only_applies_to_target_oracle():
    task = TASK_TABLE["t3_sub_sin"]
    scores = {**dict.fromkeys(S_ARMS, 0.2), "A-oracle": 0.40, "AB-oracle": 0.95}
    rows = [
        {
            "task": task.name,
            "n_train": task.primary_n,
            "task_params": asdict(task),
            "seed": seed,
            "arm": arm,
            "test_r2": score,
            "validation_r2": score,
        }
        for seed in (100, 101)
        for arm, score in scores.items()
    ]
    result = analyze_gate.calibration_check(rows, task)
    assert result["status"] == "PASS"
    assert result["headroom"] == pytest.approx(0.55)
    assert result["increase_dimension"] is False
    assert result["double_primary_n"] is False


def test_analyzer_student_t_quantiles_without_scipy(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    module = importlib.reload(analyze_gate)
    assert module.t_critical_95(2) == 4.302652729911275
    assert module.t_critical_95(9) == 2.2621571627982
    for df in (0, 31):
        with pytest.raises(ValueError, match="df in 1–30"):
            module.t_critical_95(df)


def test_analyzer_accepts_calibration_variants_and_refuses_duplicate_current_rows(
    monkeypatch, capsys
):
    monkeypatch.setattr(analyze_gate, "gate_code_identity", lambda: "current")
    monkeypatch.setattr(sys, "argv", ["analyze_gate", "unused.json"])
    row = {
        "task": "t1a_poly",
        "n_train": 4000,
        "seed": 0,
        "arm": "A",
        "task_params": {"d": 30, "r": 3},
        "test_r2": 0.2,
        "code_identity": "current",
        "config": {"threads": 1, "smoke": True},
    }
    rows = [row, {**row, "task_params": {"d": 45, "r": 3}}, {**row, "code_identity": "stale"}]
    monkeypatch.setattr(
        Path, "read_text", lambda _path: json.dumps({"rows": rows, "mode": "smoke"})
    )
    analyze_gate.main()
    printed = capsys.readouterr()
    assert not printed.err
    assert printed.out.count("0.2000 ± — (1)") == 2

    for threads in (1, 2):
        rows.append(
            {
                **row,
                "task_params": {"r": 3, "d": 30},
                "config": {**row["config"], "threads": threads},
            }
        )
        with pytest.raises(SystemExit) as err:
            analyze_gate.main()
        assert err.value.code == 2
        assert (
            "Duplicate result row (task, task_params, N, seed, arm): "
            "('t1a_poly', (('d', 30), ('r', 3)), 4000, 0, 'A')"
        ) in capsys.readouterr().err
        rows.pop()
