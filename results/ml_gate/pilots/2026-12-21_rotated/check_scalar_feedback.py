"""Check the calculus, split isolation, controls and registered stage logic."""

from copy import deepcopy

import diagnosis
import pytest
import run_scalar_feedback as run
import torch

data, sf, f, fd, ff = run.data, run.sf, run.f, run.fd, run.ff
IDENTITY = "a" * 40
SEED = 995


def random(seed, stream, *shape):
    return torch.randn(*shape, dtype=fd.u.p.DTYPE, generator=fd.u.p.subrng(seed, stream))


@pytest.mark.parametrize("outer", ["fourier", "abs"])
def test_fixed_readout_and_normalized_index_derivatives(outer):
    a = random(995, "derivative_a", 2, 6, 99)
    a -= a.mean(-1, keepdim=True)
    w = sf.unit_index(a, random(995, "derivative_w", 2, 3, 6))
    delta = random(995, "derivative_delta", 2, 3, 6)
    y = random(995, "derivative_y", 2, 1, 99, 1)
    z = w @ a
    raw = f.outer_features(z, outer)
    ridge = ff._Ridge.fit(raw, y, ff.OUTER_ALPHA)
    s = sf.sensitivity(z, raw, ridge, outer)
    design, radial = sf.tangent(a, z)
    eps = 1e-6
    dx = (design @ delta.unsqueeze(-1)).squeeze(-1)
    plus, minus = [sf.unit_index(a, w + sign * eps * delta) @ a for sign in (1, -1)]

    def predict(index):
        return ridge.predict(f.outer_features(index, outer)).squeeze(-2)

    if outer == "abs":
        # Exclude nonsmooth points from the central finite-difference comparison.
        keep = (z.unsqueeze(-2) - ff._CENTERS[:, None]).abs().amin(-2) > 1e-4
    else:
        keep = torch.ones_like(z, dtype=torch.bool)
    torch.testing.assert_close(
        s[keep],
        ((predict(z + eps) - predict(z - eps)) / (2 * eps))[keep],
        atol=1e-7,
        rtol=1e-7,
    )
    torch.testing.assert_close(dx, (plus - minus) / (2 * eps), atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(
        (s * dx)[keep],
        ((predict(plus) - predict(minus)) / (2 * eps))[keep],
        atol=1e-7,
        rtol=1e-7,
    )
    torch.testing.assert_close((dx * z).mean(-1), torch.zeros_like(w[..., 0]))
    torch.testing.assert_close((delta - w * (radial * delta).sum(-1, keepdim=True)) @ a, dx)


def test_feedback_cap_and_renormalization():
    a = torch.eye(4, dtype=fd.u.p.DTYPE).sub(0.25)[None]
    w = sf.unit_index(a, a.new_tensor([[[1, -1, 0, 0]]]))
    z = w @ a
    d = a.new_tensor([[[0, 0, 1, -1]]])
    v = d @ a
    w_next = sf.update(a, w, z, torch.ones_like(z), 500 * v)
    expected = sf.unit_index(a, w + sf.CAP * d / v.square().mean().sqrt())
    torch.testing.assert_close(w_next, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close((w_next @ a).square().mean(), a.new_tensor(1.0))
    torch.testing.assert_close(sf.update(a, w, z, z, z * 0), w)


@pytest.fixture(scope="module")
def smoke():
    return data.synthetic(SEED, IDENTITY, "fourier", "exact")


@pytest.fixture
def protocol(monkeypatch):
    monkeypatch.setattr(
        run,
        "STAGES",
        {
            "first": (range(995, 997), "fourier", "exact"),
            "repeat": (range(997, 999), "fourier", "exact"),
            "transfer": (range(995, 997), "fourier", "evolved"),
            "abs": (range(995, 997), "abs", "exact"),
            "housing": (range(997, 999), "fourier", "coordinates"),
        },
    )
    monkeypatch.setattr(run.forward.r, "gate_code_identity", lambda: IDENTITY)


def test_frozen_ordinary_reference_and_exact_bank(protocol, smoke):
    x, noisy, teacher, _, _ = fd.prepare(SEED)
    exact = diagnosis.exact_bank(teacher, x)[-len(data.FAMILIES) :]
    torch.testing.assert_close(data.wave_bank(teacher, x, None), exact[:, 0], rtol=0, atol=0)
    y = noisy[:, data.WAVE_TASKS]
    bias, target = diagnosis.labels(y[: f.FIT])
    frozen = diagnosis.Readout.fit(
        exact[..., : f.FIT], y[: f.FIT], exact[..., : f.FIT], bias, target, "fourier"
    )
    test = fd.u.inputs(SEED, "test", fd.u.TEST)
    exact_test = diagnosis.exact_bank(teacher, test)[-len(data.FAMILIES) :]
    truth, hidden = teacher.targets(test)
    z, pred = frozen.predict(exact_test, bias, "fourier")
    scores = fd.md.scores(pred, truth[:, data.WAVE_TASKS])
    alignment = torch.nn.functional.cosine_similarity(
        z - z.mean(-1, keepdim=True),
        (hidden[:, data.WAVE_TASKS] - hidden[:, data.WAVE_TASKS].mean(0)).T,
    ).square()
    assert run.validate(smoke, "first", IDENTITY) == {SEED}
    for task, row in enumerate(smoke):
        assert row["fits"]["ridge"]["test_r2"] == pytest.approx(float(scores[task]), abs=1e-12)
        assert row["fits"]["ridge"]["alignment"] == pytest.approx(
            float(alignment[task]), abs=1e-12
        )


def test_shared_starts_candidate_budget_and_fit_only_updates(monkeypatch):
    raw = random(997, "control_raw", 3, 6, 150)
    target = random(997, "control_target", 3, 150)
    draws = sf.directions(997, 6)
    real_fit = ff._Ridge.fit
    scalar_batches = []

    def record(raw, targets, alpha):
        if alpha == ff.OUTER_ALPHA:
            scalar_batches.append(raw[..., 0, :].clone())
        return real_fit(raw, targets, alpha)

    monkeypatch.setattr(ff._Ridge, "fit", record)
    a, val = raw[..., :100], raw[..., 100:]
    y, y_val = target[..., :100], target[..., 100:]
    rng_state = torch.get_rng_state()
    first = sf.fit(a, val, y, y_val, draws, "fourier")
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert len(scalar_batches) == 2 * sf.STEPS + 1
    assert all(batch.shape == (len(raw), sf.STARTS, 100) for batch in scalar_batches)
    standardized = (a - first.center) / first.scale
    shared = draws[: sf.STARTS - 1].expand(len(a), -1, -1)
    expected = sf.unit_index(standardized, shared) @ standardized
    torch.testing.assert_close(scalar_batches[0][:, 1:], expected)
    for batch, values in zip(
        scalar_batches[sf.STEPS + 1 :], draws[sf.STARTS - 1 :].split(sf.STARTS), strict=True
    ):
        expected = sf.unit_index(standardized, values.expand(len(a), -1, -1)) @ standardized
        torch.testing.assert_close(batch, expected)
    histories = scalar_batches.copy()
    scalar_batches.clear()
    sf.fit(a, val + 1, y, y_val + 1, draws, "fourier")
    assert all(torch.equal(x, y) for x, y in zip(histories, scalar_batches, strict=True))
    same_model = first.selected.take(torch.zeros(len(raw), dtype=torch.long))
    first.selected = sf.join([same_model] * len(sf.ARMS))
    perturbed_scores = torch.arange(len(sf.ARMS), dtype=raw.dtype)[None]
    ties = data.selection_record(first, 0, perturbed_scores, perturbed_scores)["fits"]
    assert {fit["test_r2"] for fit in ties.values()} == {0}
    assert {fit["alignment"] for fit in ties.values()} == {0}


def test_heldout_draw_and_reserved_rows_follow_selection(monkeypatch, smoke):
    prepare, draw = fd.prepare, fd.u.inputs
    original_fit = sf.fit
    choices = []

    def change_reserved(seed):
        x, noisy, teacher, rms, calibration = prepare(seed)
        x[f.FIT : f.RANK_END] += 5
        noisy[f.FIT : f.RANK_END] -= 5
        return x, noisy, teacher, rms, calibration

    def fit(*args):
        result = original_fit(*args)
        choices.append(result)
        return result

    def change_test(seed, stream, rows):
        x = draw(seed, stream, rows)
        if stream == "test":
            assert len(choices) == 1
            return x + 0.5
        return x

    monkeypatch.setattr(fd, "prepare", change_reserved)
    monkeypatch.setattr(fd.u, "inputs", change_test)
    monkeypatch.setattr(sf, "fit", fit)
    alternate = data.synthetic(SEED, IDENTITY, "fourier", "exact")
    for a, b in zip(smoke, alternate, strict=True):
        assert a["trajectory_val_mse"] == b["trajectory_val_mse"]
        assert a["fresh_val_mse"] == b["fresh_val_mse"]
        for arm in sf.ARMS:
            assert a["fits"][arm]["model_hash"] == b["fits"][arm]["model_hash"]
        assert (
            a["dataset_metadata"]["raw_hashes"]["test"]
            != b["dataset_metadata"]["raw_hashes"]["test"]
        )


def test_evolved_group_matches_frozen_fitness_without_chooser():
    x, noisy, teacher, _, _ = fd.prepare(998)
    y = noisy[:, data.WAVE_TASKS].clone()
    features = teacher.features(x)
    models, *_ = f.fit(x, features, teacher.directions[:, :12], y, f.innovations(998), "fourier")
    expected = models["next_wave"].raw(x, features)[:, 0]
    suffix_changed = y.clone()
    suffix_changed[f.RANK_END :] += 100
    evolved = data.wave_group(998, teacher, x, suffix_changed, "fourier")
    torch.testing.assert_close(data.wave_bank(teacher, x, evolved), expected, rtol=0, atol=0)


def test_dummy_housing_preprocessing_and_test_isolation(monkeypatch):
    rd = data.real_data
    x = random(998, "dummy_housing", 3900, 8).float()
    y = (x[:, :1] + 0.5 * x[:, 1:2].square()).float()
    keep, held = rd.split_indices(len(x) - 400, 3000, 998)

    def loader(seed, *, standardize, download_if_missing):
        assert (seed, standardize, download_if_missing) == (998, False, False)
        return x[:-400], y[:-400], x[-400:], y[-400:], {"raw_hashes": {}}

    monkeypatch.setattr(rd, "_load_california_housing", loader)
    cell = rd.Cell(data.HOUSING, 998, ())
    base = rd.load_data(cell)
    mean = x[keep].mean(0)
    scale = x[keep].std(0)
    torch.testing.assert_close(base.val.x, ((x[held] - mean) / scale).double())
    assert not torch.isin(keep, held).any()

    original = data.housing(998, IDENTITY)[0]
    x[-400:] += 2
    y[-400:] -= 3
    alternate = data.housing(998, IDENTITY)[0]
    assert original["trajectory_val_mse"] == alternate["trajectory_val_mse"]
    assert original["fresh_val_mse"] == alternate["fresh_val_mse"]
    for name in sf.ARMS:
        before, after = original["fits"][name], alternate["fits"][name]
        assert before["model_hash"] == after["model_hash"]
        assert before["test_r2"] != after["test_r2"]
    for name in original["baselines"]:
        before, after = original["baselines"][name], alternate["baselines"][name]
        assert before["alpha"] == after["alpha"]
        assert before["val_mse"] == after["val_mse"]
        assert before["test_r2"] != after["test_r2"]
    assert (
        original["dataset_metadata"]["processed_hashes"]["x_test"]
        != (alternate["dataset_metadata"]["processed_hashes"]["x_test"])
    )


def panel(stage, wave_diffs, fold_diffs):
    effects = dict(zip(run.PRIMARY, (wave_diffs, fold_diffs), strict=True))
    return [
        dict(
            seed=seed,
            family=family,
            fits={
                "guided": {"test_r2": 0.5},
                "ridge": {"test_r2": 0.5 - effects.get(family, (0, 0))[0]},
                "random": {"test_r2": 0.5 - effects.get(family, (0, 0))[1]},
            },
        )
        for seed in run.STAGES[stage][0]
        for family in run.families(stage)
    ]


def test_stage_logic(protocol):
    assert run.STAGES["transfer"][0] == run.STAGES["abs"][0]
    first = panel("first", (0.1, 0.1), (0.1, 0.1))
    repeat = panel("repeat", (0.1, 0.1), (0.1, -0.1))
    panels = dict(first=first, repeat=repeat)
    assert run.following("first", panels) == "repeat"
    assert run.replicated(panels) == {run.PRIMARY[0]: True, run.PRIMARY[1]: False}
    assert run.following("repeat", panels) == "transfer"
    transfer = panel("transfer", (0, 0), (0, 0))
    assert run.following("transfer", panels | {"transfer": transfer}) == "housing"
    panels["repeat"] = panel("repeat", (0.1, 0), (-0.1, 0.1))
    assert run.following("repeat", panels) == "abs"
    absolute = panel("abs", (0, 0), (0, 0))
    assert run.following("abs", panels | {"abs": absolute}) == "housing"
    housing = panel("housing", (0, 0), (0, 0))
    assert run.following("housing", {"housing": housing}) is None
    with pytest.raises(ValueError, match="complete stage"):
        run.following("repeat", panels | {"repeat": repeat[: len(data.FAMILIES)]})
    changed = deepcopy(first)
    changed[len(data.FAMILIES)]["fits"]["guided"]["test_r2"] += 0.2
    estimate, lo, hi = run.paired(changed, (run.PRIMARY[0],), "ridge")
    assert estimate == pytest.approx(0.2)
    assert (hi - lo) / 2 == pytest.approx(6.313751514675 * 0.1)


def test_validation_rejects_drift_and_resumes(protocol, smoke, tmp_path):
    class Pool:
        def imap_unordered(self, worker, jobs):
            assert worker is run.batch
            if interrupted:
                assert len(jobs) == 2
                yield smoke
                raise InterruptedError
            assert jobs == [("first", 996, IDENTITY)]
            yield [dict(row, seed=996) for row in smoke]

    interrupted = True
    launch = run.forward.environment()
    with pytest.raises(InterruptedError):
        run.run_stage(tmp_path, "first", Pool(), launch)
    path = tmp_path / "first.json"
    saved = run.load(path, "first")
    assert saved["rows"] == smoke
    assert not list(tmp_path.glob("*.pending"))
    for rows in (smoke[:-1], smoke + smoke):
        with pytest.raises(ValueError, match="seed blocks"):
            run.validate(rows, "first", IDENTITY)
    corrupt = deepcopy(smoke)
    corrupt[0]["fits"]["guided"]["val_mse"] += 1
    with pytest.raises(ValueError, match="guided result"):
        run.validate(corrupt, "first", IDENTITY)
    run.forward.r.write_atomic(path, saved | {"config": saved["config"] | {"source_hashes": {}}})
    with pytest.raises(ValueError, match="source or design mismatch"):
        run.load(path, "first")
    run.forward.r.write_atomic(path, saved)
    with pytest.raises(ValueError, match="environment or HEAD changed"):
        run.run_stage(tmp_path, "first", Pool(), launch | {"platform": "different"})
    interrupted = False
    assert run.complete("first", run.run_stage(tmp_path, "first", Pool(), launch))
    assert list(run.read_stages(tmp_path)) == ["first", "repeat"]
    (tmp_path / "housing.json").touch()
    with pytest.raises(ValueError, match="unexpected stage archives"):
        run.read_stages(tmp_path)
