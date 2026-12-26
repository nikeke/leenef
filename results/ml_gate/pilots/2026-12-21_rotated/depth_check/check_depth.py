"""Check the depth ablation on generated fixtures and smoke seeds."""

from copy import deepcopy

import check_joint_fit as fixtures
import depth_data as data
import depth_fit as df
import pytest
import run_depth as run
import torch

SEED = 995
IDENTITY = "a" * 40


def fit_args(kind="wave"):
    x, directions, gains, centers = fixtures.bank()
    y = fixtures.draw("depth_labels", 2, len(x))
    return (
        x[:50],
        x[50:],
        y[:, :50],
        y[:, 50:],
        directions,
        gains,
        centers,
        kind,
        df.sf.directions(SEED, 6),
    )


@pytest.mark.parametrize("kind", ["wave", "abs"])
def test_fourier_matches_original_bitwise(kind, monkeypatch):
    args = fit_args(kind)
    old = df.jf.fit(*args)
    first_updates = []
    update = df.jf._update

    def capture(*values):
        if len(first_updates) % df.sf.STEPS == 0:
            first_updates.append(values[:5])
        else:
            first_updates.append(None)
        return update(*values)

    monkeypatch.setattr(df.jf, "_update", capture)
    pair = df.fit_pair(*args)
    assert len(first_updates) == 2 * df.sf.STEPS
    for left, right in zip(first_updates[0], first_updates[df.sf.STEPS], strict=True):
        assert torch.equal(left, right)
    new = pair["fourier"]
    linear = pair["linear"]
    index, _ = linear.predict(args[0])
    torch.testing.assert_close(index.square().mean(-1), torch.ones_like(index[:, 0]))
    torch.testing.assert_close(
        linear.selected.directions.norm(dim=-1), torch.ones_like(args[4][..., 0])
    )
    for left, right in zip(old.predict(args[0]), new.predict(args[0]), strict=True):
        assert torch.equal(left, right)
    assert torch.equal(old.trajectory_mse, new.trajectory_mse)
    assert torch.equal(old.starts, new.starts)
    assert torch.equal(old.steps, new.steps)
    assert [old.model_hash(j) for j in range(2)] == [new.model_hash(j) for j in range(2)]


def test_linear_sensitivity_includes_feature_scale():
    z = 3 * fixtures.draw("depth_sensitivity_index", 2, 3, 49) + 1.5
    target = fixtures.draw("depth_sensitivity_target", 2, 1, 49, 1)
    readout = df.ff._Ridge.fit(z.unsqueeze(-2), target, df.ff.OUTER_ALPHA)
    delta = fixtures.draw("depth_sensitivity_tangent", *z.shape)
    eps = 1e-6
    small, large = [
        readout.predict((z + s * eps * delta).unsqueeze(-2)).squeeze(-2) for s in (-1, 1)
    ]
    assert (readout.scale > 1).all()
    torch.testing.assert_close(
        df.linear_sensitivity(z, readout) * delta, (large - small) / (2 * eps)
    )


def test_linear_fit_uses_z_only_and_validation_changes_selection_only(monkeypatch):
    args = fit_args("abs")
    design_sizes, states = [], []
    ridge_fit = df.ff._Ridge.fit
    choose = df.jf._select

    def forbid_fourier(*_args):
        pytest.fail("linear trajectory evaluated Fourier features")

    def observe_fit(raw, target, alpha):
        design_sizes.append((raw.size(-2), raw.size(-1), alpha))
        return ridge_fit(raw, target, alpha)

    def observe_choices(path, steps, starts):
        states.append(path)
        return choose(path, steps, starts)

    monkeypatch.setattr(df.jf.f, "outer_features", forbid_fourier)
    monkeypatch.setattr(df.ff._Ridge, "fit", observe_fit)
    monkeypatch.setattr(df.jf, "_select", observe_choices)
    first = df.fit_linear(*args)
    x, val, y, y_val, *bank = args
    tied = df.fit_linear(x, -val, y, torch.full_like(y_val, 1e100), *bank)
    expected = [(6, len(x), df.ff.ALPHA)] + [(1, len(x), df.ff.OUTER_ALPHA)] * 13
    assert design_sizes == expected * 2
    assert first.trajectory_mse.shape == tied.trajectory_mse.shape == (2, 13, 12)
    assert (tied.trajectory_mse == tied.trajectory_mse[:, :1, :1]).all()
    assert (tied.starts == 0).all() and (tied.steps == 0).all()
    for old, new in zip(*states, strict=True):
        for name in ("directions", "center", "scale", "w"):
            assert torch.equal(getattr(old, name), getattr(new, name))
        for name in ("center", "scale", "weights"):
            assert torch.equal(getattr(old.readout, name), getattr(new.readout, name))
    z, pred = first.predict(val)
    assert z.shape == pred.shape == y_val.shape
    torch.testing.assert_close(first.selected.mse, (pred - y_val).square().mean(-1))


def test_frozen_slope_uses_fit_rows_of_selected_index(monkeypatch):
    args = fit_args()
    fourier = df.jf.fit(*args)
    before = [fourier.model_hash(task) for task in range(2)]
    z, _ = fourier.predict(args[0])

    def forbid_update(*_args):
        pytest.fail("frozen diagnostic changed upstream state")

    monkeypatch.setattr(df.jf, "_update", forbid_update)
    readout = df.fit_frozen_linear(fourier, args[0], args[2])
    assert before == [fourier.model_hash(task) for task in range(2)]
    raw = z.unsqueeze(-2)
    expected = df.ff._Ridge.fit(raw, (args[2] - fourier.bias).unsqueeze(-1), df.ff.OUTER_ALPHA)
    for name in ("center", "scale", "weights"):
        assert torch.equal(getattr(readout, name), getattr(expected, name))


@pytest.fixture(scope="module")
def wave_rows():
    return data.synthetic("wave", SEED, IDENTITY)


@pytest.mark.parametrize("stage", ["wave", "abs"])
def test_synthetic_data_audit_and_reproducibility(stage, wave_rows, monkeypatch):
    monkeypatch.setitem(run.STAGES, stage, range(SEED, SEED + 1))
    first = wave_rows if stage == "wave" else data.synthetic(stage, SEED, IDENTITY)
    run.validate(first, stage, SEED, IDENTITY)
    run.verify_data(first, stage, SEED)
    second = data.synthetic(stage, SEED, IDENTITY)
    assert run.previous.stable(first) == run.previous.stable(second)

    bad = deepcopy(first)
    bad[0]["fits"]["linear"]["start"] = 99
    with pytest.raises(ValueError, match="invalid final selection"):
        run.validate(bad, stage, SEED, IDENTITY)
    bad = deepcopy(first)
    bad[0]["fits"][data.DIAGNOSTIC]["source_model_hash"] = "0" * 64
    with pytest.raises(ValueError, match="invalid fixed Fourier-index"):
        run.validate(bad, stage, SEED, IDENTITY)
    bad = deepcopy(first)
    bad[0]["bank_hash"] = "0" * 64
    with pytest.raises(ValueError, match="starts or bank differ"):
        run.verify_data(bad, stage, SEED)


def test_dummy_housing_matches_old_fourier_and_flat_reference():
    (new,) = data.housing(SEED, IDENTITY, smoke=True)
    (old,) = data.previous.housing(SEED, IDENTITY, smoke=True)
    assert new["n"] == old["n"] == [96, 32, 64]
    assert new["dataset_metadata"] == old["dataset_metadata"]
    assert new["fits"]["fourier"] == old["joint"]
    assert new["fits"]["flat256"] == old["baselines"]["flat256"]
    assert len(new["fits"]["linear"]["trajectory_val_mse"]) == 13
    assert new["fits"]["linear"]["start"] == 0
    assert all(len(step) == 1 for step in new["fits"]["linear"]["trajectory_val_mse"])


def test_checkpoint_resume_skips_a_completed_seed(tmp_path, monkeypatch, wave_rows):
    stage = "wave"
    seeds = range(SEED, SEED + 2)
    monkeypatch.setitem(run.STAGES, stage, seeds)
    monkeypatch.setattr(run, "verify_data", lambda *_args: None)
    completed = tmp_path / stage / f"{SEED:04d}.json"
    run.write_atomic(completed, {"rows": wave_rows})

    class Pool:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def Pool(self, workers, initializer):
            assert workers == 2
            return self

        def imap_unordered(self, batch, jobs, chunksize):
            assert jobs == [(stage, SEED + 1, IDENTITY)]
            yield SEED + 1, [dict(row, seed=SEED + 1) for row in wave_rows]

    monkeypatch.setattr(run.multiprocessing, "get_context", lambda *_args: Pool())
    run.run_stage(tmp_path, stage, IDENTITY, wave_rows)
    assert [seed for seed, _ in run.seed_rows(tmp_path, stage, IDENTITY)] == list(seeds)


def test_freeze_rejects_uncommitted_sources(tmp_path, monkeypatch):
    head = run.subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(run, "PROTOCOL_DOC", "AGENTS.md")
    hashes = run.protocol()["source_hashes"]
    assert all(
        run.sha256((run.ROOT / path).read_bytes()).hexdigest() == h for path, h in hashes.items()
    )
    prior = {path: h for path, h in hashes.items() if "depth_check/" not in path}
    run.check_freeze(head, prior)
    extra = tmp_path / "untracked.py"
    extra.write_text("pass\n")
    with pytest.raises(ValueError, match="differ from the frozen commit"):
        run.check_freeze(head, {str(extra.resolve().relative_to(run.ROOT)): ""})


def test_summary_uses_seed_means_and_paired_intervals(capsys):
    rows = [
        dict(
            seed=seed,
            family=family,
            fits={
                "fourier": {"test_r2": value},
                "linear": {"test_r2": 0.0},
                "frozen_linear": {"test_r2": value},
            },
        )
        for seed, value in [(996, 0.25), (997, 0.75)]
        for family in data.families("wave")
    ]
    run.synthetic_summary(rows)
    output = capsys.readouterr().out
    assert (
        "six_task_seed_mean / fourier - linear / +0.500000 / [-1.078438, +2.078438] / 2/2"
        in output
    )
    assert (
        "six_task_seed_mean / fourier - frozen_linear / +0.000000 / [+0.000000, +0.000000] / 0/2"
        in output
    )
