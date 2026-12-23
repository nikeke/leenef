"""Check matched controls, data isolation and the joint study's seed checkpoints."""

from copy import deepcopy

import joint_data as data
import pytest
import run_joint as run
import torch

f, fd, js, sf = data.f, data.fd, data.js, data.sf
SEED = 995
IDENTITY = "a" * 40


@pytest.fixture(scope="module", autouse=True)
def threads():
    torch.set_num_threads(1)


@pytest.fixture(scope="module")
def wave():
    return data.synthetic("first", SEED, IDENTITY)


def test_post8_reproduces_next():
    x, y, teacher, _, _ = fd.prepare(SEED)
    columns = data.task_columns("wave")
    y = y[:, columns].T
    directions, raw = data.synthetic_bank(teacher, x, "wave", len(y))
    noise = js.innovations(SEED)
    assert torch.equal(noise[: f.ROUNDS], f.innovations(SEED))
    assert noise.shape == (32, f.SLOTS, 3)
    y_fit = y[:, None, : f.FIT]
    bias = y_fit.mean(-1, keepdim=True)
    target = (y_fit - bias).unsqueeze(-1)
    ridge = f.ff._Ridge.fit(raw[..., : f.FIT][:, None], target, f.ff.ALPHA)
    first = ridge.predict(raw[..., : f.FIT][:, None]).squeeze(-2)
    downstream = f.Downstream.fit(first + bias, target, js.OUTER)
    base = f.Candidate(ridge, downstream, f.ff._COLUMNS[3], kind="wave")
    original, previous = f.evolve(
        x,
        teacher.features(x),
        directions[0],
        base,
        y[:, None],
        bias,
        target,
        f.innovations(SEED),
        js.OUTER,
        "next",
    )
    _, bank8, result, _ = js.evolve(
        x[: f.RANK_END],
        y[:, : f.RANK_END],
        directions,
        raw[..., : f.RANK_END],
        noise[: f.ROUNDS],
        "wave",
        during=False,
    )
    assert torch.equal(bank8, original.directions)
    for (winners, scores, _), (new_scores, new_winners) in zip(previous, result, strict=True):
        assert winners == new_winners.tolist()
        assert scores == new_scores.tolist()


def test_final_guided_matches_previous_and_uses_only_fit_rows(monkeypatch):
    def draw(stream, *shape):
        return torch.randn(*shape, generator=fd.u.p.subrng(SEED, stream), dtype=fd.u.p.DTYPE)

    raw = draw("joint_check_raw", 2, 6, 117)
    y = draw("joint_check_labels", 2, 117)
    args = (raw[..., :91], raw[..., 91:], y[:, :91], y[:, 91:], sf.directions(SEED, 6), js.OUTER)
    old = sf.fit(*args)
    rng_state = torch.get_rng_state()
    new = js.guided(*args[:-1])
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert torch.equal(old.trajectory_mse, new.trajectory_mse)
    for i, arm in enumerate((0, 2, 3)):
        assert torch.equal(old.starts[:, arm], new.starts[:, i])
        assert torch.equal(old.steps[:, arm], new.steps[:, i])
        assert all(
            old.model_hash(task, arm) == new.model_hash(task, i) for task in range(len(raw))
        )

    evaluate = js.evaluation
    trace = []

    def observe(a, w, target, **kwargs):
        trace.append(w.clone())
        return evaluate(a, w, target, **kwargs)

    monkeypatch.setattr(js, "evaluation", observe)
    js.guided(*args[:-1])
    before = trace.copy()
    trace.clear()
    js.guided(args[0], args[1] + 1, args[2], args[3] * 3, args[4])
    assert len(trace) == sf.STEPS + 1
    assert all(torch.equal(left, right) for left, right in zip(before, trace, strict=True))


def test_wave_audit_and_archive_rejection(wave, tmp_path, monkeypatch):
    monkeypatch.setitem(run.STAGES, "first", range(SEED, SEED + 1))
    monkeypatch.setattr(run.forward.r, "gate_code_identity", lambda: IDENTITY)
    run.validate(wave, "first", SEED, IDENTITY)
    run.verify_data(wave, "first", SEED)
    (tmp_path / "first").mkdir()
    run.forward.r.write_atomic(tmp_path / "first" / f"{SEED:04d}.json", {"rows": wave})
    settings = dict(protocol=run.protocol(), identity=IDENTITY)
    run.forward.r.write_atomic(tmp_path / "run.json", settings)
    assert run.inspect(tmp_path)[1] == {"first": wave, "repeat": []}

    invalid = deepcopy(wave)
    invalid[0]["paths"]["during8"][1]["loss"][0] += 1
    with pytest.raises(ValueError, match="parent score"):
        run.validate(invalid, "first", SEED, IDENTITY)
    invalid = deepcopy(wave)
    invalid[0]["joint"]["frozen"]["trajectory_val_mse"][0][0] += 1
    with pytest.raises(ValueError, match="starts differ"):
        run.validate(invalid, "first", SEED, IDENTITY)
    invalid = deepcopy(wave)
    invalid[0]["bank_hashes"]["post8"] = "0" * 64
    with pytest.raises(ValueError, match="final bank differ"):
        run.verify_data(invalid, "first", SEED)

    monkeypatch.setattr(run.forward.r, "gate_code_identity", lambda: "b" * 40)
    with pytest.raises(ValueError, match="identity"):
        run.inspect(tmp_path)


def test_checkpoint_resume_only_dispatches_pending(wave, tmp_path, monkeypatch):
    monkeypatch.setitem(run.STAGES, "first", range(SEED, SEED + 2))
    second = [dict(row, seed=SEED + 1) for row in wave]
    monkeypatch.setattr(run, "verify_data", lambda rows, stage, seed: None)
    interrupted = True

    class FakePool:
        def __enter__(self):
            return self

        def __exit__(self, *_error):
            return False

        def imap_unordered(self, worker, jobs, chunksize):
            assert worker is run.batch
            expected = [("first", seed, IDENTITY) for seed in range(SEED, SEED + 2)]
            if interrupted:
                assert jobs == expected
                yield SEED, wave
                raise InterruptedError
            assert jobs == expected[1:]
            yield SEED + 1, second

    monkeypatch.setattr(
        run.multiprocessing.get_context("spawn"), "Pool", lambda *_a, **_kw: FakePool()
    )
    with pytest.raises(InterruptedError):
        run.run_stage(tmp_path, "first", IDENTITY)
    prior = tmp_path / "first" / f"{SEED:04d}.json"
    original = prior.read_bytes()
    interrupted = False
    assert run.run_stage(tmp_path, "first", IDENTITY) == wave + second
    assert prior.read_bytes() == original
    assert not list((tmp_path / "first").glob("*.pending"))


def test_housing_controls_freeze_before_heldout(monkeypatch):
    x = torch.randn(3900, 8, generator=fd.u.p.subrng(998, "joint_housing_smoke")).float()
    y = (x[:, :1] * 0.4 + x[:, 1:2].abs() + 0.2 * x[:, -1:]).float()

    def loader(seed, *, standardize, download_if_missing):
        assert (seed, standardize, download_if_missing) == (998, False, False)
        hashes = {name: "0" * 64 for name in ("data_npz", "target_npz", "sklearn_cache")}
        return x[:-400], y[:-400], x[-400:], y[-400:], {"raw_hashes": hashes, "n_test": 400}

    monkeypatch.setattr(data.real_data, "_load_california_housing", loader)
    monkeypatch.setitem(run.STAGES, "housing", range(998, 999))
    monkeypatch.setattr(run.previous, "HOUSING_ROWS", (500, 3000, 400))
    first = data.housing(998, IDENTITY)[0]
    run.validate([first], "housing", 998, IDENTITY)
    run.verify_data([first], "housing", 998)
    x[-400:] *= 2
    y[-400:] += 3
    after = data.housing(998, IDENTITY)[0]
    run.validate([after], "housing", 998, IDENTITY)
    for key in ("bank", "coordinates"):
        assert first[key]["val_mse"] == after[key]["val_mse"]
        for arm, result in first[key]["fits"].items():
            assert result["model_hash"] == after[key]["fits"][arm]["model_hash"]
            assert result["test_r2"] != after[key]["fits"][arm]["test_r2"]
    assert first["joint"]["model_hash"] == after["joint"]["model_hash"]
    assert first["joint"]["trajectory_val_mse"] == after["joint"]["trajectory_val_mse"]
    assert first["joint"]["test_r2"] != after["joint"]["test_r2"]
    for key, control in first["baselines"].items():
        assert control["alpha"] == after["baselines"][key]["alpha"]
        assert control["losses"] == after["baselines"][key]["losses"]
        assert control["model_hash"] == after["baselines"][key]["model_hash"]
        assert control["test_r2"] != after["baselines"][key]["test_r2"]
    assert first["bank_hash"] == after["bank_hash"]
    assert first["dataset_metadata"] != after["dataset_metadata"]


def test_pairing_and_stage_logic(monkeypatch):
    for stage in ("first", "repeat"):
        monkeypatch.setitem(run.STAGES, stage, range(995, 997))

    def panel(stage, gaps):
        rows = []
        for seed, effect in zip(run.STAGES[stage], gaps, strict=True):
            for index, family in enumerate(data.families(stage)):
                rows.append(
                    dict(
                        seed=seed,
                        family=family,
                        banks={
                            bank: {
                                "fits": {
                                    "guided": {
                                        "test_r2": effect
                                        if bank == "during8" and index == 0
                                        else 0.0
                                    }
                                }
                            }
                            for bank in js.BANKS
                        },
                        joint={bank: {"test_r2": 0.0} for bank in data.JOINT_BANKS},
                    )
                )
        return rows

    stages = {"first": panel("first", (0.6, 0.6)), "repeat": panel("repeat", (0.3, 0.3))}
    assert run.following("first", stages) == "repeat"
    assert run.following("repeat", stages) == "transfer"
    delta, lo, hi, wins, n = run.paired(stages["first"], run.CONTRASTS["during_vs_post8"])
    assert (delta, lo, hi, wins, n) == pytest.approx((0.1, 0.1, 0.1, 2, 2))
    stages["repeat"] = panel("repeat", (0.3, 0.0))
    assert run.following("repeat", stages) == "housing"
