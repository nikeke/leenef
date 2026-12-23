"""Verify the frozen chooser, diagnostic cells and stage decisions."""

from copy import deepcopy

import pytest
import run_diagnosis as s
import torch

d, f, fd = s.d, s.f, s.fd
SEED = 995
IDENTITY = "a" * 40


@pytest.fixture
def protocol(monkeypatch):
    monkeypatch.setattr(
        s,
        "STAGES",
        {
            "first": (range(995, 997), "fourier"),
            "repeat": (range(997, 999), "fourier"),
            "abs": (range(995, 997), "abs"),
        },
    )
    monkeypatch.setattr(s.forward.r, "gate_code_identity", lambda: IDENTITY)


@pytest.fixture(scope="module")
def smoke():
    return d.batch(SEED, IDENTITY, "fourier")


def test_registered_stages():
    assert s.STAGES == {
        "first": (range(2440, 2504), "fourier"),
        "repeat": (range(2504, 2568), "fourier"),
        "abs": (range(2568, 2632), "abs"),
    }
    assert len(s.WAVE) == len(s.ABS) == 6


def test_frozen_ordinary_predictions_and_recovery(protocol, smoke):
    assert s.validate(smoke, "first", IDENTITY) == {SEED}
    original = f.batch(SEED, IDENTITY, "fourier")
    for row, previous, kind in zip(smoke, original, d.FAMILY_KINDS, strict=True):
        assert row["next_choice"] == previous["choices"]["next"]
        for name, old_name in (
            ("e_y", f"next_{kind}"),
            ("next", row["next_choice"]),
            ("flat", "flat"),
        ):
            assert row["fits"][name].items() <= previous["fits"][old_name].items()
        for key, hashes in previous["dataset_metadata"].items():
            assert hashes.items() <= row["dataset_metadata"][key].items()
        assert abs(row["fits"]["h"]["second"] - row["fits"]["t_h"]["second"]) < 1e-6


def test_privileged_data_and_test_draw_follow_ordinary_freeze(monkeypatch):
    observed = []

    def record(function, name):
        def wrapped(*args, **kwargs):
            result = function(*args, **kwargs)
            observed.append(name)
            return result

        return wrapped

    inputs = fd.u.inputs

    def draw(seed, stream, n):
        observed.append(stream)
        return inputs(seed, stream, n)

    monkeypatch.setattr(fd.u, "inputs", draw)
    monkeypatch.setattr(f, "fit", record(f.fit, "ordinary"))
    monkeypatch.setattr(d, "fit_references", record(d.fit_references, "privileged"))
    d.batch(996, IDENTITY, "abs")
    assert observed == ["calibration", "ordinary", d.POPULATION_STREAM, "privileged", "test"]


def test_exact_bank_and_matched_evolved_activity():
    x, noisy, teacher, _, _ = fd.prepare(997)
    exact = d.exact_bank(teacher, x)
    a, w = teacher.bank(x @ teacher.rotation)
    torch.testing.assert_close(exact[0, 0], a.T, rtol=0, atol=0)
    torch.testing.assert_close(exact[-1, 0], w.T, rtol=0, atol=0)
    features = teacher.features(x)
    models, bias, _, _, _ = f.fit(
        x,
        features,
        teacher.directions[:, :12],
        noisy[:, f.TRANSFER],
        f.innovations(997),
        "fourier",
    )
    raw = d.evolved_bank(models, x, features)
    for kind in f.KINDS:
        fit = models[f"next_{kind}"]
        rows = d.KIND_ROWS[kind]
        original = fit.predict(fit.raw(x, features), bias, "fourier")[0]
        got = fit.first.weights[rows].mT @ (
            (raw[rows] - fit.first.center[rows]) / fit.first.scale[rows]
        )
        torch.testing.assert_close(
            (got.squeeze(-2) + bias[rows])[:, 0], original[rows], rtol=0, atol=0
        )


def panel(stage, shift):
    return [
        dict(
            seed=seed,
            family=family,
            fits={
                name: {"second": 0.5 + (shift if name == "t_y" and family in s.WAVE else 0)}
                for name in d.EVALUATED
            },
        )
        for seed in s.STAGES[stage][0]
        for family in d.FAMILIES
    ]


def test_stage_logic(protocol):
    first, repeat = (panel(stage, 0.125) for stage in ("first", "repeat"))
    panels = dict(first=first, repeat=repeat)
    assert s.following("first", {"first": panel("first", 0)}) == "repeat"
    assert s.following("repeat", panels) == "abs"
    assert s.replicated(panels) == {
        "T_y-E_y": "positive",
        "T_h-T_y": "negative",
        "E_h-E_y": "unresolved",
        "T_h-E_h": "unresolved",
        "T_population-T_y": "negative",
        "T_h-T_population": "unresolved",
    }
    assert s.following("repeat", panels | {"repeat": panel("repeat", -0.125)}) is None
    with pytest.raises(ValueError, match="complete stage"):
        s.following("repeat", panels | {"repeat": repeat[: len(d.FAMILIES)]})
    assert s.paired(first, s.CONTRASTS["T_y-E_y"], s.ABS) == (0, 0, 0)
    first[len(d.FAMILIES)]["fits"]["t_y"]["second"] = 0.375  # Abs still excluded.
    first[-1]["fits"]["t_y"]["second"] = 0.5
    delta, lo, hi = s.paired(first, s.CONTRASTS["T_y-E_y"], s.WAVE)
    assert delta == pytest.approx(0.125 * 11 / 12)
    assert (hi - lo) / 2 == pytest.approx(6.313751514675 * 0.125 / 12)


def test_integrity_and_resume(protocol, smoke, tmp_path):
    class Pool:
        def imap_unordered(self, worker, jobs):
            assert worker is s.batch
            if interrupted:
                assert len(jobs) == 2
                yield smoke
                raise InterruptedError
            assert jobs == [(996, IDENTITY, "fourier")]
            yield [dict(row, seed=996) for row in smoke]

    interrupted = True
    launch = s.forward.environment()
    with pytest.raises(InterruptedError):
        s.run_stage(tmp_path, "first", Pool(), launch)
    path = tmp_path / "first.json"
    data = s.load(path, "first")
    assert data["rows"] == smoke
    assert not list(tmp_path.glob("*.pending"))
    for rows in (smoke[:-1], smoke + smoke):
        with pytest.raises(ValueError, match="seed blocks"):
            s.validate(rows, "first", IDENTITY)
    corrupt = deepcopy(smoke)
    corrupt[0]["fits"]["t_h"]["first"] = 0
    with pytest.raises(ValueError, match="hidden recovery"):
        s.validate(corrupt, "first", IDENTITY)
    s.forward.r.write_atomic(path, data | {"config": data["config"] | {"source_hashes": {}}})
    with pytest.raises(ValueError, match="source or design mismatch"):
        s.load(path, "first")
    s.forward.r.write_atomic(path, data)
    with pytest.raises(ValueError, match="environment or HEAD changed"):
        s.run_stage(tmp_path, "first", Pool(), launch | {"platform": "different"})
    interrupted = False
    assert s.complete("first", s.run_stage(tmp_path, "first", Pool(), launch))
    assert list(s.read_stages(tmp_path)) == ["first", "repeat"]
    (tmp_path / "abs.json").touch()
    with pytest.raises(ValueError, match="unexpected stage archives"):
        s.read_stages(tmp_path)
