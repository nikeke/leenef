"""Check mutation-pilot provenance, interrupted writes and conditional stages."""

from copy import deepcopy

import fitness_summary
import pytest
import run_fitness as s

SEED, IDENTITY = 995, "a" * 40


@pytest.fixture
def protocol(monkeypatch):
    monkeypatch.setattr(
        s,
        "STAGES",
        dict(
            first=(range(995, 997), "fourier"),
            repeat=(range(997, 999), "fourier"),
            abs=(range(995, 997), "abs"),
        ),
    )
    monkeypatch.setattr(s.forward.r, "gate_code_identity", lambda: IDENTITY)


@pytest.fixture(scope="module")
def smoke():
    return s.f.batch(SEED, IDENTITY, "fourier")


def without_timing(rows):
    return [{k: v for k, v in row.items() if k != "batch_fit_seconds"} for row in rows]


def test_registered_seeds_and_outer_bases():
    assert s.STAGES == {
        "first": (range(2248, 2312), "fourier"),
        "repeat": (range(2312, 2376), "fourier"),
        "abs": (range(2376, 2440), "abs"),
    }


def test_real_smoke_reproducibility_and_archive_validation(protocol, smoke):
    assert s.validate(smoke, "first", IDENTITY) == {SEED}
    assert tuple(row["family"] for row in smoke) == s.FAMILIES
    rerun = s.f.batch(SEED, IDENTITY, "fourier")
    assert without_timing(smoke) == without_timing(rerun)
    for rows in (smoke[:-1], smoke + smoke):
        with pytest.raises(ValueError, match="seed blocks"):
            s.validate(rows, "first", IDENTITY)
    with pytest.raises(ValueError, match="stale"):
        s.validate(smoke, "first", "b" * 40)
    corrupt = deepcopy(smoke)
    corrupt[0]["dataset_metadata"]["raw_hashes"]["x"] = "broken"
    with pytest.raises(ValueError, match="data hashes"):
        s.validate(corrupt, "first", IDENTITY)
    corrupt = deepcopy(smoke)
    corrupt[0]["choices"]["next"] = "incorrect"
    with pytest.raises(ValueError, match="final validation choice"):
        s.validate(corrupt, "first", IDENTITY)
    corrupt = deepcopy(smoke)
    round_ = corrupt[0]["history"]["next_wave"][0]
    round_["winner"] = (round_["winner"] + 1) % (s.f.SLOTS + 1)
    with pytest.raises(ValueError, match="mutation scores or winner"):
        s.validate(corrupt, "first", IDENTITY)


def panel(stage, delta, veto=None):
    choices = dict(next="next_abs", now="now_wave", frozen="quadratic")
    scores = {name: {"second": 0.5} for name in ("flat", *choices.values())}
    return [
        dict(
            seed=seed,
            family=family,
            choices=choices.copy(),
            fits=deepcopy(scores)
            | {"next_abs": {"second": 0.5 + delta}}
            | ({choices.get(veto, veto): {"second": 0.5 + delta}} if veto else {}),
        )
        for seed in s.STAGES[stage][0]
        for family in s.FAMILIES
    ]


def test_paired_verdict_and_gating(protocol):
    first, repeat = (panel(stage, 0.125) for stage in ("first", "repeat"))
    assert s.following("first", {"first": panel("first", -0.125)}) == "repeat"
    assert s.following("repeat", {"first": first, "repeat": repeat}) == "abs"
    assert s.following("abs", {"abs": panel("abs", 0.125)}) is None
    for arm in s.COMPARATORS:
        assert s.paired(first, arm) == (0.125, 0.125, 0.125, 2)
    partial = repeat[: len(s.FAMILIES)]
    assert s.paired(partial, "now") == (0.125, None, None, 1)
    with pytest.raises(ValueError, match="complete stage"):
        s.following("repeat", {"first": first, "repeat": partial})
    varied = deepcopy(first)
    for row in varied[len(s.FAMILIES) :]:
        row["fits"]["next_abs"]["second"] = 0.51
    assert s.paired(varied, "now")[1] < 0
    assert not s.passing("first", varied)


@pytest.mark.parametrize("veto", ("now", "frozen", "flat"))
def test_each_control_can_veto_either_panel(protocol, veto):
    panels = {stage: panel(stage, 0.125) for stage in ("first", "repeat")}
    for stage in panels:
        stopped = panel(stage, 0.125, veto=veto)
        for arm in s.COMPARATORS:
            assert s.paired(stopped, arm)[1] == (0 if arm == veto else 0.125)
        assert not s.passing(stage, stopped)
        assert s.following("repeat", panels | {stage: stopped}) is None


def test_interrupted_archive_and_resume(protocol, smoke, tmp_path, capsys):
    path = tmp_path / "first.json"
    launch = s.forward.environment()

    class Pool:
        def imap_unordered(self, worker, jobs):
            assert worker is s.batch
            if interrupted:
                yield smoke
                raise InterruptedError
            assert jobs == [(996, IDENTITY, "fourier")]
            yield [dict(row, seed=996) for row in smoke]

    interrupted = True
    with pytest.raises(InterruptedError):
        s.run_stage(tmp_path, "first", Pool(), launch)
    saved = s.load(path, "first")
    assert saved["rows"] == smoke
    assert not list(tmp_path.glob("*.pending"))
    capsys.readouterr()
    fitness_summary.summarize(tmp_path)
    report = capsys.readouterr().out
    assert "1/2 seeds" in report and "Incomplete, no decision" in report
    assert "Next vs frozen" in report and "turnedwave_wave_v0" in report
    corrupted = deepcopy(saved)
    corrupted["config"]["source_hashes"] = {}
    s.forward.r.write_atomic(path, corrupted)
    with pytest.raises(ValueError, match="source or design mismatch"):
        s.load(path, "first")
    s.forward.r.write_atomic(path, saved)
    with pytest.raises(ValueError, match="environment or HEAD changed"):
        s.run_stage(tmp_path, "first", Pool(), launch | {"platform": "different"})
    interrupted = False
    rows = s.run_stage(tmp_path, "first", Pool(), launch)
    assert s.complete("first", rows)
    assert list(s.read_stages(tmp_path)) == ["first", "repeat"]
    (tmp_path / "abs.json").touch()
    with pytest.raises(ValueError, match="unexpected stage archives"):
        s.read_stages(tmp_path)
