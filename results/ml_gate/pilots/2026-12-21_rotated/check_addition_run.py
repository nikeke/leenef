"""Check the addition decision tree, archive integrity, and off-panel replay."""

import fcntl
import io
import math
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import addition_summary
import run_addition as s
import torch

SEED = 995


def rejected(func, *args, error=ValueError):
    try:
        func(*args)
    except error:
        return
    raise AssertionError(f"expected rejection from {func.__name__}")


def panel(stage, **effects):
    seeds, gentle = s.STAGES[stage]
    return [
        dict(
            seed=seed,
            family=family,
            fits={
                age: {
                    arm: dict(r2=effects.get(arm, 0) if family in s.t.ROTATED else 0)
                    for arm in s.addition.arms(gentle)
                }
                for age in s.AGE_KEYS
            },
        )
        for seed in seeds
        for family in s.md.FAMILIES
    ]


def branches():
    first = panel("first", single=0.05, whole=0.06, null_whole=0.07)
    repeat = panel("repeat", whole=0.05, parts=0.06)
    gentle = panel("gentle", whole=0.07, single_half=0.04, parts_half=0.05, null_parts_half=0.06)
    confirm = panel("confirm", single_half=0.02, parts_half=0.08)
    assert s.passing("first", first) == ("single",)
    assert s.passing("repeat", repeat) == ("whole", "parts")
    assert s.passing("gentle", gentle) == ("single_half",)
    assert s.passing("confirm", confirm) == ("single_half", "parts_half")
    assert s.following("first", first) == "repeat"
    assert s.following("first", panel("first")) == "gentle"
    assert s.following("repeat", repeat) is None
    assert s.following("gentle", gentle) == "confirm"
    assert s.following("gentle", panel("gentle", single=0.1)) is None
    assert s.following("confirm", confirm) is None
    assert s.confirmed({"first": ("single",), "repeat": ("whole", "parts")}) == ()
    assert s.confirmed({"gentle": ("single_half",), "confirm": ("single_half", "parts_half")}) == (
        "single_half",
    )

    # A point estimate can be positive without a positive lower endpoint.
    sparse = panel("first")
    row = next(row for row in sparse if row["family"] in s.t.ROTATED)
    row["fits"]["12"]["single"]["r2"] = 0.25
    delta, low, high, wins = s.paired(sparse, "single", "raw")
    assert low < 0 < delta < high and wins == 1
    assert s.passing("first", sparse) == ()
    rejected(s.following, "first", first[:-1])
    rejected(s.following, "first", first[:-1] + first[:1])

    # Eight equally weighted entries per seed, excluding age zero and all other families.
    rows = [
        dict(
            seed=seed,
            family=family,
            fits={
                "0": {"raw": {"r2": 0.0}, "single": {"r2": 0.9}},
                "4": {"raw": {"r2": 0.0}, "single": {"r2": first_effect + offset}},
                "12": {"raw": {"r2": 0.0}, "single": {"r2": second_effect + offset}},
            },
        )
        for seed, first_effect, second_effect in ((0, 0.0, 0.1), (1, 0.1, 0.3))
        for family, offset in zip(s.t.ROTATED, (-0.06, -0.02, 0.02, 0.06), strict=True)
    ]
    delta, low, high, wins = s.paired(rows, "single", "raw")
    assert math.isclose(delta, 0.125)
    assert math.isclose((high - low) / 2, 6.3137515148 * 0.075, rel_tol=1e-8)
    assert wins == 2


def validate(rows, identity):
    stage = "first"
    assert s.validate(rows, stage, identity) == {SEED}
    rejected(s.validate, rows[:-1], stage, identity)
    rejected(s.validate, rows + rows, stage, identity)
    rejected(s.validate, rows, stage, "stale")
    rejected(s.validate, [dict(row, seed=SEED + 4) for row in rows], stage, identity)
    rejected(s.following, stage, rows)
    corrupt = deepcopy(rows)
    del corrupt[0]["fits"]["4"]
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    del corrupt[0]["fits"]["4"]["null_whole"]
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    corrupt[0]["fits"]["4"]["base"]["slot"] = 0
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    corrupt[0]["fits"]["12"]["raw"]["slot"] = s.g.WIDTH
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    corrupt[0]["fits"]["0"]["whole"]["r2"] = math.nan
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    corrupt[0]["fits"]["0"]["whole"]["model_hash"] = ""
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    corrupt[0]["dataset_metadata"]["raw_hashes"]["x"] = "x" * 64
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    del corrupt[-1]["index_r2"]
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    corrupt[0]["oracle_r2"] = 1.0
    rejected(s.validate, corrupt, stage, identity)


def archive(directory, rows, identity):
    stage = "first"
    path = directory / f"{stage}.json"

    class Pool:
        def imap_unordered(self, worker, jobs):
            self.jobs = jobs
            for seed, _, _ in jobs:
                yield [dict(row, seed=seed) for row in rows]

    def interrupted(worker, jobs):
        yield rows
        raise InterruptedError

    pool = Pool()
    with patch.object(pool, "imap_unordered", interrupted):
        rejected(s.run_stage, directory, stage, pool, error=InterruptedError)
    saved = s.load(path, stage)
    assert saved["rows"] == rows
    with redirect_stdout(io.StringIO()) as captured:
        addition_summary.summarize(directory)
    report = captured.getvalue()
    assert "1/2 seeds" in report and "Incomplete, no decision" in report
    assert "whole vs null_whole" in report and "unavailable wins" in report
    assert all(key in report for key in s.md.DIAGNOSTICS)
    assert "visible_rings" in report and report.count("rotated_pair") == 2

    stale = deepcopy(saved)
    stale["config"]["source_hashes"]["addition.py"] = "0" * 64
    s.r.write_atomic(path, stale)
    rejected(s.load, path, stage)
    stale = deepcopy(saved)
    stale["config"]["platform"] = "changed"
    s.r.write_atomic(path, stale)
    rejected(s.run_stage, directory, stage, pool)
    s.r.write_atomic(path, saved)
    assert s.run_stage(directory, stage, pool) in ("gentle", "repeat")
    assert pool.jobs == [(SEED + 1, identity, False)]
    assert s.load(path, stage)["rows"][: len(rows)] == rows
    next_stage = s.run_stage(directory, stage, pool)
    assert pool.jobs == []
    assert not path.with_name(f".{path.name}.pending").exists()
    assert list(s.read_stages(directory)) == [stage, next_stage]

    unexpected = "gentle" if next_stage == "repeat" else "repeat"
    (directory / f"{unexpected}.json").touch()
    rejected(addition_summary.summarize, directory)
    with patch.object(s.multiprocessing, "get_context") as context:
        rejected(s.run, directory, True)
        context.assert_not_called()

    fd = s.os.open(directory, s.os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rejected(s.run, directory, True, error=BlockingIOError)
    finally:
        s.os.close(fd)


def smoke():
    identity = s.r.gate_code_identity()
    rows = s.batch((SEED, identity, False))
    gentle = s.batch((SEED, identity, True))
    expected = set(s.addition.arms(False))
    for plain, mixed in zip(rows, gentle, strict=True):
        assert plain.keys() == mixed.keys()
        for key in plain.keys() - {"fits", "batch_fit_seconds"}:
            assert plain[key] == mixed[key]
        for age in s.AGE_KEYS:
            assert plain["fits"][age] == {
                key: value for key, value in mixed["fits"][age].items() if key in expected
            }
    with (
        patch.dict(
            s.STAGES, first=(range(SEED, SEED + 2), False), gentle=(range(SEED, SEED + 2), True)
        ),
        TemporaryDirectory() as temp,
    ):
        validate(rows, identity)
        assert s.validate(gentle, "gentle", identity) == {SEED}
        archive(Path(temp), rows, identity)


if __name__ == "__main__":
    s.r.configure()
    state = torch.random.get_rng_state()
    branches()
    smoke()
    assert torch.equal(state, torch.random.get_rng_state())
    print(
        "Branch decisions, paired intervals, archive validation, resume, locking and replay passed"
    )
