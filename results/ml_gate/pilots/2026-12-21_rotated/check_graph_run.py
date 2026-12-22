"""Check the decision tree, archive and resume path, and one off-panel graph replay."""

import fcntl
import io
import math
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import graph_summary
import run_graph as s
import torch

SEED = 995


def rejected(func, *args, error=ValueError):
    try:
        func(*args)
    except error:
        return
    raise AssertionError(f"expected rejection from {func.__name__}")


def branches():
    for stage, (seeds, strides) in s.STAGES.items():
        arm = f"recursive_{strides[-1]}"
        rows = [
            dict(
                seed=seed,
                family=family,
                fits={
                    a: dict(r2=0.05 if a == arm and family in s.t.ROTATED else 0.0)
                    for a in s.arms(strides)
                },
            )
            for seed in seeds
            for family in s.t.FAMILIES
        ]
        assert s.passes(rows, strides[-1])
        assert s.following(stage, rows) == {"first": "repeat", "sparse": "confirm"}.get(stage)
        rejected(s.following, stage, rows[:-1])
        rejected(s.following, stage, rows[:-1] + rows[:1])
        for families, threshold in ((s.t.ROTATED, 0.0), (s.u.BETWEEN, s.BETWEEN_MARGIN)):
            corrupt = deepcopy(rows)
            for row in corrupt:
                if row["family"] in families:
                    row["fits"][arm]["r2"] = threshold
            assert not s.passes(corrupt, strides[-1])
            assert s.following(stage, corrupt) == ("sparse" if stage == "first" else None)

        # One large win yields a positive mean, but the interval still spans zero.
        for row in rows:
            if row["family"] in s.t.ROTATED and row["seed"] != seeds.start:
                row["fits"][arm]["r2"] = 0.0
        delta, lower, upper, wins = s.paired(rows, s.t.ROTATED, arm, "free")
        assert lower < 0 < delta < upper and wins == 1
        assert not s.passes(rows, strides[-1])

    names = ("a", "b")
    paired_rows = [
        dict(seed=seed, family=family, fits={"left": {"r2": effect}, "right": {"r2": 0.0}})
        for seed, effects in ((0, (0.1, 0.0)), (1, (0.25, 0.15)))
        for family, effect in zip(names, effects, strict=True)
    ]
    mean, low, high, wins = s.paired(paired_rows, names, "left", "right")
    assert math.isclose(mean, 0.125)
    assert math.isclose((high - low) / 2, 6.3137515148 * 0.075, rel_tol=1e-8)
    assert wins == 2


def archive(directory, rows, identity, strides):
    stage = "sparse"
    path = directory / f"{stage}.json"
    assert s.validate(rows, stage, identity) == {SEED}
    rejected(s.validate, rows[:-1], stage, identity)
    rejected(s.validate, rows + rows, stage, identity)
    rejected(s.validate, rows, stage, "stale")
    rejected(s.following, stage, rows)

    corrupt = deepcopy(rows)
    corrupt[0]["fits"]["recursive_2"]["plain_r2"] = math.nan
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    corrupt[0]["fits"]["shallow_2"]["max_depth"] = 2
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    corrupt[0]["dataset_metadata"]["raw_hashes"]["x"] = "g" * 64
    rejected(s.validate, corrupt, stage, identity)
    corrupt = deepcopy(rows)
    del corrupt[0]["fits"]["recursive_6"]
    rejected(s.validate, corrupt, stage, identity)

    class Pool:
        def imap_unordered(self, worker, jobs):
            self.jobs = jobs
            for seed, _, _ in jobs:
                yield [dict(row, seed=seed) for row in rows]

    pool = Pool()

    def interrupted(worker, jobs):
        yield rows
        raise InterruptedError

    with patch.object(pool, "imap_unordered", interrupted):
        rejected(s.run_stage, directory, stage, pool, error=InterruptedError)
    saved = s.load(path, stage)
    assert saved["rows"] == rows
    stale = deepcopy(saved)
    stale["config"]["source_hashes"]["graph.py"] = "0" * 64
    s.r.write_atomic(path, stale)
    rejected(s.load, path, stage)
    s.r.write_atomic(path, saved)
    s.run_stage(directory, stage, pool)
    assert pool.jobs == [(SEED + 1, identity, strides)]
    assert s.load(path, stage)["rows"][: len(rows)] == rows
    s.run_stage(directory, stage, pool)
    assert pool.jobs == []
    assert not path.with_name(f".{path.name}.pending").exists()
    rejected(graph_summary.summarize, directory)
    with patch.object(s.multiprocessing, "get_context") as context:
        rejected(s.run, directory, True)
        context.assert_not_called()
    assert not (directory / "first.json").exists()

    fd = s.os.open(directory, s.os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rejected(s.run, directory, True, error=BlockingIOError)
    finally:
        s.os.close(fd)

    with redirect_stdout(io.StringIO()) as captured:
        graph_summary.report(s.load(path, stage)["rows"], strides)
    report = captured.getvalue()
    assert "recursive_6 vs recursive_2" in report
    assert "recursive_2 vs recursive_2 stripped" in report
    assert "fraction_with_depth_at_least_two" in report and "rotated_pair" in report


def smoke():
    identity = s.r.gate_code_identity()
    strides = (2, 6)
    fit = s.graph.fit

    def compare(x, noisy, initial, seed, fit_strides):
        models = fit(x, noisy, initial, seed, fit_strides)
        test = s.u.inputs(seed, "test", s.u.TEST)[: s.CHUNK + 1]
        for arm in s.FLAT:
            old = s.c.evolve(arm, x, noisy, initial[s.c.ORDER], seed)[0]
            model = models[arm]
            for field in vars(old.bank):
                torch.testing.assert_close(
                    getattr(model.bank, field), getattr(old.bank, field), rtol=0, atol=0
                )
            torch.testing.assert_close(model.predict(test), old.predict(test), rtol=0, atol=0)
        return models

    with patch.object(s.graph, "fit", compare):
        rows = s.batch((SEED, identity, strides))
    same = s.batch((SEED, identity, strides))
    assert [{k: v for k, v in row.items() if k != "batch_fit_seconds"} for row in rows] == [
        {k: v for k, v in row.items() if k != "batch_fit_seconds"} for row in same
    ]
    with (
        patch.dict(s.STAGES, sparse=(range(SEED, SEED + 2), strides)),
        TemporaryDirectory() as temp,
    ):
        archive(Path(temp), rows, identity, strides)


if __name__ == "__main__":
    s.r.configure()
    state = torch.random.get_rng_state()
    branches()
    smoke()
    assert torch.equal(state, torch.random.get_rng_state())
    print(
        "Branching, archive validation, checkpoint replay, locking, deterministic fit and Free parity passed"
    )
