"""Exercise the decision tree with fake scores and replay an unrelated smoke seed."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_survivors as s
import torch


def rejected(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError("expected rejection")


def branches():
    for stage, (seeds, cores) in s.STAGES.items():
        k = cores[-1]
        rows = [
            dict(
                seed=seed,
                family=family,
                fits={
                    arm: dict(r2=float(arm == f"parts_{k}" and family in s.t.ROTATED))
                    for arm in s.learner.arms(cores)
                },
            )
            for seed in seeds
            for family in s.t.FAMILIES
        ]
        rejected(s.following, stage, rows[:-1])
        assert s.passes(rows, k)
        assert s.following(stage, rows) == {"first": "repeat", "sparse": "confirm"}.get(stage)
        for control in s.comparisons(k):
            for row in rows:
                row["fits"][control]["r2"] = 1.0
            assert not s.passes(rows, k)
            assert s.following(stage, rows) == ("sparse" if stage == "first" else None)
            for row in rows:
                row["fits"][control]["r2"] = 0.0


def smoke():
    identity = s.r.gate_code_identity()
    cores = (17, 4)
    with patch.dict(s.STAGES, sparse=(range(996, 998), cores)), TemporaryDirectory() as temp:
        path = Path(temp) / "sparse.json"
        rows = s.batch((996, identity, cores))
        assert s.validate(rows, "sparse", identity) == {996}
        rejected(s.validate, rows[:-1], "sparse", identity)
        rejected(s.validate, rows + rows, "sparse", identity)
        rejected(s.validate, rows, "sparse", "stale")
        rejected(s.following, "sparse", rows)

        class Pool:
            def imap_unordered(self, worker, jobs):
                self.jobs = jobs
                yield from map(worker, jobs)

        pool = Pool()

        def interrupted(worker, jobs):
            yield rows
            raise InterruptedError

        with patch.object(pool, "imap_unordered", interrupted):
            try:
                s.run_stage(path.parent, "sparse", pool)
            except InterruptedError:
                pass
        assert s.load(path, "sparse")["rows"] == rows
        s.run_stage(path.parent, "sparse", pool)
        assert pool.jobs == [(997, identity, cores)]
        assert s.load(path, "sparse")["rows"][: len(rows)] == rows
        s.run_stage(path.parent, "sparse", pool)
        assert pool.jobs == []


if __name__ == "__main__":
    s.r.configure()
    state = torch.random.get_rng_state()
    branches()
    smoke()
    assert torch.equal(state, torch.random.get_rng_state())
    print("Branching, stale or partial data rejection, interrupted run and resume passed")
