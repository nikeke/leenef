"""Check forward-selection decisions, complete seed archives, and resume protection."""

import fcntl
import math
from copy import deepcopy

import forward_summary
import pytest
import run_forward as s

TEST_SEED = 996
IDENTITY = "a" * 40
HASH = "a" * 64


def block(seed):
    hashes = dict.fromkeys(s.fd.HASH_KEYS, HASH)
    rows = []
    for j, family in enumerate(s.fd.FAMILIES):
        winner = j % len(s.GROUPS)
        runner_up = (j + 1) % len(s.GROUPS)
        rows.append(
            dict(
                code_identity=IDENTITY,
                seed=seed,
                family=family,
                n=s.u.N,
                noise_sd=0.05,
                batch_fit_seconds=1.0,
                dataset_metadata=dict(raw_hashes=hashes.copy(), processed_hashes=hashes.copy()),
                model_hash=HASH,
                now=s.GROUPS[runner_up],
                next=s.GROUPS[winner],
                flat=0.3 if family in s.fd.PRIMARY else 1.0,
                shuffle=0.0,
                shuffle_hash=HASH,
                shuffle_next=s.GROUPS[0],
                shuffle_val=dict.fromkeys(s.GROUPS, 1.0),
                fits={
                    group: dict(
                        first=0.2,
                        second=0.8 if i == winner else 0.0,
                        alignment=0.4,
                        val_first=float(i != runner_up),
                        val_second=float(i != winner),
                    )
                    for i, group in enumerate(s.GROUPS)
                },
            )
        )
    return rows


@pytest.fixture
def protocol(monkeypatch):
    stages = {
        stage: (range(TEST_SEED + 2 * i, TEST_SEED + 2 * i + 2), outer)
        for i, (stage, (_, outer)) in enumerate(s.STAGES.items())
    }
    monkeypatch.setattr(s, "STAGES", stages)
    monkeypatch.setattr(s.r, "gate_code_identity", lambda: IDENTITY)
    return stages


def panel(stage):
    return [row for seed in s.STAGES[stage][0] for row in block(seed)]


def test_verdict_seeds():
    assert s.STAGES == {
        "first": (range(2056, 2120), "fourier"),
        "repeat": (range(2120, 2184), "fourier"),
        "abs": (range(2184, 2248), "abs"),
    }


@pytest.mark.parametrize("arm", s.COMPARATORS)
def test_every_comparator_can_veto(protocol, arm):
    rows = panel("first")
    assert s.passing("first", rows)
    for row in rows:
        if arm == "now":
            row["now"] = row["next"]
        elif arm == "flat":
            row["flat"] = s.second_score(row, "next")
        else:
            row["fits"][arm]["second"] = s.second_score(row, "next")
    assert not s.passing("first", rows)
    assert s.following("first", {"first": rows}) == "repeat"


def test_paired_uses_seed_means_and_primary_families(protocol):
    rows = panel("first")
    for row in rows:
        row["flat"] = {TEST_SEED: 0.7, TEST_SEED + 1: 0.6}[row["seed"]]
        if row["family"] not in s.fd.PRIMARY:
            row["flat"] = 100.0
    delta, low, high, wins = s.paired(rows, "flat")
    assert delta == pytest.approx(0.15)
    assert (high - low) / 2 == pytest.approx(6.3137515148 * 0.05)
    assert low < 0 < high
    assert wins == 2
    assert not s.passing("first", rows)
    assert s.paired(rows[: len(s.fd.FAMILIES)], "flat")[1:3] == (None, None)


def test_protocol_branches(protocol):
    first, repeat, absolute = (panel(stage) for stage in protocol)
    stages = dict(first=first, repeat=repeat, abs=absolute)
    assert s.following("first", stages) == "repeat"
    assert s.following("repeat", stages) == "abs"
    assert s.following("abs", stages) is None
    for stage in ("first", "repeat"):
        failed = panel(stage)
        for row in failed:
            row["flat"] = 1.0
        assert s.following("repeat", dict(stages, **{stage: failed})) is None
    with pytest.raises(ValueError, match="complete stage"):
        s.following("repeat", dict(stages, repeat=repeat[: len(s.fd.FAMILIES)]))
    with pytest.raises(ValueError, match="duplicate seed blocks"):
        s.following("first", dict(stages, first=first[:-1] + first[:1]))


def test_validating_seed_blocks(protocol):
    rows = block(TEST_SEED)
    assert s.validate(rows, "first", IDENTITY) == {TEST_SEED}
    for invalid in (rows[:-1], rows + rows, block(TEST_SEED + 2)):
        with pytest.raises(ValueError, match="seed blocks"):
            s.validate(invalid, "first", IDENTITY)
    with pytest.raises(ValueError, match="seed blocks"):
        s.validate([dict(row, seed=float(TEST_SEED)) for row in rows], "first", IDENTITY)
    with pytest.raises(ValueError, match="stale"):
        s.validate(rows, "first", "b" * 40)


def test_validating_hashes_and_selections(protocol):
    rows = block(TEST_SEED)
    first = rows[0]
    for fields in (
        dict(noise_sd=-1.0),
        dict(flat=math.nan),
        dict(model_hash=""),
        dict(next=first["now"]),
        dict(shuffle_hash="x" * 64),
        dict(shuffle_next=s.GROUPS[1]),
        dict(shuffle_val=dict(first["shuffle_val"], linear=math.inf)),
    ):
        with pytest.raises(ValueError):
            s.validate([dict(first, **fields), *rows[1:]], "first", IDENTITY)
    for key in s.FIT_KEYS:
        corrupt = deepcopy(rows)
        corrupt[0]["fits"][s.GROUPS[0]][key] = math.nan
        with pytest.raises(ValueError, match="model result"):
            s.validate(corrupt, "first", IDENTITY)
    corrupt = deepcopy(rows)
    del corrupt[0]["dataset_metadata"]["processed_hashes"]["x"]
    with pytest.raises(ValueError, match="data hashes"):
        s.validate(corrupt, "first", IDENTITY)


class Pool:
    def imap_unordered(self, worker, jobs):
        assert worker is s.batch
        self.jobs = jobs
        for seed, _, _ in reversed(jobs):
            yield block(seed)


def test_interruption_and_resume(protocol, tmp_path, monkeypatch, capsys):
    path = tmp_path / "first.json"
    rows = block(TEST_SEED)
    pool = Pool()
    launch = s.environment()

    def interrupted(worker, jobs):
        yield rows
        raise InterruptedError

    with monkeypatch.context() as temporary:
        temporary.setattr(pool, "imap_unordered", interrupted)
        with pytest.raises(InterruptedError):
            s.run_stage(tmp_path, "first", pool, launch)
    saved = s.load(path, "first")
    assert saved["rows"] == rows
    capsys.readouterr()
    forward_summary.summarize(tmp_path)
    report = capsys.readouterr().out
    assert "1/2 seeds" in report and "Incomplete, no decision" in report
    assert "Next vs whole" in report and "unavailable wins" in report
    assert all(name in report for name in ("Primary", "Primary v03", "Transfer", *s.RINGS))
    assert "Now first" in report and "Next first" in report and "Shuffle" in report

    stale = deepcopy(saved)
    stale["config"]["source_hashes"]["forward_fit.py"] = "0" * 64
    s.r.write_atomic(path, stale)
    with pytest.raises(ValueError, match="source or design mismatch"):
        s.load(path, "first")
    stale = deepcopy(saved)
    stale["config"]["platform"] = "changed"
    s.r.write_atomic(path, stale)
    with pytest.raises(ValueError, match="environment or HEAD changed"):
        s.run_stage(tmp_path, "first", pool, launch)
    s.r.write_atomic(path, saved)
    assert s.run_stage(tmp_path, "first", pool, launch) == panel("first")
    assert pool.jobs == [(TEST_SEED + 1, IDENTITY, "fourier")]
    assert s.run_stage(tmp_path, "first", pool, launch) == panel("first")
    assert pool.jobs == []
    assert not path.with_name(f".{path.name}.pending").exists()
    assert list(s.read_stages(tmp_path)) == ["first", "repeat"]


def test_fresh_paths_locking_and_ineligible_archive(protocol, tmp_path):
    with pytest.raises(FileExistsError):
        s.run(tmp_path, resume=False)
    with pytest.raises(FileNotFoundError):
        s.run(tmp_path / "missing", resume=True)
    lock = s.os.open(tmp_path, s.os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            s.run(tmp_path, resume=True)
    finally:
        s.os.close(lock)
    (tmp_path / "abs.json").touch()
    for action, args in (
        (s.run, (tmp_path, True)),
        (forward_summary.summarize, (tmp_path,)),
    ):
        with pytest.raises(ValueError, match="unexpected stage archives"):
            action(*args)
