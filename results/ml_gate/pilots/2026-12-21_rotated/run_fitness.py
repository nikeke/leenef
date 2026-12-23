"""Run the conditional mutation-fitness pilot, committing one complete seed at a time."""

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import fitness as f
import run_forward as forward

from benchmarks.sl_clean.sl_repro import REPO_ROOT

STAGES = {
    "first": (range(2248, 2312), "fourier"),
    "repeat": (range(2312, 2376), "fourier"),
    "abs": (range(2376, 2440), "abs"),
}
COMPARATORS = ("now", "frozen", "flat")
CONFIDENCE = 0.90
FAMILIES = f.fd.TRANSFER
MSE_KEYS = ("rank_first", "rank_second", "val_first", "val_second")
SCORE_KEYS = ("first", "second", "alignment")
FIT_KEYS = {*MSE_KEYS, *SCORE_KEYS, "model_hash"}


def source_hashes():
    pilot_paths = map(
        Path,
        (__file__, f.__file__, f.fd.__file__, f.ff.__file__, f.fd.md.__file__, forward.__file__),
    )
    paths = (
        *pilot_paths,
        REPO_ROOT / "benchmarks/__init__.py",
        REPO_ROOT / "benchmarks/sl_clean/__init__.py",
        REPO_ROOT / "benchmarks/sl_clean/sl_repro.py",
        *(REPO_ROOT / "benchmarks/ml_gate").glob("*.py"),
        *(REPO_ROOT / "src/leenef").glob("*.py"),
    )
    return forward.t.hashes() | {
        str(path.resolve().relative_to(REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def config(stage):
    seeds, outer = STAGES[stage]
    return dict(
        off_protocol=True,
        stage=stage,
        seeds=list(seeds),
        outer=outer,
        fit=f.FIT,
        mutation_ranking=f.RANK_END - f.FIT,
        final_validation=f.fd.u.N - f.RANK_END,
        test=f.fd.u.TEST,
        calibration=f.fd.u.CAL,
        families=list(FAMILIES),
        menus={arm: list(menu) for arm, menu in f.MENUS.items()},
        rounds=f.ROUNDS,
        offspring=f.SLOTS,
        step=f.STEP,
        refresh_every=f.RESTART,
        comparators=list(COMPARATORS),
        confidence=CONFIDENCE,
        alpha=list(f.ff.ALPHA),
        outer_alpha=list(f.ff.OUTER_ALPHA),
        noise_relative_sd=f.fd.u.p.NOISE,
        threads=forward.THREADS,
        workers=forward.WORKERS,
        device="cpu",
        dtype=str(f.fd.u.p.DTYPE),
        source_hashes=source_hashes(),
    )


def seed_blocks(rows, stage):
    done = {row["seed"] for row in rows}
    keys = {(row["seed"], row["family"]) for row in rows}
    if (
        any(type(row["seed"]) is not int for row in rows)
        or not done <= set(STAGES[stage][0])
        or len(keys) != len(rows)
        or keys != {(seed, family) for seed in done for family in FAMILIES}
    ):
        raise ValueError("unexpected, incomplete or duplicate seed blocks")
    return done


def nonnegative(value):
    return forward.finite(value) and value >= 0


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-14)


def validate_history(row, arm, kind, name):
    rounds = row["history"][name]
    if len(rounds) != f.ROUNDS:
        raise ValueError("bad mutation round count")
    fits = row["fits"]
    metric = "rank_first" if arm == "now" else "rank_second"
    objective, first = fits[kind][metric], fits[kind]["rank_first"]
    for round_ in rounds:
        objectives, immediate, winner = (round_[key] for key in ("objective", "first", "winner"))
        if (
            len(objectives) != f.SLOTS + 1
            or len(immediate) != f.SLOTS + 1
            or not all(map(nonnegative, (*objectives, *immediate)))
            or not close(objectives[0], objective)
            or not close(immediate[0], first)
            or (arm == "now" and objectives != immediate)
            or type(winner) is not int
            or winner != min(range(f.SLOTS + 1), key=objectives.__getitem__)
        ):
            raise ValueError("bad mutation scores or winner")
        objective, first = objectives[winner], immediate[winner]
    if not (close(fits[name][metric], objective) and close(fits[name]["rank_first"], first)):
        raise ValueError("final predictor disagrees with mutation history")


def validate(rows, stage, identity):
    """Check reproducibility fields, seed completeness and both selection steps."""
    done = seed_blocks(rows, stage)
    for row in rows:
        if row["code_identity"] != identity or row["n"] != f.fd.u.N:
            raise ValueError("stale or mismatched result")
        if not all(nonnegative(row[key]) for key in ("noise_sd", "batch_fit_seconds")):
            raise ValueError("invalid noise or timing")
        raw, processed = (
            row["dataset_metadata"][key] for key in ("raw_hashes", "processed_hashes")
        )
        if (
            raw.keys() != processed.keys()
            or raw.keys() != f.fd.HASH_KEYS
            or not all(map(forward.hex_digest, (*raw.values(), *processed.values())))
        ):
            raise ValueError("bad data hashes")
        fits = row["fits"]
        if fits.keys() != set(f.NAMES) or any(
            fit.keys() != FIT_KEYS
            or not all(nonnegative(fit[key]) for key in MSE_KEYS)
            or not all(forward.finite(fit[key]) for key in SCORE_KEYS)
            or not 0 <= fit["alignment"] <= 1 + 1e-12
            or not forward.hex_digest(fit["model_hash"])
            for fit in fits.values()
        ):
            raise ValueError("bad model result")
        flat = fits["flat"]
        if any(
            flat[a] != flat[b]
            for a, b in (
                ("rank_first", "rank_second"),
                ("val_first", "val_second"),
                ("first", "second"),
            )
        ):
            raise ValueError("bad flat result")
        choices = {
            arm: min(menu, key=lambda name: fits[name]["val_second"])
            for arm, menu in f.MENUS.items()
        }
        if row["choices"] != choices:
            raise ValueError("bad final validation choice")
        if row["history"].keys() != set(f.NAMES) - set(f.FIXED):
            raise ValueError("bad mutation paths")
        for arm, names in f.EVOLVED.items():
            for kind, name in zip(f.KINDS, names, strict=True):
                validate_history(row, arm, kind, name)
        if any(
            row["history"][now][0]["first"] != row["history"][nxt][0]["first"]
            for now, nxt in zip(f.EVOLVED["now"], f.EVOLVED["next"], strict=True)
        ):
            raise ValueError("arms did not start from identical proposals")
    return done


def load(path, stage):
    data = json.loads(path.read_text())
    if any(data["config"].get(key) != value for key, value in config(stage).items()):
        raise ValueError("source or design mismatch")
    validate(data["rows"], stage, forward.r.gate_code_identity())
    return data


def selected(row, arm):
    return row["fits"]["flat" if arm == "flat" else row["choices"][arm]]


def paired(rows, comparator):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(
            selected(row, "next")["second"] - selected(row, comparator)["second"]
        )
    diffs = [mean(by_seed[seed]) for seed in sorted(by_seed)]
    delta = mean(diffs)
    wins = sum(diff > 0 for diff in diffs)
    if len(diffs) == 1:
        return delta, None, None, wins
    critical = forward.student.ppf((1 + CONFIDENCE) / 2, len(diffs) - 1)
    half = critical * stdev(diffs) / math.sqrt(len(diffs))
    return delta, delta - half, delta + half, wins


def complete(stage, rows):
    return len(rows) == len(STAGES[stage][0]) * len(FAMILIES)


def passing(stage, rows):
    if seed_blocks(rows, stage) != set(STAGES[stage][0]):
        raise ValueError("decision requires a complete stage")
    return all(paired(rows, arm)[1] > 0 for arm in COMPARATORS)


def following(stage, stages):
    if seed_blocks(stages[stage], stage) != set(STAGES[stage][0]):
        raise ValueError("decision requires a complete stage")
    if stage == "first":
        return "repeat"
    if stage == "repeat" and passing("first", stages["first"]) and passing(stage, stages[stage]):
        return "abs"
    return None


def read_stages(directory):
    """Read eligible archives in order, including the first pending stage."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    paths = {stage: directory / f"{stage}.json" for stage in STAGES}
    stages = {}
    stage = "first"
    while stage:
        path = paths[stage]
        rows = load(path, stage)["rows"] if path.exists() else []
        stages[stage] = rows
        if not complete(stage, rows):
            break
        stage = following(stage, stages)
    extra = [stage for stage, path in paths.items() if stage not in stages and path.exists()]
    if extra:
        raise ValueError(f"unexpected stage archives {extra}")
    return stages


def batch(job):
    return f.batch(*job)


def run_stage(directory, stage, pool, launch):
    path = directory / f"{stage}.json"
    seeds, outer = STAGES[stage]
    identity = forward.r.gate_code_identity()
    settings = config(stage) | launch
    data = load(path, stage) if path.exists() else dict(config=settings, rows=[])
    if data["config"] != settings:
        raise ValueError("environment or HEAD changed since launch")
    rows = data["rows"]
    pending = set(seeds) - {row["seed"] for row in rows}
    jobs = [(seed, identity, outer) for seed in seeds if seed in pending]
    print(f"{stage} outer={outer} pending={len(jobs)}", flush=True)
    for chunk in pool.imap_unordered(batch, jobs):
        completed = validate(chunk, stage, identity)
        if len(completed) != 1 or not completed <= pending:
            raise ValueError("unexpected worker result")
        pending.difference_update(completed)
        rows.extend(chunk)
        rows.sort(key=lambda row: row["seed"])
        forward.r.write_atomic(path, data)
        print(f"{stage} seed {chunk[0]['seed']} complete, {len(rows)} rows", flush=True)
    saved = load(path, stage)["rows"]
    if not complete(stage, saved):
        raise ValueError("stage ended before all seeds completed")
    return saved


def run(directory, resume):
    if not resume:
        directory.mkdir()
    lock = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        read_stages(directory)
        launch = forward.environment()
        with multiprocessing.get_context("spawn").Pool(
            forward.WORKERS, initializer=forward.configure
        ) as pool:
            stages = {}
            stage = "first"
            while stage:
                rows = run_stage(directory, stage, pool, launch)
                stages[stage] = rows
                next_stage = following(stage, stages)
                print(
                    f"{stage} complete, passed={passing(stage, rows)}, next={next_stage}",
                    flush=True,
                )
                stage = next_stage
        read_stages(directory)
    finally:
        os.close(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    forward.configure()
    run(args.out, args.resume)
