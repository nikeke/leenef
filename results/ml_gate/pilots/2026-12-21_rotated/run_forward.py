"""Run the conditional forward-selection pilot, saving each complete seed."""

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import platform
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import forward_data as fd
import forward_fit as ff
import marginal_data as md
import run_compose as t
import torch
from scipy.stats import t as student

r, u = t.r, t.u
STAGES = {
    "first": (range(2056, 2120), "fourier"),
    "repeat": (range(2120, 2184), "fourier"),
    "abs": (range(2184, 2248), "abs"),
}
GROUPS = ff.GROUPS
RINGS = ("rings", "visible_rings")
COMPARATORS = ("now", *GROUPS, "flat")
FIT_KEYS = {"first", "second", "alignment", "val_first", "val_second"}
CONFIDENCE = 0.90
WORKERS = 6
THREADS = 1


def config(stage):
    seeds, outer = STAGES[stage]
    source_hashes = t.hashes()
    for path in map(Path, (__file__, fd.__file__, ff.__file__, md.__file__)):
        source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(
        off_protocol=True,
        stage=stage,
        seeds=list(seeds),
        outer=outer,
        train=u.N,
        prefix=ff.PREFIX,
        test=u.TEST,
        calibration=u.CAL,
        families=list(fd.FAMILIES),
        primary=list(fd.PRIMARY),
        transfer=list(fd.TRANSFER),
        visibility=list(fd.LEVELS),
        groups=list(GROUPS),
        comparators=list(COMPARATORS),
        confidence=CONFIDENCE,
        alpha=list(ff.ALPHA),
        outer_alpha=list(ff.OUTER_ALPHA),
        noise_relative_sd=u.p.NOISE,
        threads=THREADS,
        workers=WORKERS,
        device="cpu",
        dtype=str(u.p.DTYPE),
        source_hashes=source_hashes,
    )


def configure():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)


def batch(job):
    return fd.batch(*job)


def seed_blocks(rows, stage):
    seeds, _ = STAGES[stage]
    done = {row["seed"] for row in rows}
    keys = {(row["seed"], row["family"]) for row in rows}
    if (
        any(type(row["seed"]) is not int for row in rows)
        or not done <= set(seeds)
        or len(keys) != len(rows)
        or keys != {(seed, family) for seed in done for family in fd.FAMILIES}
    ):
        raise ValueError("unexpected, incomplete or duplicate seed blocks")
    return done


def hex_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(rows, stage, identity):
    """Require current, complete seed blocks and selections from validation scores."""
    done = seed_blocks(rows, stage)
    for row in rows:
        if row["code_identity"] != identity or row["n"] != u.N:
            raise ValueError("stale or mismatched result")
        if not all(
            finite(row[key]) and row[key] >= 0 for key in ("noise_sd", "batch_fit_seconds")
        ):
            raise ValueError("invalid noise or timing")
        raw, processed = (
            row["dataset_metadata"][key] for key in ("raw_hashes", "processed_hashes")
        )
        if (
            raw.keys() != processed.keys()
            or raw.keys() != set(fd.HASH_KEYS)
            or not all(map(hex_digest, (*raw.values(), *processed.values())))
        ):
            raise ValueError("bad data hashes")
        if not all(hex_digest(row[key]) for key in ("model_hash", "shuffle_hash")) or not all(
            finite(row[key]) for key in ("flat", "shuffle")
        ):
            raise ValueError("bad model hash or reference score")
        fits = row["fits"]
        if fits.keys() != set(GROUPS) or any(
            fit.keys() != FIT_KEYS or not all(map(finite, fit.values())) for fit in fits.values()
        ):
            raise ValueError("bad model result")
        for choice, objective in (("now", "val_first"), ("next", "val_second")):
            if row[choice] != min(GROUPS, key=lambda group: fits[group][objective]):
                raise ValueError(f"{choice} selection disagrees with validation scores")
        shuffle = row["shuffle_val"]
        if (
            shuffle.keys() != set(GROUPS)
            or not all(map(finite, shuffle.values()))
            or row["shuffle_next"] != min(GROUPS, key=shuffle.__getitem__)
        ):
            raise ValueError("bad shuffle validation scores or selection")
    return done


def load(path, stage):
    data = json.loads(path.read_text())
    if any(data["config"].get(key) != value for key, value in config(stage).items()):
        raise ValueError("source or design mismatch")
    validate(data["rows"], stage, r.gate_code_identity())
    return data


def second_score(row, arm):
    if arm == "flat":
        return row["flat"]
    group = row[arm] if arm in ("now", "next") else arm
    return row["fits"][group]["second"]


def paired(rows, comparator):
    primary = set(fd.PRIMARY)
    by_seed = defaultdict(list)
    for row in rows:
        if row["family"] in primary:
            by_seed[row["seed"]].append(second_score(row, "next") - second_score(row, comparator))
    diffs = [mean(by_seed[seed]) for seed in sorted(by_seed)]
    delta = mean(diffs)
    wins = sum(diff > 0 for diff in diffs)
    if len(diffs) == 1:
        return delta, None, None, wins
    critical = student.ppf((1 + CONFIDENCE) / 2, len(diffs) - 1)
    half = critical * stdev(diffs) / math.sqrt(len(diffs))
    return delta, delta - half, delta + half, wins


def passing(stage, rows):
    if seed_blocks(rows, stage) != set(STAGES[stage][0]):
        raise ValueError("decision requires a complete stage")
    return all(paired(rows, arm)[1] > 0 for arm in COMPARATORS)


def complete(stage, rows):
    return len(rows) == len(STAGES[stage][0]) * len(fd.FAMILIES)


def following(stage, stages):
    if seed_blocks(stages[stage], stage) != set(STAGES[stage][0]):
        raise ValueError("decision requires a complete stage")
    if stage == "first":
        return "repeat"
    if stage == "repeat" and passing("first", stages["first"]) and passing(stage, stages[stage]):
        return "abs"
    return None


def read_stages(directory):
    """Read the eligible archive prefix, including the first pending stage."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    paths = {stage: directory / f"{stage}.json" for stage in STAGES}
    stage = "first"
    stages = {}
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


def environment():
    return dict(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        torch=torch.__version__,
        scipy=t.scipy.__version__,
        platform=platform.platform(),
    )


def run_stage(directory, stage, pool, launch):
    path = directory / f"{stage}.json"
    seeds, outer = STAGES[stage]
    identity = r.gate_code_identity()
    settings = dict(**config(stage), **launch)
    if path.exists():
        data = load(path, stage)
        if data["config"] != settings:
            raise ValueError("environment or HEAD changed since launch")
    else:
        data = dict(config=settings, rows=[])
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
        r.write_atomic(path, data)
        print(f"{stage} seed {chunk[0]['seed']} complete, {len(rows)} rows", flush=True)
    saved = load(path, stage)["rows"]
    if not complete(stage, saved):
        raise ValueError("stage ended before all seeds completed")
    return saved


def run(directory, resume):
    if not resume:
        directory.mkdir()
    # Acquire the directory lock before inspecting or writing any stage archives.
    lock = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        read_stages(directory)
        launch = environment()
        with multiprocessing.get_context("spawn").Pool(WORKERS, initializer=configure) as pool:
            stage = "first"
            stages = {}
            while stage:
                rows = run_stage(directory, stage, pool, launch)
                stages[stage] = rows
                passed = passing(stage, rows)
                next_stage = following(stage, stages)
                print(f"{stage} complete, passed={passed}, next={next_stage}", flush=True)
                stage = next_stage
        read_stages(directory)
    finally:
        os.close(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    configure()
    run(args.out, args.resume)
