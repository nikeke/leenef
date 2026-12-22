"""Run the conditional marginal-neuron pilot, saving each complete seed."""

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
import time
from pathlib import Path
from statistics import mean, stdev

import addition
import marginal_data as md
import run_compose as t
import torch
from scipy.stats import t as student

g, r, u = t.g, t.r, t.u
STAGES = {
    "first": (range(1864, 1928), False),
    "repeat": (range(1928, 1992), False),
    "gentle": (range(1928, 1992), True),
    "confirm": (range(1992, 2056), True),
}
RINGS = ("rings", "visible_rings")
GROUPS = dict(Shared=t.SHARED, Rotated=t.ROTATED, Between=u.BETWEEN, Aligned=u.ALIGNED)
GROUPS.update({family: (family,) for family in (*u.CONTROLS, *RINGS)})
ROUTES = ("single", "whole", "parts")
HALF_ROUTES = tuple(f"{arm}_half" for arm in ROUTES)
AGE_KEYS = tuple(map(str, addition.AGES))
GATE_AGES = ("4", "12")
CONFIDENCE = 0.90
DATA_HASH_KEYS = {
    "x",
    "y",
    "calibration",
    "test",
    "truth",
    "rotation",
    "hidden_weights",
    "hidden_scales",
    "link_means",
}


def config(stage):
    seeds, gentle = STAGES[stage]
    settings = t.config()
    for key in ("quantile", "prefix", "protected"):
        del settings[key]
    settings.update(
        stage=stage,
        seeds=list(seeds),
        families=list(md.FAMILIES),
        gentle=gentle,
        arms=list(addition.arms(gentle)),
        ages=list(addition.AGES),
        frequency=md.FREQUENCY,
        diagnostics=list(md.DIAGNOSTICS),
        chunk=md.CHUNK,
        confidence=CONFIDENCE,
        gate_ages=list(GATE_AGES),
        gate_families=list(t.ROTATED),
    )
    for path in map(Path, (__file__, addition.__file__, md.__file__)):
        settings["source_hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return settings


def batch(job):
    seed, identity, gentle = job
    x, noisy, base, teacher, rms, calibration = md.prepare(seed)
    start = time.perf_counter()
    models = addition.fit(x, noisy, base, seed, gentle)
    seconds = time.perf_counter() - start
    results, test, truth = md.evaluate(models, x, noisy, teacher)
    return [
        dict(
            code_identity=identity,
            seed=seed,
            n=u.N,
            family=family,
            noise_sd=float(u.p.NOISE * rms[j]),
            batch_fit_seconds=seconds,
            dataset_metadata=md.metadata(x, noisy, teacher, calibration, test, truth, j),
            **result,
        )
        for j, (family, result) in enumerate(zip(md.FAMILIES, results, strict=True))
    ]


def seed_blocks(rows, stage):
    seeds, _ = STAGES[stage]
    done = {row["seed"] for row in rows}
    keys = {(row["seed"], row["family"]) for row in rows}
    if (
        any(type(row["seed"]) is not int for row in rows)
        or not done <= set(seeds)
        or len(keys) != len(rows)
        or keys != {(seed, family) for seed in done for family in md.FAMILIES}
    ):
        raise ValueError("unexpected, incomplete or duplicate seed blocks")
    return done


def hex_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(rows, stage, identity):
    """Require complete seed blocks with current identity and valid per-model records."""
    done = seed_blocks(rows, stage)
    expected = set(addition.arms(STAGES[stage][1]))
    diagnostics = set(md.DIAGNOSTICS)
    for row in rows:
        if row["code_identity"] != identity or row["n"] != u.N:
            raise ValueError("stale or mismatched result")
        if not all(
            finite(row[key]) and row[key] >= 0 for key in ("noise_sd", "batch_fit_seconds")
        ):
            raise ValueError("invalid noise or timing")
        expected_diagnostics = diagnostics if row["family"] in RINGS else set()
        if diagnostics & row.keys() != expected_diagnostics or not all(
            finite(row[key]) for key in expected_diagnostics
        ):
            raise ValueError("invalid ring diagnostics")
        raw, processed = (
            row["dataset_metadata"][key] for key in ("raw_hashes", "processed_hashes")
        )
        expected_hashes = (
            DATA_HASH_KEYS | {"shell_means"} if row["family"] in RINGS else DATA_HASH_KEYS
        )
        if (
            raw.keys() != processed.keys()
            or not expected_hashes <= raw.keys()
            or not all(map(hex_digest, (*raw.values(), *processed.values())))
        ):
            raise ValueError("bad data hashes")
        if row["fits"].keys() != set(AGE_KEYS):
            raise ValueError("unexpected ages")
        for fits in row["fits"].values():
            if fits.keys() != expected:
                raise ValueError("unexpected arms")
            for arm, fit in fits.items():
                slot = fit["slot"]
                if not (
                    type(slot) is int
                    and (slot == -1 if arm == "base" else 0 <= slot < g.WIDTH)
                    and hex_digest(fit["model_hash"])
                    and all(finite(fit[key]) for key in ("r2", "train_objective"))
                ):
                    raise ValueError("bad model result")
    return done


def load(path, stage):
    data = json.loads(path.read_text())
    if any(data["config"].get(key) != value for key, value in config(stage).items()):
        raise ValueError("source or design mismatch")
    validate(data["rows"], stage, r.gate_code_identity())
    return data


def comparators(route):
    shape, _, amplitude = route.partition("_")
    suffix = f"_{amplitude}" if amplitude else ""
    return ("raw",) if shape == "single" else ("raw", f"null_{shape}{suffix}")


def paired(rows, left, right):
    by_seed = {}
    for row in rows:
        if row["family"] in t.ROTATED:
            for age in GATE_AGES:
                fits = row["fits"][age]
                by_seed.setdefault(row["seed"], []).append(fits[left]["r2"] - fits[right]["r2"])
    diffs = [mean(by_seed[seed]) for seed in sorted(by_seed)]
    m = mean(diffs)
    wins = sum(d > 0 for d in diffs)
    if len(diffs) == 1:
        return m, None, None, wins
    half = student.ppf((1 + CONFIDENCE) / 2, len(diffs) - 1) * stdev(diffs) / math.sqrt(len(diffs))
    return m, m - half, m + half, wins


def passing(stage, rows):
    seeds, gentle = STAGES[stage]
    if seed_blocks(rows, stage) != set(seeds):
        raise ValueError("decision requires a complete stage")
    routes = HALF_ROUTES if gentle else ROUTES
    return tuple(
        route
        for route in routes
        if all(paired(rows, route, control)[1] > 0 for control in comparators(route))
    )


def following(stage, rows):
    passed = passing(stage, rows)
    if stage == "first":
        return "repeat" if passed else "gentle"
    if stage == "gentle" and passed:
        return "confirm"
    return None


def confirmed(stage_passes):
    return tuple(
        route
        for first, second, routes in (
            ("first", "repeat", ROUTES),
            ("gentle", "confirm", HALF_ROUTES),
        )
        for route in routes
        if route in stage_passes.get(first, ()) and route in stage_passes.get(second, ())
    )


def complete(stage, rows):
    return len(rows) == len(STAGES[stage][0]) * len(md.FAMILIES)


def archives(directory):
    paths = {stage: directory / f"{stage}.json" for stage in STAGES}
    return {stage: path for stage, path in paths.items() if path.exists()}


def reject_extra(paths, eligible):
    extra = [stage for stage in paths if stage not in eligible]
    if extra:
        raise ValueError(f"unexpected stage archives {extra}")


def read_stages(directory):
    """Read the eligible prefix of the protocol, including the first pending stage."""
    stage = "first"
    stages = {}
    paths = archives(directory)
    while stage:
        rows = load(paths[stage], stage)["rows"] if stage in paths else []
        stages[stage] = rows
        if not complete(stage, rows):
            break
        stage = following(stage, rows)
    reject_extra(paths, stages)
    return stages


def run_stage(directory, stage, pool):
    path = directory / f"{stage}.json"
    seeds, gentle = STAGES[stage]
    identity = r.gate_code_identity()
    settings = dict(
        **config(stage),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        torch=torch.__version__,
        scipy=t.scipy.__version__,
        platform=platform.platform(),
    )
    if path.exists():
        data = load(path, stage)
        if data["config"] != settings:
            raise ValueError("environment or HEAD changed since launch")
    else:
        data = dict(config=settings, rows=[])
    rows = data["rows"]
    pending = set(seeds) - {row["seed"] for row in rows}
    jobs = [(seed, identity, gentle) for seed in seeds if seed in pending]
    print(f"{stage} gentle={gentle} pending={len(jobs)}", flush=True)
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
    next_stage = following(stage, saved)
    print(f"{stage} complete, next={next_stage}", flush=True)
    return next_stage


def run(directory, resume):
    directory.mkdir(exist_ok=resume)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            read_stages(directory)
        with multiprocessing.get_context("spawn").Pool(r.WORKERS, initializer=r.configure) as pool:
            stage = "first"
            visited = []
            while stage:
                visited.append(stage)
                stage = run_stage(directory, stage, pool)
            reject_extra(archives(directory), visited)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    r.configure()
    run(args.out, args.resume)
