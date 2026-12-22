"""Run the conditional recursive turnover pilot, checkpointing each complete seed."""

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

import graph
import run_compose as t
import torch
from scipy.stats import t as student

c, g, r, u = t.c, t.g, t.r, t.u
STAGES = {
    "first": (range(1672, 1736), (2,)),
    "repeat": (range(1736, 1800), (2,)),
    "sparse": (range(1736, 1800), (2, 6)),
    "confirm": (range(1800, 1864), (6,)),
}
GROUPS = dict(Shared=t.SHARED, Rotated=t.ROTATED, Between=u.BETWEEN, Aligned=u.ALIGNED)
FLAT = ("initial", "free")
COUNTS = ("routed", "depth_two", "max_depth", "protected_parents")
CONFIDENCE = 0.90
BETWEEN_MARGIN = -0.01
CHUNK = 4000


def arms(strides):
    return (*FLAT, *(f"{arm}_{s}" for s in strides for arm in ("shallow", "recursive")))


def config(stage):
    seeds, strides = STAGES[stage]
    settings = t.config()
    for key in ("quantile", "prefix", "protected"):
        del settings[key]
    settings.update(
        stage=stage,
        seeds=list(seeds),
        strides=list(strides),
        arms=list(arms(strides)),
        route_start_round=2,
        chunk=CHUNK,
        confidence=CONFIDENCE,
        between_margin=BETWEEN_MARGIN,
    )
    for path in map(Path, (__file__, graph.__file__)):
        settings["source_hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return settings


def assess(models, test, truth):
    records = [{} for _ in t.FAMILIES]
    total = (truth - truth.mean(0)).square().sum(0)

    def scores(predict):
        pred = torch.cat([predict(chunk) for chunk in test.split(CHUNK)], 1).T
        return 1 - (pred - truth).square().sum(0) / total

    for arm, model in models.items():
        bank = model.bank
        full = scores(model.predict)
        plain = full if arm in FLAT else scores(model.plain_predict)
        routed = model.parent >= 0
        mask = torch.nn.functional.one_hot(model.parent.clamp_min(0), g.WIDTH)
        parent_count = (mask.bool() & routed[:, :, None]).any(1).sum(1)
        for j, record in enumerate(records):
            fields = (
                bank.units[j],
                bank.center[j],
                bank.scale[j],
                bank.readout[j],
                model.bias[j],
                model.parent[j],
                model.depth[j],
                model.angle[j],
            )
            record[arm] = dict(
                r2=float(full[j]),
                plain_r2=float(plain[j]),
                train_objective=float(bank.objective[j]),
                model_hash=u.p.digest(torch.cat([item.flatten() for item in fields])),
                routed=int(routed[j].sum()),
                depth_two=int((model.depth[j] >= 2).sum()),
                max_depth=int(model.depth[j].max()),
                protected_parents=int(parent_count[j]),
            )
    return records


def batch(job):
    seed, identity, strides = job
    x, noise, _ = u.p.streams(seed, 3, u.N)
    pop = u.neurons.Population(seed)
    parameters = pop.parameters()
    calibration = u.inputs(seed, "calibration", u.CAL)
    teacher = t.Teachers(pop, calibration)
    rms = teacher.targets(calibration).square().mean(0).sqrt()
    noisy = teacher.targets(x) + u.p.NOISE * noise[:, None] * rms
    start = time.perf_counter()
    models = graph.fit(x, noisy, g.initial(parameters), seed, strides)
    seconds = time.perf_counter() - start
    test = u.inputs(seed, "test", u.TEST)
    truth = teacher.targets(test)
    results = assess(models, test, truth)
    return [
        dict(
            code_identity=identity,
            seed=seed,
            n=u.N,
            family=family,
            noise_sd=float(u.p.NOISE * rms[j]),
            batch_fit_seconds=seconds,
            dataset_metadata=u.metadata(
                x=x,
                y=noisy[:, j],
                calibration=calibration,
                test=test,
                truth=truth[:, j],
                hidden_weights=teacher.weight,
                hidden_scales=teacher.scale,
                link_means=teacher.mean,
                **parameters,
            ),
            fits=results[j],
        )
        for j, family in enumerate(t.FAMILIES)
    ]


def seed_blocks(rows, stage):
    seeds, _ = STAGES[stage]
    done = {row["seed"] for row in rows}
    keys = {(row["seed"], row["family"]) for row in rows}
    if (
        not done <= set(seeds)
        or len(keys) != len(rows)
        or keys != {(seed, family) for seed in done for family in t.FAMILIES}
    ):
        raise ValueError("unexpected, incomplete or duplicate seed blocks")
    return done


def hex_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def validate(rows, stage, identity):
    """Accept only whole, distinct, current seed blocks, including on restart."""
    done = seed_blocks(rows, stage)
    expected = set(arms(STAGES[stage][1]))
    for row in rows:
        if row["code_identity"] != identity or row["n"] != u.N or row["fits"].keys() != expected:
            raise ValueError("stale or incomplete result")
        if not math.isfinite(row["noise_sd"]) or not math.isfinite(row["batch_fit_seconds"]):
            raise ValueError("invalid noise or timing")
        raw, processed = (row["dataset_metadata"][k] for k in ("raw_hashes", "processed_hashes"))
        if (
            raw.keys() != processed.keys()
            or not {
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
            <= raw.keys()
            or not all(map(hex_digest, (*raw.values(), *processed.values())))
        ):
            raise ValueError("bad data hashes")
        for arm, fit in row["fits"].items():
            routed, deep, depth, parents = (fit[key] for key in COUNTS)
            if not (
                all(type(fit[key]) is int for key in COUNTS)
                and 0 <= deep <= routed < g.WIDTH
                and 0 <= depth <= parents <= routed
                and (routed == 0) == (depth == 0)
                and (deep == 0) == (depth < 2)
                and (arm.startswith("recursive_") or depth <= 1)
                and (arm not in FLAT or (routed == 0 and fit["r2"] == fit["plain_r2"]))
                and hex_digest(fit["model_hash"])
                and all(math.isfinite(fit[k]) for k in ("r2", "plain_r2", "train_objective"))
            ):
                raise ValueError("bad model result")
    return done


def load(path, stage):
    data = json.loads(path.read_text())
    if any(data["config"].get(key) != value for key, value in config(stage).items()):
        raise ValueError("source or design mismatch")
    validate(data["rows"], stage, r.gate_code_identity())
    return data


def paired(rows, families, left, right, right_score="r2"):
    by_seed = {}
    for row in rows:
        if row["family"] in families:
            fits = row["fits"]
            by_seed.setdefault(row["seed"], []).append(fits[left]["r2"] - fits[right][right_score])
    diffs = [mean(by_seed[seed]) for seed in sorted(by_seed)]
    m = mean(diffs)
    half = student.ppf((1 + CONFIDENCE) / 2, len(diffs) - 1) * stdev(diffs) / math.sqrt(len(diffs))
    return m, m - half, m + half, sum(d > 0 for d in diffs)


def passes(rows, stride):
    recursive = f"recursive_{stride}"
    return (
        paired(rows, t.ROTATED, recursive, "free")[1] > 0
        and paired(rows, u.BETWEEN, recursive, "free")[1] > BETWEEN_MARGIN
    )


def following(stage, rows):
    seeds, strides = STAGES[stage]
    if seed_blocks(rows, stage) != set(seeds):
        raise ValueError("decision requires a complete stage")
    if stage == "first":
        return "repeat" if passes(rows, strides[-1]) else "sparse"
    if stage == "sparse" and passes(rows, strides[-1]):
        return "confirm"
    return None


def reject_extra(directory, eligible):
    extra = [
        stage
        for stage in STAGES
        if stage not in eligible and (directory / f"{stage}.json").exists()
    ]
    if extra:
        raise ValueError(f"unexpected stage archives {extra}")


def check_resume(directory):
    stage = "first"
    visited = []
    while stage:
        visited.append(stage)
        path = directory / f"{stage}.json"
        if not path.exists():
            break
        rows = load(path, stage)["rows"]
        if len(rows) != len(STAGES[stage][0]) * len(t.FAMILIES):
            break
        stage = following(stage, rows)
    reject_extra(directory, visited)


def run_stage(directory, stage, pool):
    path = directory / f"{stage}.json"
    seeds, strides = STAGES[stage]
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
    done = {row["seed"] for row in rows}
    jobs = [(seed, identity, strides) for seed in seeds if seed not in done]
    print(f"{stage} strides={strides} pending={len(jobs)}", flush=True)
    for chunk in pool.imap_unordered(batch, jobs):
        completed = validate(chunk, stage, identity)
        if len(completed) != 1 or done & completed:
            raise ValueError("unexpected worker result")
        done.update(completed)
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
    # One writer per output directory. The OS releases the lock on exit.
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            check_resume(directory)
        with multiprocessing.get_context("spawn").Pool(r.WORKERS, initializer=r.configure) as pool:
            stage = "first"
            visited = []
            while stage:
                visited.append(stage)
                stage = run_stage(directory, stage, pool)
            reject_extra(directory, visited)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    r.configure()
    run(args.out, args.resume)
