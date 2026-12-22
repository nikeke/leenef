"""Run the conditional survivor composition pilot, checkpointing each complete seed."""

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import platform
import subprocess
import time
from pathlib import Path
from statistics import mean, stdev

import latent_audit
import learned_core as learner
import run_compose as t
import torch
from scipy.stats import t as student

c, g, r, u = t.c, t.g, t.r, t.u
STAGES = {
    "first": (range(1480, 1544), (17,)),
    "repeat": (range(1544, 1608), (17,)),
    "sparse": (range(1544, 1608), (17, 4)),
    "confirm": (range(1608, 1672), (4,)),
}
GROUPS = dict(Shared=t.SHARED, Rotated=t.ROTATED, Aligned=u.ALIGNED, Between=u.BETWEEN)


def config(stage):
    seeds, cores = STAGES[stage]
    settings = t.config()
    for key in ("quantile", "protected"):
        del settings[key]
    settings.update(
        stage=stage,
        seeds=list(seeds),
        cores=list(cores),
        warm=learner.WARM,
        arms=list(learner.arms(cores)),
    )
    for path in map(Path, (__file__, learner.__file__, latent_audit.__file__)):
        settings["source_hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return settings


def assess(models, test, truth):
    records = [{} for _ in t.FAMILIES]
    total = (truth - truth.mean(0)).square().sum(0)
    for arm, model in models.items():
        b = model.bank
        pred = torch.cat([model.predict(chunk) for chunk in test.split(4000)], 1).T
        scores = 1 - (pred - truth).square().sum(0) / total
        counts = model.count()
        for j, record in enumerate(records):
            fields = [b.units[j], b.center[j], b.scale[j], b.readout[j], model.bias[j]]
            z = model.signal
            if z is not None:
                fields.extend((z.center[j], z.scale[j], z.weights[j]))
            record[arm] = dict(
                r2=float(scores[j]),
                deep=int(counts[j]),
                train_objective=float(b.objective[j]),
                model_hash=u.p.digest(torch.cat([item.flatten() for item in fields])),
            )
    return records


def batch(job):
    seed, identity, cores = job
    x, noise, _ = u.p.streams(seed, 3, u.N)
    pop = u.neurons.Population(seed)
    calibration = u.inputs(seed, "calibration", u.CAL)
    teacher = t.Teachers(pop, calibration)
    rms = teacher.targets(calibration).square().mean(0).sqrt()
    noisy = teacher.targets(x) + u.p.NOISE * noise[:, None] * rms
    start = time.perf_counter()
    models = learner.fit(x, noisy, g.initial(pop.parameters()), seed, cores)
    seconds = time.perf_counter() - start
    test = u.inputs(seed, "test", u.TEST)
    truth = teacher.targets(test)
    results = assess(models, test, truth)
    latent = latent_audit.audit(models, teacher, calibration, test, cores)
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
                **pop.parameters(),
            ),
            fits=results[j],
            latent=latent[j],
        )
        for j, family in enumerate(t.FAMILIES)
    ]


def validate(rows, stage, identity):
    """Accept only whole, distinct, current seed blocks, including on restart."""
    seeds, cores = STAGES[stage]
    arms = set(learner.arms(cores))
    latent = {"bank"} | {f"{a}_{k}" for k in cores for a in ("core", "parts", "whole")}
    done = {row["seed"] for row in rows}
    keys = {(row["seed"], row["family"]) for row in rows}
    if (
        not done <= set(seeds)
        or len(keys) != len(rows)
        or keys != {(seed, family) for seed in done for family in t.FAMILIES}
    ):
        raise ValueError("unexpected, incomplete or duplicate seed blocks")
    for row in rows:
        if row["code_identity"] != identity or row["n"] != u.N or row["fits"].keys() != arms:
            raise ValueError("stale or incomplete result")
        expected = latent if row["family"] in t.SHARED + t.ROTATED else set()
        if row["latent"].keys() != expected or not all(map(math.isfinite, row["latent"].values())):
            raise ValueError("bad hidden-variable diagnostic")
        for key in ("raw_hashes", "processed_hashes"):
            hashes = row["dataset_metadata"][key]
            if not {
                "x",
                "y",
                "calibration",
                "test",
                "truth",
                "rotation",
                "hidden_weights",
            } <= hashes.keys() or any(len(v) != 64 for v in hashes.values()):
                raise ValueError("bad data hashes")
        for arm, fit in row["fits"].items():
            routed = arm.startswith(("parts_", "whole_", "null_parts_"))
            limit = g.WIDTH - int(arm.split("_")[-1]) if routed else 0
            if not (
                0 <= fit["deep"] <= limit
                and len(fit["model_hash"]) == 64
                and math.isfinite(fit["r2"])
                and math.isfinite(fit["train_objective"])
            ):
                raise ValueError("bad model result")
    return done


def load(path, stage):
    data = json.loads(path.read_text())
    if any(data["config"][key] != value for key, value in config(stage).items()):
        raise ValueError("source or design mismatch")
    validate(data["rows"], stage, r.gate_code_identity())
    return data


def paired(rows, families, left, right):
    by_seed = {}
    for row in rows:
        if row["family"] in families:
            fits = row["fits"]
            by_seed.setdefault(row["seed"], []).append(fits[left]["r2"] - fits[right]["r2"])
    diffs = [mean(group) for group in by_seed.values()]
    m = mean(diffs)
    half = student.ppf(0.95, len(diffs) - 1) * stdev(diffs) / math.sqrt(len(diffs))
    return m, m - half, m + half, sum(d > 0 for d in diffs)


def comparisons(k):
    return (f"locked_{k}", f"null_parts_{k}", "continue", "free")


def passes(rows, k):
    return all(paired(rows, t.ROTATED, f"parts_{k}", arm)[1] > 0 for arm in comparisons(k))


def following(stage, rows):
    seeds, _ = STAGES[stage]
    if len(rows) != len(seeds) * len(t.FAMILIES):
        raise ValueError("decision requires a complete stage")
    if stage == "first":
        return "repeat" if passes(rows, 17) else "sparse"
    if stage == "sparse" and passes(rows, 4):
        return "confirm"
    return None


def run_stage(directory, stage, pool):
    path = directory / f"{stage}.json"
    seeds, cores = STAGES[stage]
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
    jobs = [(seed, identity, cores) for seed in seeds if seed not in done]
    print(f"{stage} cores={cores} pending={len(jobs)}")
    for chunk in pool.imap_unordered(batch, jobs):
        completed = validate(chunk, stage, identity)
        if len(completed) != 1 or done & completed:
            raise ValueError("unexpected worker result")
        done.update(completed)
        rows.extend(chunk)
        rows.sort(key=lambda row: row["seed"])
        r.write_atomic(path, data)
        print(f"{stage} seed {chunk[0]['seed']} complete, {len(rows)} rows", flush=True)
    # Use the same archive and eligibility checks as the final analysis.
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
        with multiprocessing.get_context("spawn").Pool(r.WORKERS, initializer=r.configure) as pool:
            stage = "first"
            while stage:
                stage = run_stage(directory, stage, pool)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    r.configure()
    run(args.out, args.resume)
