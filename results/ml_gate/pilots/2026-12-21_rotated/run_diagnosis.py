"""Resume or summarize the rotated-activity and first-supervision diagnostic."""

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

import diagnosis as d
import run_fitness as old

f, fd, forward = d.f, d.fd, old.forward
STAGES = {
    "first": (range(2440, 2504), "fourier"),
    "repeat": (range(2504, 2568), "fourier"),
    "abs": (range(2568, 2632), "abs"),
}
CONTRASTS = {
    "T_y-E_y": (("t_y", 1), ("e_y", -1)),
    "T_h-T_y": (("t_h", 1), ("t_y", -1)),
    "E_h-E_y": (("e_h", 1), ("e_y", -1)),
    "T_h-E_h": (("t_h", 1), ("e_h", -1)),
    "T_population-T_y": (("t_population", 1), ("t_y", -1)),
    "T_h-T_population": (("t_h", 1), ("t_population", -1)),
}
INTERACTION = (("t_h", 1), ("t_y", -1), ("e_h", -1), ("e_y", 1))
WAVE = tuple(family for family in d.FAMILIES if family.startswith("turnedwave_"))
ABS = tuple(family for family in d.FAMILIES if family.startswith("turnedabs_"))
CONFIDENCE = 0.90
MIN_H_RECOVERY = 0.99999
MAX_CONTROL_GAP = 0.005
FIT_KEYS = {
    name: {"model_hash", "second"} | ({"first", "alignment"} if name in d.CELLS else set())
    for name in d.EVALUATED
}
FIT_KEYS["h"].add("alignment")


def config(stage):
    seeds, outer = STAGES[stage]
    hashes = old.source_hashes()
    for path in map(Path, (__file__, d.__file__)):
        hashes[str(path.resolve().relative_to(old.REPO_ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return dict(
        off_protocol=True,
        stage=stage,
        seeds=list(seeds),
        outer=outer,
        fit=f.FIT,
        mutation_ranking=f.RANK_END - f.FIT,
        final_validation=fd.u.N - f.RANK_END,
        calibration=fd.u.CAL,
        test=fd.u.TEST,
        population_rows=d.POPULATION_ROWS,
        population_stream=d.POPULATION_STREAM,
        families=list(d.FAMILIES),
        primary=list(WAVE),
        next_menu=list(f.MENUS["next"]),
        rounds=f.ROUNDS,
        offspring=f.SLOTS,
        step=f.STEP,
        refresh_every=f.RESTART,
        contrasts={name: dict(terms) for name, terms in CONTRASTS.items()},
        interaction=dict(INTERACTION),
        confidence=CONFIDENCE,
        min_hidden_recovery=MIN_H_RECOVERY,
        max_control_gap=MAX_CONTROL_GAP,
        alpha=list(d.ff.ALPHA),
        outer_alpha=list(d.ff.OUTER_ALPHA),
        noise_relative_sd=fd.u.p.NOISE,
        threads=forward.THREADS,
        workers=forward.WORKERS,
        device="cpu",
        dtype=str(fd.u.p.DTYPE),
        source_hashes=hashes,
    )


def seed_blocks(rows, stage):
    done = {row["seed"] for row in rows}
    keys = {(row["seed"], row["family"]) for row in rows}
    if (
        any(type(row["seed"]) is not int for row in rows)
        or not done <= set(STAGES[stage][0])
        or len(keys) != len(rows)
        or keys != {(seed, family) for seed in done for family in d.FAMILIES}
    ):
        raise ValueError("unexpected, incomplete or duplicate seed blocks")
    return done


def validate(rows, stage, identity):
    done = seed_blocks(rows, stage)
    menu = f.MENUS["next"]
    for row in rows:
        if row["code_identity"] != identity or row["n"] != fd.u.N:
            raise ValueError("stale or mismatched result")
        if not all(old.nonnegative(row[key]) for key in ("noise_sd", "batch_fit_seconds")):
            raise ValueError("invalid noise or timing")
        raw, processed = (
            row["dataset_metadata"][key] for key in ("raw_hashes", "processed_hashes")
        )
        if (
            raw.keys() != processed.keys()
            or raw.keys() != d.HASH_KEYS
            or not all(map(forward.hex_digest, (*raw.values(), *processed.values())))
            or len({raw[key] for key in ("population_x", "x", "calibration", "test")}) != 4
        ):
            raise ValueError("bad data hashes")
        fits = row["fits"]
        if fits.keys() != FIT_KEYS.keys() or any(
            fit.keys() != FIT_KEYS[name]
            or not forward.hex_digest(fit["model_hash"])
            or not all(
                forward.finite(value) and value <= 1 + 1e-12
                for key, value in fit.items()
                if key != "model_hash"
            )
            or not 0 <= fit.get("alignment", 0) <= 1 + 1e-12
            for name, fit in fits.items()
        ):
            raise ValueError("bad model result")
        mse, choice = row["validation_mse"], row["next_choice"]
        if (
            mse.keys() != set(menu)
            or not all(map(old.nonnegative, mse.values()))
            or choice != min(menu, key=mse.__getitem__)
        ):
            raise ValueError("bad Next validation choice")
        kind = d.FAMILY_KINDS[d.FAMILIES.index(row["family"])]
        reference = {"flat": "flat", f"next_{kind}": "e_y"}.get(choice)
        if reference and any(
            fits["next"][key] != fits[reference][key] for key in FIT_KEYS["next"]
        ):
            raise ValueError("chosen model disagrees with standalone result")
        if (
            min(fits["t_h"]["first"], fits["t_h"]["alignment"]) < MIN_H_RECOVERY
            or not old.close(fits["h"]["alignment"], 1)
            or abs(fits["t_h"]["second"] - fits["h"]["second"]) > MAX_CONTROL_GAP
        ):
            raise ValueError(
                f"hidden recovery or control mismatch in {row['seed']} {row['family']}"
            )
    return done


def load(path, stage):
    data = json.loads(path.read_text())
    if any(data["config"].get(key) != value for key, value in config(stage).items()):
        raise ValueError("source or design mismatch")
    validate(data["rows"], stage, forward.r.gate_code_identity())
    return data


def paired(rows, terms, families):
    by_seed = defaultdict(list)
    for row in rows:
        if row["family"] in families:
            by_seed[row["seed"]].append(
                sum(weight * row["fits"][name]["second"] for name, weight in terms)
            )
    diffs = [mean(by_seed[seed]) for seed in sorted(by_seed)]
    estimate = mean(diffs)
    if len(diffs) == 1:
        return estimate, None, None
    critical = forward.student.ppf((1 + CONFIDENCE) / 2, len(diffs) - 1)
    half = critical * stdev(diffs) / math.sqrt(len(diffs))
    return estimate, estimate - half, estimate + half


def complete(stage, rows):
    return len(rows) == len(STAGES[stage][0]) * len(d.FAMILIES)


def replicated(panels):
    if any(
        seed_blocks(panels[stage], stage) != set(STAGES[stage][0]) for stage in ("first", "repeat")
    ):
        raise ValueError("replication requires both complete Fourier panels")
    decisions = {}
    for name, terms in CONTRASTS.items():
        results = [paired(panels[stage], terms, WAVE) for stage in ("first", "repeat")]
        if all(lo > 0 for _, lo, _ in results):
            decisions[name] = "positive"
        elif all(hi < 0 for _, _, hi in results):
            decisions[name] = "negative"
        else:
            decisions[name] = "unresolved"
    return decisions


def following(stage, panels):
    if seed_blocks(panels[stage], stage) != set(STAGES[stage][0]):
        raise ValueError("decision requires a complete stage")
    if stage == "first":
        return "repeat"
    if stage == "repeat" and any(value != "unresolved" for value in replicated(panels).values()):
        return "abs"
    return None


def read_stages(directory):
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    paths = {stage: directory / f"{stage}.json" for stage in STAGES}
    stage = "first"
    panels = {}
    while stage:
        path = paths[stage]
        panels[stage] = rows = load(path, stage)["rows"] if path.exists() else []
        if not complete(stage, rows):
            break
        stage = following(stage, panels)
    if any(path.exists() and stage not in panels for stage, path in paths.items()):
        raise ValueError("unexpected stage archives")
    return panels


def batch(job):
    return d.batch(*job)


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
    print(f"{stage} outer={outer} pending={len(pending)}", flush=True)
    jobs = [(seed, identity, outer) for seed in seeds if seed in pending]
    for chunk in pool.imap_unordered(batch, jobs):
        done = validate(chunk, stage, identity)
        if len(done) != 1 or not done <= pending:
            raise ValueError("unexpected worker result")
        pending.difference_update(done)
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
            panels = {}
            stage = "first"
            while stage:
                panels[stage] = run_stage(directory, stage, pool, launch)
                next_stage = following(stage, panels)
                print(f"{stage} complete, next={next_stage}", flush=True)
                stage = next_stage
        read_stages(directory)
    finally:
        os.close(lock)


def summarize(directory):
    panels = read_stages(directory)
    for stage, rows in panels.items():
        n = len(rows) // len(d.FAMILIES)
        print(f"\n{stage} {STAGES[stage][1]}, {n}/{len(STAGES[stage][0])} seeds")
        if not complete(stage, rows):
            print("Incomplete panel")
            continue
        for kind, families in (("Wave", WAVE), ("Abs", ABS)):
            print(f"\nRotated {kind}, mean paired clean R² differences and 90% intervals")
            for label, terms in (*CONTRASTS.items(), ("interaction", INTERACTION)):
                delta, lo, hi = paired(rows, terms, families)
                print(f"{label:20s} {delta:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        print("\nFinal clean R² by task")
        print(f"{'task':24s}", *[f"{name:>12s}" for name in (*d.EVALUATED, "interaction")])
        for family in d.FAMILIES:
            subset = [row for row in rows if row["family"] == family]
            values = [mean(row["fits"][name]["second"] for row in subset) for name in d.EVALUATED]
            interaction, _, _ = paired(subset, INTERACTION, (family,))
            print(f"{family:24s}", *[f"{value:12.5f}" for value in (*values, interaction)])
        print("\nFirst R² in fitted target units and squared hidden correlation by task")
        print(f"{'task':24s}", *[f"{name:>18s}" for name in d.CELLS])
        for family in d.FAMILIES:
            subset = [row for row in rows if row["family"] == family]
            values = [
                "/".join(
                    f"{mean(row['fits'][name][key] for row in subset):.5f}"
                    for key in ("first", "alignment")
                )
                for name in d.CELLS
            ]
            print(f"{family:24s}", *[f"{value:>18s}" for value in values])
    if all(stage in panels and complete(stage, panels[stage]) for stage in ("first", "repeat")):
        print(
            "\nFourier decisions",
            ", ".join(f"{name}={v}" for name, v in replicated(panels).items()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize(args.out)
    else:
        forward.configure()
        run(args.out, args.resume)
