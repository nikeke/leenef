"""Resume or summarize the registered scalar-feedback diagnostic."""

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
from statistics import mean, median, stdev

import run_fitness as old
import scalar_data as data
import scalar_feedback as sf
import sklearn

forward, f, fd, ff = old.forward, data.f, data.fd, data.ff
STAGES = {
    "first": (range(2632, 2696), "fourier", "exact"),
    "repeat": (range(2696, 2760), "fourier", "exact"),
    "transfer": (range(2760, 2824), "fourier", "evolved"),
    "abs": (range(2760, 2824), "abs", "exact"),
    "housing": (range(2824, 2834), "fourier", "coordinates"),
}
PRIMARY = tuple(family for family in data.FAMILIES if family.endswith("_v0"))
COMPARATORS = ("ridge", "random")
CONFIDENCE = 0.90
HOUSING_ROWS = (13512, 3000, 4128)


def config(stage):
    seeds, outer, bank = STAGES[stage]
    housing = stage == "housing"
    fit, val, test = HOUSING_ROWS if housing else (f.FIT, fd.u.N - f.RANK_END, fd.u.TEST)
    paths = [
        *Path(__file__).resolve().parent.glob("*.py"),
        old.REPO_ROOT / "benchmarks/sl_clean/_c7_housing_exp.py",
        old.REPO_ROOT / "benchmarks/sl_clean/datasets.py",
    ]
    hashes = old.source_hashes() | {
        str(path.relative_to(old.REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }
    return dict(
        off_protocol=True,
        stage=stage,
        seeds=list(seeds),
        families=list(families(stage)),
        outer=outer,
        bank=bank,
        fit=fit,
        mutation_ranking=f.RANK_END - f.FIT if bank == "evolved" else 0,
        unused_training=0 if housing or bank == "evolved" else f.RANK_END - f.FIT,
        final_validation=val,
        calibration=0 if housing else fd.u.CAL,
        test=test,
        confidence=CONFIDENCE,
        primary=list(PRIMARY),
        comparators=list(COMPARATORS),
        starts=sf.STARTS,
        steps=sf.STEPS,
        rms_cap=sf.CAP,
        first_alpha=list(ff.ALPHA),
        outer_alpha=list(ff.OUTER_ALPHA),
        feedback_alpha=list(sf.FEEDBACK_ALPHA),
        flat_width=data.FLAT_WIDTH,
        housing_alphas=list(data.coupled.ALPHAS),
        threads=forward.THREADS,
        workers=forward.WORKERS,
        device="cpu",
        dtype=str(fd.u.p.DTYPE),
        source_hashes=hashes,
    )


def families(stage):
    return (data.HOUSING,) if stage == "housing" else data.FAMILIES


def seed_blocks(rows, stage):
    done = {row["seed"] for row in rows}
    keys = {(row["seed"], row["family"]) for row in rows}
    if (
        any(type(row["seed"]) is not int for row in rows)
        or not done <= set(STAGES[stage][0])
        or len(keys) != len(rows)
        or keys != {(seed, family) for seed in done for family in families(stage)}
    ):
        raise ValueError("unexpected, incomplete or duplicate seed blocks")
    return done


def validate_selection(row, synthetic):
    path, fresh = row["trajectory_val_mse"], row["fresh_val_mse"]
    if (
        len(path) != sf.STEPS + 1
        or any(len(step) != sf.STARTS or not all(map(old.nonnegative, step)) for step in path)
        or len(fresh) != sf.STARTS * sf.STEPS
        or not all(map(old.nonnegative, fresh))
    ):
        raise ValueError("invalid validation trajectories")
    raw = [*path[0], *fresh]
    guided = min(
        ((step, start) for step in range(len(path)) for start in range(sf.STARTS)),
        key=lambda pair: path[pair[0]][pair[1]],
    )
    expected = {
        "ridge": (0, 0),
        "initial": (0, min(range(sf.STARTS), key=path[0].__getitem__)),
        "ridge_path": (min(range(len(path)), key=lambda step: path[step][0]), 0),
        "guided": guided,
        "random": (0, min(range(len(raw)), key=raw.__getitem__)),
    }
    fits = row["fits"]
    if set(fits) != set(expected):
        raise ValueError("invalid arms")
    model_scores = {}
    for name, (step, start) in expected.items():
        record = fits[name]
        mse = raw[start] if name == "random" else path[step][start]
        model = record["model_hash"]
        score = record["test_r2"], record.get("alignment")
        if (
            record["step"] != step
            or record["start"] != start
            or record["val_mse"] != mse
            or not forward.finite(record["test_r2"])
            or record["test_r2"] > 1
            or not forward.hex_digest(model)
            or model_scores.setdefault(model, score) != score
            or (
                synthetic
                and (not old.nonnegative(record["alignment"]) or record["alignment"] > 1 + 1e-12)
            )
        ):
            raise ValueError(f"invalid or mismatched {name} result")


def validate(rows, stage, identity):
    done = seed_blocks(rows, stage)
    _, outer, bank = STAGES[stage]
    synthetic = stage != "housing"
    draws_hashes = {}
    shared_hashes = {}
    for row in rows:
        if (
            row["code_identity"] != identity
            or (row["outer"], row["bank"]) != (outer, bank)
            or not forward.hex_digest(row["draws_hash"])
            or not old.nonnegative(row["fit_seconds"])
            or draws_hashes.setdefault(row["seed"], row["draws_hash"]) != row["draws_hash"]
        ):
            raise ValueError("invalid identity, timing or shared directions")
        meta = row["dataset_metadata"]
        raw, processed = meta["raw_hashes"], meta["processed_hashes"]
        if synthetic:
            if (
                raw.keys() != data.SYNTHETIC_HASH_KEYS
                or processed.keys() != raw.keys()
                or row["n"] != fd.u.N
                or not all(old.nonnegative(row[key]) for key in ("noise_sd", "bank_seconds"))
            ):
                raise ValueError("invalid synthetic data or timing")
        else:
            if (
                set(raw) != {"data_npz", "target_npz", "sklearn_cache"}
                or set(processed) != {"x_train", "y_train", "x_test", "y_test"}
                or meta["preprocessing"] != "standardized_on_fit_rows"
                or (meta["n_fit"], meta["n_val"], meta["n_test"], meta["d_in"])
                != (*HOUSING_ROWS, 8)
                or row["n"] != meta["n_fit"] + meta["n_val"]
                or not all(
                    forward.hex_digest(meta[key])
                    for key in ("fit_indices_hash", "val_indices_hash")
                )
            ):
                raise ValueError("invalid housing data")
            if not old.nonnegative(row["baseline_seconds"]) or set(row["baselines"]) != {
                "linear",
                "flat",
            }:
                raise ValueError("invalid housing baseline timing or names")
            for record in row["baselines"].values():
                if (
                    record["alpha"] not in data.coupled.ALPHAS
                    or not old.nonnegative(record["val_mse"])
                    or not forward.finite(record["test_r2"])
                    or record["test_r2"] > 1
                ):
                    raise ValueError("invalid housing baseline result")
        if not all(map(forward.hex_digest, (*raw.values(), *processed.values()))):
            raise ValueError("invalid dataset hashes")
        if synthetic:
            bank_keys = {"fit_bank", "val_bank", "test_bank"} if bank == "evolved" else set()
            common = data.SYNTHETIC_HASH_KEYS - {"y", "truth"} - bank_keys
            fingerprint = ({k: raw[k] for k in common}, {k: processed[k] for k in common})
            key = row["seed"]
        else:
            fingerprint, key = raw, "housing"
        if shared_hashes.setdefault(key, fingerprint) != fingerprint:
            raise ValueError("shared dataset hashes differ")
        validate_selection(row, synthetic)
    return done


def complete(stage, rows):
    return seed_blocks(rows, stage) == set(STAGES[stage][0])


def effects(rows, families_, comparator):
    by_seed = {}
    for row in rows:
        if row["family"] in families_:
            fits = row["fits"]
            diff = fits["guided"]["test_r2"] - fits[comparator]["test_r2"]
            by_seed.setdefault(row["seed"], []).append(diff)
    return [mean(by_seed[seed]) for seed in sorted(by_seed)]


def paired(rows, families_, comparator):
    diff = effects(rows, families_, comparator)
    mid = mean(diff)
    critical = forward.student.ppf((1 + CONFIDENCE) / 2, len(diff) - 1)
    half = critical * stdev(diff) / math.sqrt(len(diff))
    return mid, mid - half, mid + half


def replicated(panels):
    if any(not complete(stage, panels[stage]) for stage in ("first", "repeat")):
        raise ValueError("replication requires both complete Fourier panels")
    return {
        family: all(
            paired(panels[stage], (family,), comparator)[1] > 0
            for stage in ("first", "repeat")
            for comparator in COMPARATORS
        )
        for family in PRIMARY
    }


def following(stage, panels):
    if not complete(stage, panels[stage]):
        raise ValueError("decision requires a complete stage")
    if stage == "first":
        return "repeat"
    if stage == "repeat":
        return "transfer" if any(replicated(panels).values()) else "abs"
    if stage in ("transfer", "abs"):
        return "housing"
    return None


def load(path, stage):
    payload = json.loads(path.read_text())
    if any(payload["config"].get(key) != value for key, value in config(stage).items()):
        raise ValueError("source or design mismatch")
    validate(payload["rows"], stage, forward.r.gate_code_identity())
    return payload


def read_stages(directory):
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    paths = {stage: directory / f"{stage}.json" for stage in STAGES}
    stage, panels = "first", {}
    while stage:
        path = paths[stage]
        panels[stage] = rows = load(path, stage)["rows"] if path.exists() else []
        if not complete(stage, rows):
            break
        stage = following(stage, panels)
    extra = [stage for stage, path in paths.items() if stage not in panels and path.exists()]
    if extra:
        raise ValueError(f"unexpected stage archives {extra}")
    return panels


def batch(job):
    stage, seed, identity = job
    if stage == "housing":
        return data.housing(seed, identity)
    _, outer, bank = STAGES[stage]
    return data.synthetic(seed, identity, outer, bank)


def run_stage(directory, stage, pool, launch):
    path = directory / f"{stage}.json"
    seeds, outer, bank = STAGES[stage]
    identity = forward.r.gate_code_identity()
    settings = config(stage) | launch
    payload = load(path, stage) if path.exists() else dict(config=settings, rows=[])
    if payload["config"] != settings:
        raise ValueError("environment or HEAD changed since launch")
    rows = payload["rows"]
    pending = set(seeds) - {row["seed"] for row in rows}
    print(f"{stage} outer={outer} bank={bank} pending={len(pending)}", flush=True)
    jobs = [(stage, seed, identity) for seed in seeds if seed in pending]
    for chunk in pool.imap_unordered(batch, jobs):
        done = validate(chunk, stage, identity)
        if len(done) != 1 or not done <= pending:
            raise ValueError("unexpected worker result")
        pending.difference_update(done)
        rows.extend(chunk)
        rows.sort(key=lambda row: (row["seed"], families(stage).index(row["family"])))
        forward.r.write_atomic(path, payload)
        print(f"{stage} seed {chunk[0]['seed']} complete, {len(rows)} rows", flush=True)
    saved = load(path, stage)["rows"]
    if not complete(stage, saved):
        raise ValueError("stage ended before all seeds completed")
    return saved


def environment():
    cache = Path(
        os.environ.get("SKLEARN_DATA", old.REPO_ROOT.parent / "leenef/data/sklearn")
    ).resolve()
    if not cache.is_dir():
        raise FileNotFoundError(cache)
    os.environ["SKLEARN_DATA"] = str(cache)
    return forward.environment() | {
        "sklearn_cache": str(cache),
        "sklearn": sklearn.__version__,
    }


def run(directory, resume):
    if not resume:
        directory.mkdir()
    lock = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        read_stages(directory)
        launch = environment()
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


def summarize_housing(rows):
    print("Exploratory Housing results across overlapping splits")
    for name in (*sf.ARMS, "linear", "flat"):
        table = "fits" if name in sf.ARMS else "baselines"
        scores = [row[table][name]["test_r2"] for row in rows]
        print(f"{name:12s} {mean(scores):.5f} [{min(scores):.5f}, {max(scores):.5f}]")
        if name in (*COMPARATORS, "linear", "flat"):
            diff = [
                row["fits"]["guided"]["test_r2"] - score
                for row, score in zip(rows, scores, strict=True)
            ]
            print(
                f"  Guided difference {mean(diff):+.5f}, wins {sum(v > 0 for v in diff)}/{len(diff)}"
            )


def summarize_synthetic(stage, rows):
    print("Mean final clean R² and mean squared hidden correlation")
    for group in (*[(family,) for family in data.FAMILIES], data.FAMILIES):
        subset = [row for row in rows if row["family"] in group]
        label = group[0] if len(group) == 1 else "all six"
        print(f"{label}")
        for name in sf.ARMS:
            scores = [row["fits"][name]["test_r2"] for row in subset]
            alignments = [row["fits"][name]["alignment"] for row in subset]
            print(
                f"  {name:12s} {mean(scores):.5f} / {mean(alignments):.5f}, "
                f"R²>.9 {sum(v > 0.9 for v in scores)}/{len(scores)}, "
                f"R²≤0 {sum(v <= 0 for v in scores)}"
            )
        for comparator in COMPARATORS:
            diff = effects(subset, group, comparator)
            interval = ""
            if stage in ("first", "repeat"):
                _, lo, hi = paired(subset, group, comparator)
                interval = f" [{lo:+.5f}, {hi:+.5f}]"
            print(
                f"  Guided - {comparator:7s} {mean(diff):+.5f}{interval}, "
                f"wins {sum(v > 0 for v in diff)}/{len(diff)}"
            )
    selected = [row["fits"]["guided"]["step"] for row in rows]
    seconds = [row["fit_seconds"] for row in rows if row["family"] == data.FAMILIES[0]]
    print(
        f"Median selected Guided step {median(selected)}, median six-task fit {median(seconds):.3f}s"
    )


def summarize(directory):
    panels = read_stages(directory)
    for stage, rows in panels.items():
        n = len(seed_blocks(rows, stage))
        print(f"\n{stage}, {n}/{len(STAGES[stage][0])} seeds")
        if not complete(stage, rows):
            print("Incomplete panel")
        elif stage == "housing":
            summarize_housing(rows)
        else:
            summarize_synthetic(stage, rows)
    if "repeat" in panels and complete("repeat", panels["repeat"]):
        decisions = replicated(panels)
        verdict = ("neither passed", "mixed", "both passed")[sum(decisions.values())]
        print(f"\n{verdict}: {decisions}")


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
