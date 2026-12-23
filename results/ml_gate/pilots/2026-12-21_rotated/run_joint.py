"""Run, audit, replay or summarize the registered joint bank/scalar pilot."""

import argparse
import fcntl
import json
import math
import multiprocessing
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import joint_data as data
import run_scalar_feedback as previous
import torch
from scipy.stats import t as student

js, sd = data.js, data.sd
f, fd, sf = js.f, data.fd, data.sf
forward = previous.forward
ROOT = previous.old.REPO_ROOT
WORKERS = 2
STAGES = {
    "first": range(2834, 2898),
    "repeat": range(2898, 2962),
    "transfer": range(2962, 3026),
    "housing": range(3026, 3036),
}
OUT = ROOT / ".research-runs/joint"
CONTRASTS = {
    "during_vs_post8": ("during8.guided", "post8.guided"),
    "during_vs_post32": ("during8.guided", "post32.guided"),
    "joint_frozen_vs_frozen": ("frozen.joint", "frozen.guided"),
    "joint_post8_vs_post8": ("post8.joint", "post8.guided"),
    "joint_frozen_vs_post8": ("frozen.joint", "post8.guided"),
}
TRIGGERS = ("during_vs_post8", "joint_frozen_vs_frozen")
HOUSING_CONTRASTS = (
    ("joint", "bank.ridge_path"),
    ("bank.guided", "bank.ridge_path"),
    ("joint", "bank.guided"),
    ("joint", "coordinates.ridge_path"),
    ("joint", "flat32"),
    ("joint", "flat256"),
    ("joint", "linear"),
    ("bank.guided", "flat32"),
    ("bank.guided", "flat256"),
    ("bank.guided", "linear"),
)
CONFIDENCE = 0.90
FIT_COUNTS = {
    key: {
        "proposal_ridge": 1 + rounds * f.SLOTS,
        "feedback": (1 + rounds * f.SLOTS) * (js.RANK_STEPS if key == "during8" else 0),
        "outer": (1 + rounds * f.SLOTS) * (js.RANK_STEPS + 1 if key == "during8" else 1),
    }
    for key, rounds in js.ROUND_COUNTS.items()
}


def source_hashes():
    return previous.config("first")["source_hashes"]


def protocol():
    return dict(
        off_protocol=True,
        stages={stage: list(seeds) for stage, seeds in STAGES.items()},
        families={stage: list(data.families(stage)) for stage in STAGES},
        synthetic_rows=[f.FIT, f.RANK_END - f.FIT, fd.u.N - f.RANK_END, fd.u.TEST],
        calibration_rows=fd.u.CAL,
        housing_rows=list(previous.HOUSING_ROWS),
        outer=js.OUTER,
        rank_steps=js.RANK_STEPS,
        mutation_restart=f.RESTART,
        innovation_scale=f.STEP,
        ranking_fits_per_task=FIT_COUNTS,
        trajectory_starts=sf.STARTS,
        trajectory_steps=sf.STEPS,
        feedback_rms_cap=sf.CAP,
        direction_norm_cap=sf.CAP,
        first_alpha=list(data.ff.ALPHA),
        outer_alpha=list(data.ff.OUTER_ALPHA),
        feedback_alpha=list(sf.FEEDBACK_ALPHA),
        contrasts={name: list(pair) for name, pair in CONTRASTS.items()},
        transfer_if_replicated=list(TRIGGERS),
        interval=CONFIDENCE,
        housing_alphas=list(data.coupled.ALPHAS),
        housing_bank_width=data.HOUSING_WIDTH,
        housing_reference_width=data.FLAT_WIDTH,
        dtype=str(fd.u.p.DTYPE),
        workers=WORKERS,
        intra_threads=1,
        inter_threads=1,
        source_hashes=source_hashes(),
    )


def environment():
    return previous.environment() | {
        "python": sys.version,
        "scikit_alias": os.environ.get("SCIKIT_LEARN_DATA"),
    }


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def losses_valid(values, length):
    return len(values) == length and all(finite(v) and v >= 0 for v in values)


def hash_valid(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def metrics_valid(record, synthetic):
    return (
        hash_valid(record["model_hash"])
        and finite(record["test_r2"])
        and record["test_r2"] <= 1
        and (
            not synthetic or finite(record["alignment"]) and 0 <= record["alignment"] <= 1 + 1e-12
        )
    )


def validate_trajectory(path, starts):
    require(
        len(path) == sf.STEPS + 1 and all(losses_valid(step, starts) for step in path),
        "invalid final-choice trajectory",
    )


def validate_choice(record, path, menu, synthetic):
    step, start = min(menu, key=lambda choice: path[choice[0]][choice[1]])
    require(
        record["step"] == step
        and record["start"] == start
        and record["val_mse"] == path[step][start]
        and metrics_valid(record, synthetic),
        "invalid final selection or test metrics",
    )


def validate_guided(record, starts, synthetic):
    path = record["val_mse"]
    validate_trajectory(path, starts)
    require(set(record["fits"]) == set(js.ARMS), "unexpected scalar-only choices")
    validate_choice(record["fits"]["ridge"], path, [(0, 0)], synthetic)
    validate_choice(
        record["fits"]["ridge_path"], path, [(step, 0) for step in range(len(path))], synthetic
    )
    validate_choice(
        record["fits"]["guided"],
        path,
        [(step, start) for step in range(len(path)) for start in range(starts)],
        synthetic,
    )
    scores = {}
    for fit in record["fits"].values():
        pair = fit["test_r2"], fit.get("alignment")
        require(scores.setdefault(fit["model_hash"], pair) == pair, "shared-fit metrics differ")


def validate_joint(record, guided, starts, synthetic):
    path = record["trajectory_val_mse"]
    validate_trajectory(path, starts)
    require(
        all(
            math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)
            for left, right in zip(path[0], guided["val_mse"][0][:starts], strict=True)
        ),
        "joint and scalar-only starts differ",
    )
    validate_choice(
        record,
        path,
        [(step, start) for step in range(len(path)) for start in range(starts)],
        synthetic,
    )


def validate_mutations(row):
    paths = row["paths"]
    require(set(paths) == {"post32", "during8"}, "invalid mutation arms")
    require(set(row["bank_hashes"]) == set(js.BANKS), "missing final banks")
    require(
        all(hash_valid(value) for value in row["bank_hashes"].values())
        and all(hash_valid(row[key]) for key in ("innovations_hash", "first_slate_hash")),
        "invalid bank or proposal hash",
    )
    for arm, rounds in (("post32", 32), ("during8", 8)):
        path = paths[arm]
        require(len(path) == rounds, "invalid number of mutation rounds")
        saved = None
        for slate in path:
            loss, winner = slate["loss"], slate["winner"]
            require(losses_valid(loss, f.SLOTS + 1), "invalid ranking losses")
            require(saved is None or loss[0] == saved, "parent score wasn't reused")
            require(
                winner == min(range(len(loss)), key=loss.__getitem__), "incorrect mutation winner"
            )
            saved = loss[winner]


def validate_metadata(row, synthetic):
    meta = row["dataset_metadata"]
    raw, processed = meta["raw_hashes"], meta["processed_hashes"]
    if synthetic:
        raw_keys = processed_keys = fd.HASH_KEYS
        require(row["n"] == fd.u.N, "incorrect synthetic sample count")
    else:
        raw_keys = {"data_npz", "target_npz", "sklearn_cache"}
        processed_keys = {"x_train", "y_train", "x_test", "y_test"}
        require(
            tuple(row["n"]) == previous.HOUSING_ROWS
            and (meta["n_fit"], meta["n_val"], meta["n_test"]) == previous.HOUSING_ROWS
            and meta["preprocessing"] == "standardized_on_fit_rows"
            and all(hash_valid(meta[key]) for key in ("fit_indices_hash", "val_indices_hash")),
            "incorrect Housing splits or preprocessing",
        )
    require(
        raw.keys() == raw_keys
        and processed.keys() == processed_keys
        and all(map(hash_valid, (*raw.values(), *processed.values()))),
        "invalid dataset hashes",
    )


def timings_valid(timings):
    return all(
        timings_valid(value) if isinstance(value, dict) else finite(value) and value >= 0
        for value in timings.values()
    )


def validate(rows, stage, seed, identity):
    synthetic = stage != "housing"
    require(
        seed in STAGES[stage]
        and tuple(row["family"] for row in rows) == data.families(stage)
        and all(row["seed"] == seed and row["code_identity"] == identity for row in rows),
        "incomplete, duplicate or mismatched seed block",
    )
    require(len({row["draws_hash"] for row in rows}) == 1, "starts differ within seed")
    for row in rows:
        validate_metadata(row, synthetic)
        require(
            hash_valid(row["draws_hash"]) and timings_valid(row["timing"]),
            "invalid start hash or timing",
        )
        if synthetic:
            validate_mutations(row)
            require(
                set(row["banks"]) == set(js.BANKS)
                and set(row["joint"]) == set(data.JOINT_BANKS)
                and finite(row["flat49_r2"])
                and row["flat49_r2"] <= 1,
                "invalid synthetic arms",
            )
            for bank, record in row["banks"].items():
                validate_guided(record, sf.STARTS, True)
                if bank in row["joint"]:
                    validate_joint(row["joint"][bank], record, sf.STARTS, True)
        else:
            validate_guided(row["bank"], sf.STARTS, False)
            validate_guided(row["coordinates"], 1, False)
            validate_joint(row["joint"], row["bank"], 1, False)
            require(
                set(row["baselines"]) == set(data.BASELINES)
                and hash_valid(row["bank_hash"])
                and hash_valid(row["shared_features_hash"]),
                "missing Housing controls or bank hashes",
            )
            for baseline in row["baselines"].values():
                loss = baseline["losses"]
                require(losses_valid(loss, len(data.coupled.ALPHAS)), "invalid baseline losses")
                best = min(range(len(loss)), key=loss.__getitem__)
                require(
                    baseline["val_mse"] == loss[best]
                    and baseline["alpha"] == data.coupled.ALPHAS[best]
                    and metrics_valid(baseline, False),
                    "invalid baseline selection",
                )


@torch.no_grad()
def verify_data(rows, stage, seed):
    """Recreate every split fingerprint and trace saved winners to the final banks."""
    if stage == "housing":
        loaded = data.real_data.load_data(data.real_data.Cell("housing", seed, ()))
        require(loaded.metadata == rows[0]["dataset_metadata"], "Housing metadata differs")
        e, g, c = data.coupled.shared_features(seed, 0, data.FLAT_WIDTH, loaded.fit.x.size(1))
        w = data.HOUSING_WIDTH
        centers = loaded.fit.x[(c[:w] * len(loaded.fit.x)).long()]
        require(
            rows[0]["shared_features_hash"] == data.digest(torch.cat((e.flatten(), g, c)))
            and rows[0]["bank_hash"]
            == data.digest(torch.cat((e[:w].flatten(), g[:w], centers.flatten())))
            and rows[0]["draws_hash"] == data.digest(sf.directions(seed, w)[: sf.STARTS - 1]),
            "Housing bank or starts differ",
        )
        return

    x, y, teacher, rms, calibration = fd.prepare(seed)
    test = fd.u.inputs(seed, "test", fd.u.TEST)
    truth, hidden = teacher.targets(test)
    kind = data.KINDS[stage]
    columns = data.task_columns(kind)
    frozen, _ = data.synthetic_bank(teacher, x[:1], kind, len(rows))
    noise = js.innovations(seed)
    hashes = dict(frozen=frozen)
    for arm, rounds in (("during8", 8), ("post32", 32)):
        directions = frozen
        for i in range(rounds):
            proposals = js.proposal(directions, noise[i], i + 1)
            if i == 0:
                require(
                    all(
                        row["first_slate_hash"] == data.digest(v)
                        for row, v in zip(rows, proposals, strict=True)
                    ),
                    "first candidate slate differs",
                )
            winners = torch.tensor([row["paths"][arm][i]["winner"] for row in rows])
            directions = js.accepted(directions, proposals, winners)
            if i == 7 and arm == "post32":
                hashes["post8"] = directions
        hashes[arm] = directions
    draw_hash = data.digest(sf.directions(seed, f.SLOTS)[: sf.STARTS - 1])
    noise_hash = data.digest(noise)
    for i, row in enumerate(rows):
        require(
            row["dataset_metadata"]
            == fd.metadata(x, y, teacher, calibration, test, truth, hidden, columns.start + i)
            and row["noise_sd"] == float(fd.u.p.NOISE * rms[columns][i])
            and row["draws_hash"] == draw_hash
            and row["innovations_hash"] == noise_hash
            and row["bank_hashes"]
            == {name: data.digest(bank[i]) for name, bank in hashes.items()},
            "synthetic data, starts, proposals or final bank differ",
        )


def synthetic_metric(row, name):
    bank, method = name.split(".")
    if method == "joint":
        return row["joint"][bank]
    return row["banks"][bank]["fits"][method]


def housing_metric(row, name):
    if name == "joint":
        return row["joint"]
    if "." in name:
        group, method = name.split(".")
        return row[group]["fits"][method]
    return row["baselines"][name]


def paired(rows, contrast, *, family=None):
    by_seed = defaultdict(list)
    for row in rows:
        if family is None or row["family"] == family:
            left, right = (synthetic_metric(row, name)["test_r2"] for name in contrast)
            by_seed[row["seed"]].append(left - right)
    gaps = [mean(values) for values in by_seed.values()]
    delta = mean(gaps)
    if len(gaps) < 2:
        return delta, None, None, sum(gap > 0 for gap in gaps), len(gaps)
    half = student.ppf((1 + CONFIDENCE) / 2, len(gaps) - 1) * stdev(gaps) / math.sqrt(len(gaps))
    return delta, delta - half, delta + half, sum(gap > 0 for gap in gaps), len(gaps)


def complete(stage, rows):
    return len(rows) == len(STAGES[stage]) * len(data.families(stage))


def replicated(stages):
    require(
        all(complete(stage, stages[stage]) for stage in ("first", "repeat")), "need both panels"
    )
    return {
        name: all(paired(stages[stage], contrast)[1] > 0 for stage in ("first", "repeat"))
        for name, contrast in CONTRASTS.items()
    }


def following(stage, stages):
    require(complete(stage, stages[stage]), "incomplete stage")
    if stage == "first":
        return "repeat"
    if stage == "repeat":
        verdicts = replicated(stages)
        return "transfer" if any(verdicts[name] for name in TRIGGERS) else "housing"
    return "housing" if stage == "transfer" else None


def seed_rows(directory, stage, identity):
    paths = sorted((directory / stage).glob("*.json"))
    for path in paths:
        require(re.fullmatch(r"[0-9]{4}\.json", path.name), f"unexpected checkpoint {path}")
        seed = int(path.stem)
        rows = json.loads(path.read_text())["rows"]
        validate(rows, stage, seed, identity)
        yield seed, rows


def read_stages(directory, identity, *, audit=False):
    stage = "first"
    stages = {}
    while stage is not None:
        rows = []
        for seed, block in seed_rows(directory, stage, identity):
            if audit:
                verify_data(block, stage, seed)
            rows.extend(block)
        stages[stage] = rows
        if not complete(stage, rows):
            break
        stage = following(stage, stages)
    extras = {stage for stage in STAGES if (directory / stage).exists()} - stages.keys()
    require(not extras, f"archives exist for ineligible stages {extras}")
    return stages


def batch(job):
    stage, seed, identity = job
    return (
        seed,
        data.housing(seed, identity)
        if stage == "housing"
        else data.synthetic(stage, seed, identity),
    )


def run_stage(directory, stage, identity):
    stage_dir = directory / stage
    stage_dir.mkdir(exist_ok=True)
    done = {seed for seed, _ in seed_rows(directory, stage, identity)}
    pending = set(STAGES[stage]) - done
    print(f"{stage} {len(done)}/{len(STAGES[stage])} checkpointed", flush=True)
    jobs = [(stage, seed, identity) for seed in sorted(pending)]
    if jobs:
        with multiprocessing.get_context("spawn").Pool(
            WORKERS, initializer=forward.configure
        ) as pool:
            for seed, rows in pool.imap_unordered(batch, jobs, chunksize=1):
                require(seed in pending, "unexpected worker result")
                validate(rows, stage, seed, identity)
                forward.r.write_atomic(stage_dir / f"{seed:04d}.json", {"rows": rows})
                pending.remove(seed)
                print(
                    f"{stage} seed {seed} checkpointed ({len(jobs) - len(pending)} new)",
                    flush=True,
                )
    require(not pending, "stage ended with missing seeds")
    rows = []
    for seed, block in seed_rows(directory, stage, identity):
        verify_data(block, stage, seed)
        rows.extend(block)
    require(complete(stage, rows), "missing saved rows")
    return rows


def run(directory, resume, frozen_head):
    require(directory.is_relative_to(OUT), f"run output must be inside {OUT}")
    launch = environment()
    require(launch["git_head"] == frozen_head, "HEAD differs from the protocol freeze")
    identity = forward.r.gate_code_identity()
    settings = dict(protocol=protocol(), environment=launch, identity=identity)
    if not resume:
        directory.mkdir(parents=True)
    fd_lock = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "run.json"
        if path.exists():
            require(
                json.loads(path.read_text()) == settings, "environment, code or protocol drift"
            )
        else:
            forward.r.write_atomic(path, settings)
        read_stages(directory, identity)
        stages = {}
        stage = "first"
        while stage is not None:
            check_source(settings)
            stages[stage] = run_stage(directory, stage, identity)
            upcoming = following(stage, stages)
            print(f"{stage} complete and audited; next={upcoming}", flush=True)
            stage = upcoming
        check_source(settings)
        forward.r.write_atomic(
            directory / "done.json", dict(identity=identity, stages=list(stages))
        )
    finally:
        os.close(fd_lock)


def inspect(directory, *, audit=False):
    settings = json.loads((directory / "run.json").read_text())
    check_source(settings)
    return settings, read_stages(directory, settings["identity"], audit=audit)


def check_source(settings):
    require(settings["protocol"] == protocol(), "source or protocol mismatch")
    require(settings["identity"] == forward.r.gate_code_identity(), "benchmark identity mismatch")


def stable(rows):
    return [{k: v for k, v in row.items() if k != "timing"} for row in rows]


def replay(directory, stage, seed):
    settings, _ = inspect(directory)
    identity = settings["identity"]
    saved = json.loads((directory / stage / f"{seed:04d}.json").read_text())["rows"]
    environment()
    _, fresh = batch((stage, seed, identity))
    require(stable(fresh) == stable(saved), f"replay differs for {stage} {seed}")
    print(f"{stage} seed {seed} matches every archived non-timing field")


def synthetic_summary(rows):
    fits = (
        *(f"{bank}.{arm}" for bank in js.BANKS for arm in js.ARMS),
        *(f"{bank}.joint" for bank in data.JOINT_BANKS),
    )
    families = tuple(dict.fromkeys(row["family"] for row in rows))
    print("Family / method / mean test R² / count >.9 / count <=0 / mean squared alignment")
    for name in ("all", *families):
        group = rows if name == "all" else [row for row in rows if row["family"] == name]
        for fit in fits:
            records = [synthetic_metric(row, fit) for row in group]
            values = [record["test_r2"] for record in records]
            alignment = mean(record["alignment"] for record in records)
            print(
                f"{name:26s} {fit:18s} {mean(values): .5f} {sum(v > 0.9 for v in values):3d} "
                f"{sum(v <= 0 for v in values):3d} {alignment:.5f}"
            )
        print(f"{name:26s} flat49             {mean(row['flat49_r2'] for row in group): .5f}")
    print("Paired differences, marginal two-sided 90% interval, wins/seed counts")
    for name, contrast in CONTRASTS.items():
        for family in (None, *families):
            delta, lo, hi, wins, n = paired(rows, contrast, family=family)
            interval = f"[{lo:+.5f}, {hi:+.5f}]" if lo is not None else "[pending]"
            print(f"{name:26s} {family or 'all':26s} {delta:+.5f} {interval}  {wins}/{n}")
    first_differs = sum(
        row["paths"]["post32"][0]["winner"] != row["paths"]["during8"][0]["winner"] for row in rows
    )
    counts = {
        f"{arm}.accepted": sum(
            result["winner"] != 0
            for row in rows
            for result in row["paths"][path][: js.ROUND_COUNTS[arm]]
        )
        for arm, path in (("post8", "post32"), ("during8", "during8"), ("post32", "post32"))
    }
    print(f"Shared first-slate winners differ on {first_differs}/{len(rows)} tasks")
    print(f"Total accepted per arm {counts}")
    print(f"Ranking solves per task, including initial parent {FIT_COUNTS}")
    timing = {row["seed"]: row["timing"] for row in rows}.values()
    for category in ("banking", "guided", "joint"):
        means = {
            key: mean(values[category][key] for values in timing)
            for key in rows[0]["timing"][category]
        }
        print(f"Mean {category} seconds per six-task batch {means}")


def housing_summary(rows):
    fits = (
        *(f"bank.{name}" for name in js.ARMS),
        "joint",
        "coordinates.ridge_path",
        *data.BASELINES,
    )
    print("Choice / mean / median [minimum, maximum]")
    for name in fits:
        values = [housing_metric(row, name)["test_r2"] for row in rows]
        print(
            f"{name:24s} {mean(values): .5f} {median(values): .5f} [{min(values): .5f}, {max(values): .5f}]"
        )
    print("Paired descriptive differences / mean / median [minimum, maximum] / wins / ties")
    for left, right in HOUSING_CONTRASTS:
        gaps = [
            housing_metric(row, left)["test_r2"] - housing_metric(row, right)["test_r2"]
            for row in rows
        ]
        print(
            f"{left:19s} - {right:23s} {mean(gaps):+.5f} {median(gaps):+.5f} "
            f"[{min(gaps):+.5f}, {max(gaps):+.5f}] {sum(gap > 0 for gap in gaps)}/{len(gaps)} "
            f"{sum(gap == 0 for gap in gaps)}"
        )


def summary(directory):
    settings, stages = inspect(directory)
    print(
        f"Frozen HEAD {settings['environment']['git_head']} code identity {settings['identity']}"
    )
    for stage, rows in stages.items():
        print(f"\n{stage} {len({row['seed'] for row in rows})}/{len(STAGES[stage])} seeds")
        if rows:
            (housing_summary if stage == "housing" else synthetic_summary)(rows)
    if all(stage in stages and complete(stage, stages[stage]) for stage in ("first", "repeat")):
        print(f"\nReplicated positive contrasts {replicated(stages)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen-head")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--replay", nargs=2, metavar=("STAGE", "SEED"))
    args = parser.parse_args()
    directory = args.out.resolve()
    forward.configure()
    if args.summary:
        summary(directory)
    elif args.verify:
        environment()
        settings, stages = inspect(directory, audit=True)
        sentinel = json.loads((directory / "done.json").read_text())
        require(
            sentinel == dict(identity=settings["identity"], stages=list(stages))
            and all(complete(stage, rows) for stage, rows in stages.items())
            and list(stages)[-1] == "housing",
            "incomplete results",
        )
        for stage, rows in stages.items():
            print(f"{stage} {len(rows)} rows passed identity, data and selection audit")
    elif args.replay:
        replay(directory, args.replay[0], int(args.replay[1]))
    else:
        if not args.frozen_head:
            parser.error("running or resuming requires --frozen-head")
        run(directory, args.resume, args.frozen_head)


if __name__ == "__main__":
    main()
