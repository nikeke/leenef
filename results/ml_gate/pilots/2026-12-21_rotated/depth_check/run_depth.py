"""Run, audit, replay, and summarize the joint outer-readout ablation."""

import argparse
import fcntl
import json
import math
import multiprocessing
import os
import re
import resource
import subprocess
import sys
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean, median, stdev

import depth_data as data
import run_joint as previous
import torch
from scipy.stats import t as student

f, fd, sf = data.f, data.fd, data.sf
ROOT, WORKERS = previous.ROOT, previous.WORKERS
OUT = ROOT / ".research-runs/joint-depth"
SOURCE = Path(__file__).resolve().parent
STAGES = {"housing": range(3036, 3046), "wave": range(3046, 3078), "abs": range(3078, 3110)}
CONFIDENCE = 0.90
CONTRASTS = (("fourier", "linear"), ("fourier", data.DIAGNOSTIC))
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
PROTOCOL_DOC = "docs/multilayer_rotated_axes.md"
require = previous.require
write_atomic = previous.forward.r.write_atomic


def protocol():
    inherited = previous.source_hashes()
    # Older pilot manifests also list bare filenames relative to the pilot.
    for name in tuple(inherited):
        if "/" not in name:
            path = str((SOURCE.parent / name).relative_to(ROOT))
            require(inherited.pop(name) == inherited[path], f"inconsistent source hash for {path}")
    hashes = inherited | {
        str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
        for path in sorted(SOURCE.glob("*.py"))
    }
    return dict(
        off_protocol=True,
        stages={stage: list(seeds) for stage, seeds in STAGES.items()},
        families={stage: list(data.families(stage)) for stage in STAGES},
        synthetic_rows=[f.FIT, f.RANK_END - f.FIT, fd.u.N - f.RANK_END, fd.u.TEST],
        calibration_rows=fd.u.CAL,
        housing_rows=list(previous.previous.HOUSING_ROWS),
        initial_bank="unrotated_ordinary",
        arms={"fourier": "z_plus_14_sine_cosine_pairs", "linear": "z_only"},
        frozen_linear="fit_only_slope_at_validation_selected_fourier_index",
        trajectory_step_count=sf.STEPS,
        trajectory_starts={stage: 1 if stage == data.HOUSING else sf.STARTS for stage in STAGES},
        tie_order="step_then_start",
        scalar_rms_cap=sf.CAP,
        direction_norm_cap=sf.CAP,
        first_alpha=list(data.ff.ALPHA),
        outer_alpha=list(data.ff.OUTER_ALPHA),
        feedback_alpha=list(sf.FEEDBACK_ALPHA),
        interval=CONFIDENCE,
        housing_alphas=list(data.previous.coupled.ALPHAS),
        housing_bank_width=data.HOUSING_WIDTH,
        housing_reference_width=data.FLAT_WIDTH,
        dtype=str(fd.u.p.DTYPE),
        workers=WORKERS,
        intra_threads=1,
        inter_threads=1,
        source_hashes=hashes,
    )


def environment():
    return previous.environment() | {
        "blas_env": {key: os.environ.get(key) for key in THREAD_ENV},
        "virtual_memory_limit_bytes": list(resource.getrlimit(resource.RLIMIT_AS)),
        "python_executable": sys.executable,
        "torch_intra_threads": torch.get_num_threads(),
        "torch_inter_threads": torch.get_num_interop_threads(),
    }


def validate(rows, stage, seed, identity):
    synthetic = stage != data.HOUSING
    require(
        seed in STAGES[stage]
        and tuple(row["family"] for row in rows) == data.families(stage)
        and all(
            type(row["seed"]) is int and row["seed"] == seed and row["code_identity"] == identity
            for row in rows
        ),
        "incomplete, duplicate or mismatched seed block",
    )
    if synthetic:
        require(len({row["draws_hash"] for row in rows}) == 1, "starts differ within seed")
    starts = sf.STARTS if synthetic else 1
    menu = [(step, start) for step in range(sf.STEPS + 1) for start in range(starts)]
    for row in rows:
        previous.validate_metadata(row, synthetic)
        require(previous.hash_valid(row["bank_hash"]), "invalid bank hash")
        require(previous.timings_valid(row["timing"]), "invalid timing")
        fits = row["fits"]
        expected = {*data.ARMS, data.DIAGNOSTIC} | (set() if synthetic else {"flat256"})
        require(set(fits) == expected, "unexpected readout arms")
        for arm in data.ARMS:
            path = fits[arm]["trajectory_val_mse"]
            previous.validate_trajectory(path, starts)
            previous.validate_choice(fits[arm], path, menu, synthetic)
        frozen = fits[data.DIAGNOSTIC]
        require(
            previous.metrics_valid(frozen, synthetic)
            and frozen["source_model_hash"] == fits["fourier"]["model_hash"]
            and previous.finite(frozen["slope"])
            and frozen.get("alignment") == fits["fourier"].get("alignment")
            and not {"step", "start", "val_mse", "trajectory_val_mse"} & frozen.keys(),
            "invalid fixed Fourier-index diagnostic",
        )
        if synthetic:
            require(
                previous.hash_valid(row["draws_hash"])
                and previous.finite(row["noise_sd"])
                and row["noise_sd"] >= 0,
                "invalid synthetic starts or noise",
            )
        else:
            flat = fits["flat256"]
            alphas = data.previous.coupled.ALPHAS
            loss = flat["losses"]
            require(previous.losses_valid(loss, len(alphas)), "invalid flat256 losses")
            best = min(range(len(loss)), key=loss.__getitem__)
            require(
                flat["alpha"] == alphas[best]
                and flat["val_mse"] == loss[best]
                and previous.metrics_valid(flat, False)
                and previous.hash_valid(row["shared_features_hash"]),
                "invalid flat256 selection or shared bank",
            )


@torch.no_grad()
def verify_data(rows, stage, seed):
    if stage == data.HOUSING:
        real = data.previous.real_data
        loaded = real.load_data(real.Cell(stage, seed, ()))
        bank, shared = data.housing_bank(seed, loaded.fit)
        row = rows[0]
        require(
            loaded.metadata == row["dataset_metadata"]
            and data.bank_hash(bank, 0) == row["bank_hash"]
            and data.digest(torch.cat([value.flatten() for value in shared]))
            == row["shared_features_hash"],
            "Housing split or bank differs",
        )
        return

    x, y, teacher, rms, calibration = fd.prepare(seed)
    test = fd.u.inputs(seed, "test", fd.u.TEST)
    truth, hidden = teacher.targets(test)
    columns = data.previous.task_columns(stage)
    bank = data.synthetic_bank(teacher, stage)
    draw_hash = data.digest(sf.directions(seed, f.SLOTS)[: sf.STARTS - 1])
    for task, row in enumerate(rows):
        j = columns.start + task
        require(
            row["dataset_metadata"]
            == fd.metadata(x, y, teacher, calibration, test, truth, hidden, j)
            and row["noise_sd"] == float(fd.u.p.NOISE * rms[j])
            and row["draws_hash"] == draw_hash
            and row["bank_hash"] == data.bank_hash(bank, task),
            "synthetic data, starts or bank differ",
        )


def seed_rows(directory, stage, identity, *, audit=False):
    for path in sorted((directory / stage).glob("*.json")):
        require(re.fullmatch(r"[0-9]{4}\.json", path.name), f"unexpected checkpoint {path}")
        seed = int(path.stem)
        block = json.loads(path.read_text())["rows"]
        validate(block, stage, seed, identity)
        if audit:
            verify_data(block, stage, seed)
        yield seed, block


def read_stages(directory, identity, *, audit=False):
    return {
        stage: [
            row for _, block in seed_rows(directory, stage, identity, audit=audit) for row in block
        ]
        for stage in STAGES
    }


def batch(job):
    stage, seed, identity = job
    rows = (
        data.housing(seed, identity)
        if stage == data.HOUSING
        else data.synthetic(stage, seed, identity)
    )
    return seed, rows


def run_stage(directory, stage, identity, saved):
    stage_dir = directory / stage
    stage_dir.mkdir(exist_ok=True)
    pending = set(STAGES[stage]) - {row["seed"] for row in saved}
    print(
        f"{stage} {len(STAGES[stage]) - len(pending)}/{len(STAGES[stage])} checkpointed",
        flush=True,
    )
    jobs = [(stage, seed, identity) for seed in sorted(pending)]
    if jobs:
        with multiprocessing.get_context("spawn").Pool(
            WORKERS, initializer=previous.forward.configure
        ) as pool:
            for seed, rows in pool.imap_unordered(batch, jobs, chunksize=1):
                require(seed in pending, "unexpected worker result")
                validate(rows, stage, seed, identity)
                write_atomic(stage_dir / f"{seed:04d}.json", {"rows": rows})
                pending.remove(seed)
                print(
                    f"{stage} seed {seed} checkpointed ({len(jobs) - len(pending)} new)",
                    flush=True,
                )
    require(not pending, f"{stage} missing seeds {sorted(pending)}")
    checked = {seed for seed, _ in seed_rows(directory, stage, identity, audit=True)}
    require(checked == set(STAGES[stage]), f"{stage} incomplete after save")
    print(f"{stage} complete and audited", flush=True)


def check_source(settings):
    require(settings["protocol"] == protocol(), "source or protocol mismatch")
    require(
        settings["identity"] == previous.forward.r.gate_code_identity(),
        "benchmark identity mismatch",
    )


def check_freeze(head, hashes):
    """Check both the pilot outside the benchmark identity and its dependencies."""
    paths = sorted([*hashes, PROTOCOL_DOC])
    blobs = subprocess.check_output(
        ["git", "ls-tree", "-r", "--format=%(path) %(objectname)", head, "--", *paths],
        cwd=ROOT,
        text=True,
    )
    committed = dict(line.rsplit(" ", 1) for line in blobs.splitlines())
    current = subprocess.check_output(
        ["git", "hash-object", "--no-filters", "--stdin-paths"],
        cwd=ROOT,
        text=True,
        input="\n".join(paths) + "\n",
    )
    require(
        committed == dict(zip(paths, current.splitlines(), strict=True)),
        "working sources or protocol differ from the frozen commit",
    )


def run(directory, resume, frozen_head):
    require(directory.is_relative_to(OUT) and directory != OUT, f"run output must be inside {OUT}")
    launch = environment()
    require(launch["git_head"] == frozen_head, "HEAD differs from the protocol freeze")
    require(
        all(value == "1" for value in launch["blas_env"].values())
        and launch["torch_intra_threads"] == launch["torch_inter_threads"] == 1
        and launch["virtual_memory_limit_bytes"][0] == 8000000 * 1024,
        "incorrect worker thread or virtual memory limits",
    )
    identity = previous.forward.r.gate_code_identity()
    require("-dirty-" not in identity, "benchmark tree differs from the freeze")
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--out",
        str(directory),
        "--frozen-head",
        frozen_head,
    ]
    settings = dict(
        protocol=protocol(),
        environment=launch,
        identity=identity,
        command=command,
        resume_command=[*command, "--resume"],
    )
    check_freeze(frozen_head, settings["protocol"]["source_hashes"])
    if not resume:
        directory.mkdir(parents=True)
    lock = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "run.json"
        if path.exists():
            require(
                json.loads(path.read_text()) == settings, "environment, code or protocol drift"
            )
        else:
            require(not any(directory.glob("*/*.json")), "checkpoints lack launch manifest")
            write_atomic(path, settings)
        saved = read_stages(directory, identity)
        for stage in STAGES:
            check_source(settings)
            run_stage(directory, stage, identity, saved[stage])
        check_source(settings)
        write_atomic(directory / "done.json", dict(identity=identity, stages=list(STAGES)))
    finally:
        os.close(lock)


def inspect(directory, *, audit=False):
    settings = json.loads((directory / "run.json").read_text())
    check_source(settings)
    return settings, read_stages(directory, settings["identity"], audit=audit)


def verify(directory):
    environment()
    settings, stages = inspect(directory, audit=True)
    sentinel = json.loads((directory / "done.json").read_text())
    require(
        sentinel == dict(identity=settings["identity"], stages=list(STAGES)),
        "invalid completion sentinel",
    )
    for stage, rows in stages.items():
        expected = len(STAGES[stage]) * len(data.families(stage))
        require(len(rows) == expected, f"incomplete results for {stage}")
        print(f"{stage} {len(rows)} rows passed identity, data and selection checks")


def replay(directory, stage, seed):
    settings, stages = inspect(directory)
    require(environment() == settings["environment"], "replay environment differs from launch")
    saved = [row for row in stages[stage] if row["seed"] == seed]
    require(bool(saved), f"no checkpoint for {stage} {seed}")
    _, fresh = batch((stage, seed, settings["identity"]))
    validate(fresh, stage, seed, settings["identity"])
    require(previous.stable(saved) == previous.stable(fresh), f"replay differs for {stage} {seed}")
    print(f"{stage} seed {seed} matches every archived non-timing field")


def paired(rows, left, right):
    by_seed = defaultdict(list)
    for row in rows:
        fits = row["fits"]
        by_seed[row["seed"]].append(fits[left]["test_r2"] - fits[right]["test_r2"])
    return [mean(values) for values in by_seed.values()]


def synthetic_summary(rows):
    groups = {"six_task_seed_mean": rows} | {
        family: [row for row in rows if row["family"] == family]
        for family in dict.fromkeys(row["family"] for row in rows)
    }
    print(
        "Family / A minus B / paired mean R² difference / marginal 90% Student interval / positive seeds"
    )
    for label, group in groups.items():
        for left, right in CONTRASTS:
            values = paired(group, left, right)
            n = len(values)
            avg = mean(values)
            interval = "unavailable"
            if n > 1:
                half = student.ppf((1 + CONFIDENCE) / 2, n - 1) * stdev(values) / math.sqrt(n)
                interval = f"[{avg - half:+.6f}, {avg + half:+.6f}]"
            print(
                f"{label} / {left} - {right} / {avg:+.6f} / {interval} / {sum(v > 0 for v in values)}/{n}"
            )


def housing_summary(rows):
    print("Method / mean test R² / median / range")
    methods = (*data.ARMS, data.DIAGNOSTIC, "flat256")
    for method in methods:
        values = [row["fits"][method]["test_r2"] for row in rows]
        print(
            f"{method} / {mean(values):.6f} / {median(values):.6f} / [{min(values):.6f}, {max(values):.6f}]"
        )
    print("A minus B / mean paired R² difference / median / range / A wins / ties")
    for left, right in combinations(methods, 2):
        values = paired(rows, left, right)
        print(
            f"{left} - {right} / {mean(values):+.6f} / {median(values):+.6f} / "
            f"[{min(values):+.6f}, {max(values):+.6f}] / {sum(v > 0 for v in values)}/{len(values)} / "
            f"{sum(v == 0 for v in values)}"
        )


def summary(directory):
    settings, stages = inspect(directory)
    print(
        f"Frozen HEAD {settings['environment']['git_head']} code identity {settings['identity']}"
    )
    for stage, rows in stages.items():
        print(
            f"\n{stage} {len({row['seed'] for row in rows})}/{len(STAGES[stage])} seeds (descriptive)"
        )
        if rows:
            (housing_summary if stage == data.HOUSING else synthetic_summary)(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen-head")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--replay", nargs=2, metavar=("STAGE", "SEED"))
    args = parser.parse_args()
    directory = args.out.resolve()
    previous.forward.configure()
    if args.verify:
        verify(directory)
    elif args.summary:
        summary(directory)
    elif args.replay:
        replay(directory, args.replay[0], int(args.replay[1]))
    else:
        if not args.frozen_head:
            parser.error("running or resuming requires --frozen-head")
        run(directory, args.resume, args.frozen_head)


if __name__ == "__main__":
    main()
