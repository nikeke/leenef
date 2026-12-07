"""Run the bounded synthetic multi-layer gate and persist cells atomically."""

import argparse
import json
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.sl_clean.sl_repro import hardware_info

from . import gate_code_identity
from .analyze_gate import DESIGN_SEEDS, GATE_SEEDS, calibration_check
from .coupled import ARMS, S_ARMS, fit_stack, stack_config
from .gln import fit_gated, gated_config
from .mlp_reg import fit_mlp, mlp_config
from .tasks import TASK_TABLE, TRAIN_SIZES, Task, make_data, smoke_task


@dataclass(frozen=True)
class Cell:
    task: Task
    n: int
    seed: int
    arms: tuple[str, ...]
    smoke: bool = False


def arm_config(arm: str, smoke: bool):
    if arm == "G":
        return gated_config(smoke)
    if arm == "MLP":
        return mlp_config(smoke)
    return stack_config(arm, smoke)


def row_config(arm: str, smoke: bool, threads: int) -> dict:
    return {
        "smoke": smoke,
        "threads": threads,
        "dtype": "float32" if arm == "MLP" else "float64",
        "alpha_policy": None if arm == "MLP" else "trace",
        **json.loads(json.dumps(asdict(arm_config(arm, smoke)))),
    }


def run_cell(job: tuple[Cell, int, str]) -> list[dict]:
    cell, threads, identity = job
    torch.set_num_threads(threads)
    data = make_data(cell.task, cell.n, cell.seed)
    hardware = hardware_info()
    rows = []
    for arm in cell.arms:
        config = arm_config(arm, cell.smoke)
        start = perf_counter()
        if arm == "MLP":
            records = [fit_mlp(data, cell.seed, config)]
        elif arm == "G":
            records = [fit_gated(data, cell.seed, config)]
        else:
            stack = fit_stack(data, cell.seed, config)
            records, output = stack.records, stack.output_record
        if arm in ("MLP", "G"):
            output = records[0]
            output["accepted"] = True
        wall = perf_counter() - start
        rows.append(
            {
                "task": cell.task.name,
                "n_train": cell.n,
                "seed": cell.seed,
                "arm": arm,
                "task_params": asdict(cell.task),
                "config": row_config(arm, cell.smoke, threads),
                "code_identity": identity,
                "hardware": hardware,
                "wall_seconds": wall,
                "validation_r2": output["validation_r2"],
                "test_r2": output["test_r2"],
                "fits": records,
            }
        )
    return rows


def write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    try:
        with pending.open("w") as output:
            json.dump(payload, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def load_results(path: Path) -> dict:
    payload = json.loads(path.read_text()) if path.exists() else {}
    payload.setdefault("rows", [])
    return payload


def run_cells(
    cells: list[Cell],
    path: Path,
    payload: dict,
    *,
    workers: int,
    threads: int,
    identity: str,
) -> int:
    stored = {}
    for row in payload["rows"]:
        if row.get("code_identity") == identity and "test_r2" in row:
            key = (row["task"], row["n_train"], row["seed"], row["arm"])
            stored.setdefault(key, []).append(row)
    jobs = []
    for cell in cells:
        params = asdict(cell.task)
        missing = tuple(
            arm
            for arm in cell.arms
            if not any(
                row.get("task_params") == params
                and row.get("config") == row_config(arm, cell.smoke, threads)
                for row in stored.get((cell.task.name, cell.n, cell.seed, arm), [])
            )
        )
        if missing:
            jobs.append((replace(cell, arms=missing), threads, identity))

    print(f"{len(jobs)} pending / {len(cells)} requested cells", flush=True)
    if not jobs:
        return 0

    def collect(results) -> None:
        for i, rows in enumerate(results, 1):
            payload["rows"].extend(rows)
            write_atomic(path, payload)
            key = rows[0]
            seconds = sum(row["wall_seconds"] for row in rows)
            print(
                f"[{i}/{len(jobs)}] {key['task']} N={key['n_train']} seed={key['seed']}: "
                f"{len(rows)} arms ({seconds:.2f}s)",
                flush=True,
            )

    if workers == 1:
        collect(map(run_cell, jobs))
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            collect(pool.imap_unordered(run_cell, jobs))
    return len(jobs)


def cells_for(
    table: dict[str, Task],
    *,
    mode: str,
    ns: tuple[int, ...] = (),
    seeds: tuple[int, ...] = (0,),
    arms: tuple[str, ...] = ARMS,
) -> list[Cell]:
    cells = []
    for task in table.values():
        available = tuple(a for a in arms if not a.endswith("-oracle") or a in task.oracles)
        if not available:
            continue
        for n in TRAIN_SIZES if mode == "gate" else ns or (task.primary_n,):
            if mode == "gate":
                cell_seeds = GATE_SEEDS if n == task.primary_n else GATE_SEEDS[:3]
            else:
                cell_seeds = seeds
            cells.extend(Cell(task, n, seed, available, mode == "smoke") for seed in cell_seeds)
    return cells


def run_calibration(path: Path, payload: dict, workers: int, threads: int, identity: str) -> None:
    calibration = payload.get("calibration", {})
    if calibration.get("code_identity") != identity:
        calibration = {"code_identity": identity, "rounds": []}
        payload["calibration"] = calibration
    table = TASK_TABLE
    for round_index in range(2):
        if len(calibration["rounds"]) <= round_index:
            calibration["rounds"].append({name: asdict(task) for name, task in table.items()})
            write_atomic(path, payload)
        run_cells(
            cells_for(
                table,
                mode="calibration",
                seeds=DESIGN_SEEDS,
                arms=(*S_ARMS, "A-oracle", "B-oracle", "AB-oracle"),
            ),
            path,
            payload,
            workers=workers,
            threads=threads,
            identity=identity,
        )
        current = [r for r in payload["rows"] if r.get("code_identity") == identity]
        checks = {name: calibration_check(current, task) for name, task in table.items()}
        for name, check in checks.items():
            print(f"Calibration round {round_index + 1}: {name}: {json.dumps(check)}", flush=True)
        if all(check["status"] == "PASS" for check in checks.values()):
            calibration["frozen_task_table"] = {name: asdict(task) for name, task in table.items()}
            write_atomic(path, payload)
            return
        if round_index == 1 or any(check["status"] == "INCOMPLETE" for check in checks.values()):
            raise SystemExit("Calibration failed; no task table was frozen.")
        table = {
            name: replace(
                task,
                d=3 * task.d // 2 if checks[name]["increase_dimension"] else task.d,
                r=3 * task.r // 2
                if checks[name]["increase_dimension"] and name.startswith("t3")
                else task.r,
                primary_n=2 * task.primary_n
                if checks[name]["double_primary_n"]
                else task.primary_n,
            )
            for name, task in table.items()
        }


def tokens(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item for value in values for item in value.split(",")))


def parse_seeds(values: list[str]) -> tuple[int, ...]:
    seeds = []
    for value in tokens(values):
        first, sep, last = value.partition("-")
        seeds.extend(range(int(first), int(last) + 1) if sep else [int(first)])
    return tuple(dict.fromkeys(seeds))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", choices=("calibration", "gate"))
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--n-train", nargs="+")
    parser.add_argument("--seeds", nargs="+")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("results/ml_gate/g1.json"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1:
        parser.error("--workers and --threads must be positive")
    if (args.plan or args.smoke) and any((args.tasks, args.n_train, args.seeds, args.arms)):
        parser.error("A plan or smoke run cannot be combined with explicit cell selectors")
    identity = gate_code_identity()
    payload = load_results(args.out)
    kind = args.plan or ("smoke" if args.smoke else "explicit")
    table = TASK_TABLE
    try:
        ns = tuple(map(int, tokens(args.n_train or [])))
        seeds = parse_seeds(args.seeds or ["0"])
    except ValueError as err:
        parser.error(str(err))
    if not seeds or any(n not in TRAIN_SIZES for n in ns):
        parser.error(f"Provide nonempty seeds and choose N from {TRAIN_SIZES}")
    tasks = tokens(args.tasks or list(TASK_TABLE))
    arms = tokens(args.arms or list(ARMS))
    if unknown := (set(tasks) - TASK_TABLE.keys()) | (set(arms) - set(ARMS)):
        parser.error(f"Unknown tasks or arms: {sorted(unknown)}")
    if args.plan == "gate":
        calibration = payload.get("calibration", {})
        if calibration.get("code_identity") != identity or not calibration.get(
            "frozen_task_table"
        ):
            parser.error(
                "Run calibration successfully with the same --out and code before the gate"
            )
        table = {name: Task(**params) for name, params in calibration["frozen_task_table"].items()}
    elif args.smoke:
        table = {name: smoke_task(task) for name, task in table.items()}
    if payload.get("mode") != kind:
        payload["mode"] = kind
        write_atomic(args.out, payload)
    if args.plan == "calibration":
        run_calibration(args.out, payload, args.workers, args.threads, identity)
    else:
        cells = cells_for(
            {name: table[name] for name in tasks}, mode=kind, ns=ns, seeds=seeds, arms=arms
        )
        if not cells:
            parser.error("No applicable task/arm combinations")
        run_cells(
            cells, args.out, payload, workers=args.workers, threads=args.threads, identity=identity
        )


if __name__ == "__main__":
    main()
