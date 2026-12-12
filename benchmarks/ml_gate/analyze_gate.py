"""Summarize G1 results and evaluate the preregistered paired contrasts."""

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from . import gate_code_identity
from .coupled import ARMS, S_ARMS
from .tasks import TASK_TABLE, Task

GATE_SEEDS = tuple(range(10))
DESIGN_SEEDS = (100, 101)
T_CRITICAL_95 = (
    12.706204736174694,
    4.302652729911275,
    3.1824463052837078,
    2.7764451051977934,
    2.5705818356363146,
    2.4469118511449786,
    2.364624251592784,
    2.306004135204166,
    2.2621571627982,
    2.228138851986274,
    2.200985160091639,
    2.1788128296672284,
    2.1603686564627913,
    2.144786687917804,
    2.131449545559776,
    2.1199052992212546,
    2.1098155778333156,
    2.1009220402410382,
    2.0930240544083087,
    2.085963447265864,
    2.0796138447276795,
    2.0738730679040254,
    2.0686576104190486,
    2.0638985616280245,
    2.0595385527532972,
    2.0555294386428735,
    2.0518305164802846,
    2.0484071417952454,
    2.045229642132703,
    2.0422724563012378,
)


@dataclass(frozen=True)
class Comparison:
    status: str
    mean: float | None = None
    lower: float | None = None
    upper: float | None = None
    n: int = 0


def t_critical_95(df: int) -> float:
    if not isinstance(df, int) or not 1 <= df <= len(T_CRITICAL_95):
        raise ValueError(f"95% Student-t quantile requires df in 1–30; got {df}")
    return T_CRITICAL_95[df - 1]


def task_key(row: dict) -> tuple:
    return row.get("task"), tuple(sorted(row.get("task_params", {}).items()))


def row_key(row: dict) -> tuple:
    return (*task_key(row), row.get("n_train"), row.get("seed"), row.get("arm"))


def duplicate_row_error(row: dict) -> ValueError:
    return ValueError(f"Duplicate result row (task, task_params, N, seed, arm): {row_key(row)}")


def reject_duplicate_rows(rows: list[dict]) -> None:
    seen = set()
    for row in rows:
        key = row_key(row)
        if key in seen:
            raise duplicate_row_error(row)
        seen.add(key)


def arm_scores(rows: list[dict], arm: str | None, key: str) -> dict[int, float]:
    scores = {}
    for row in rows:
        score = row.get(key)
        if row.get("arm") == arm and isinstance(score, (int, float)) and math.isfinite(score):
            if row["seed"] in scores:
                raise duplicate_row_error(row)
            scores[row["seed"]] = score
    return scores


def paired_comparison(
    rows: list[dict],
    arm: str | None,
    baseline: str | None,
    seeds: tuple[int, ...],
    *,
    superiority: float | None = None,
    margin: float | None = None,
    score_key: str = "test_r2",
) -> Comparison:
    x, y = arm_scores(rows, arm, score_key), arm_scores(rows, baseline, score_key)
    delta = [x[s] - y[s] for s in seeds if s in x and s in y]
    n = len(delta)
    if n < 2 or n != len(seeds):
        return Comparison("INCOMPLETE", n=n)

    mean = statistics.mean(delta)
    half = t_critical_95(n - 1) * statistics.stdev(delta) / math.sqrt(n)
    lo, hi = float(mean - half), float(mean + half)
    status = "REPORTED"
    if superiority is not None:
        if mean >= superiority and lo > 0:
            status = "PASS"
        else:
            status = "FAIL" if hi < superiority else "INCONCLUSIVE"
    elif margin is not None:
        status = "PASS" if lo > -margin else "FAIL" if hi < -margin else "INCONCLUSIVE"
    return Comparison(status, mean, lo, hi, n)


def best_validation(rows: list[dict], arms: tuple[str, ...], seeds: tuple[int, ...]) -> str | None:
    means = {}
    for arm in arms:
        scores = arm_scores(rows, arm, "validation_r2")
        if not all(seed in scores for seed in seeds):
            return None
        means[arm] = statistics.mean(scores[s] for s in seeds)
    return max(means, key=means.get)


def task_rows(rows: list[dict], task: Task, n: int) -> list[dict]:
    params = asdict(task)
    return [
        row
        for row in rows
        if row.get("task") == task.name
        and row.get("n_train") == n
        and row.get("task_params") == params
    ]


def calibration_check(rows: list[dict], task: Task) -> dict:
    subset = task_rows(rows, task, task.primary_n)
    single = best_validation(subset, S_ARMS, DESIGN_SEEDS)
    target, baselines = (
        ("A-oracle", (single,))
        if task.name.startswith("t1")
        else ("B-oracle", (single,))
        if task.name.startswith("t2")
        else ("AB-oracle", (single, "A-oracle"))
    )
    if single is None:
        return {"status": "INCOMPLETE", "S*": single}
    means = {}
    for arm in (target, *baselines):
        scores = arm_scores(subset, arm, "test_r2")
        if not all(seed in scores for seed in DESIGN_SEEDS):
            return {"status": "INCOMPLETE", "S*": single}
        means[arm] = statistics.mean(scores[s] for s in DESIGN_SEEDS)
    gap = means[target] - max(means[arm] for arm in baselines)
    oracle_r2 = means[target]
    return {
        "status": "PASS" if gap >= 0.15 and oracle_r2 >= 0.7 else "FAIL",
        "S*": single,
        "headroom": gap,
        "oracle_r2": {target: oracle_r2},
        "increase_dimension": gap < 0.15,
        "double_primary_n": oracle_r2 < 0.7,
    }


def criteria(rows: list[dict], table: dict[str, Task]) -> list[tuple[str, str, str, Comparison]]:
    out = []
    for task in table.values():
        subset = task_rows(rows, task, task.primary_n)
        single = best_validation(subset, S_ARMS, GATE_SEEDS)
        better = best_validation(subset, ("A", "B"), GATE_SEEDS)

        def add(criterion: str, arm: str, baseline: str | None, **kwargs) -> None:
            out.append(
                (
                    criterion,
                    task.name,
                    f"{arm} vs {baseline or 'unselected'}",
                    paired_comparison(subset, arm, baseline, GATE_SEEDS, **kwargs),
                )
            )

        if task.name.startswith("t1"):
            add("PASS-A", "A", single, superiority=0.10)
            add("Attribution", "A", "B", superiority=0.05)
        elif task.name.startswith("t2"):
            add("PASS-B", "B", single, superiority=0.10)
            add("Attribution", "B", "A", superiority=0.05)
        else:
            for baseline in (single, "A", "B"):
                add("PASS-U", "AB", baseline, superiority=0.05)
            add("Attribution", "AB", "A+B")
        if not task.name.startswith("t3"):
            add("PASS-U (no loss)", "AB", better, margin=0.02)
        for arm in ("A", "B", "AB"):
            add("NO-HARM", arm, "S-1000", margin=0.02)
        for arm in ("B", "AB"):
            add("Cross-fit", f"{arm}-loo", arm, margin=0.02)
        for arm in ("B-e-lo", "B-e-hi"):
            add("Energy", arm, "B")
        add("Belief smoothness", "B-smooth", "B")
    return out


def overall(items: list[Comparison]) -> str:
    statuses = {item.status for item in items}
    for status in ("FAIL", "INCOMPLETE", "INCONCLUSIVE"):
        if status in statuses:
            return status
    return "PASS" if items else "INCOMPLETE"


def print_tables(rows: list[dict]) -> None:
    groups = {}
    for row in rows:
        groups.setdefault(task_key(row), []).append(row)
    for (task, params), subset in groups.items():
        multiple_variants = sum(name == task for name, _ in groups) > 1
        label = f"{task} ({dict(params)})" if multiple_variants else task
        ns = sorted({r["n_train"] for r in subset})
        print(f"\n{label} — test R² mean ± SE (n)")
        print(f"{'Arm':<12}" + "".join(f"{n:>23}" for n in ns))
        for arm in ARMS:
            samples = [
                list(arm_scores([r for r in subset if r["n_train"] == n], arm, "test_r2").values())
                for n in ns
            ]
            if any(samples):
                columns = []
                for sample in samples:
                    if len(sample) >= 2:
                        se = statistics.stdev(sample) / math.sqrt(len(sample))
                        columns.append(f"{statistics.mean(sample):.4f} ± {se:.4f} ({len(sample)})")
                    elif sample:
                        columns.append(f"{sample[0]:.4f} ± — (1)")
                    else:
                        columns.append("—")
                print(f"{arm:<12}" + "".join(f"{column:>23}" for column in columns))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.path.read_text())
    identity = gate_code_identity()
    rows = [
        row
        for row in payload.get("rows", [])
        if row.get("code_identity") == identity
        and isinstance(row.get("task"), str)
        and isinstance(row.get("n_train"), int)
        and isinstance(row.get("seed"), int)
    ]
    try:
        reject_duplicate_rows(rows)
    except ValueError as err:
        parser.error(str(err))
    calibration = payload.get("calibration", {})
    table = TASK_TABLE
    if calibration.get("code_identity") == identity:
        for i, round_table in enumerate(calibration.get("rounds", []), 1):
            print(f"\nCalibration headroom — round {i}")
            for params in round_table.values():
                task = Task(**params)
                print(
                    f"{task.name} (N={task.primary_n}, d={task.d}, r={task.r}): "
                    f"{json.dumps(calibration_check(rows, task))}"
                )
        if calibration.get("frozen_task_table"):
            table = {
                name: Task(**params) for name, params in calibration["frozen_task_table"].items()
            }
    if payload.get("mode") == "smoke":
        table_rows = [row for row in rows if row.get("config", {}).get("smoke")]
        print_tables(table_rows)
        print("\nGate: INCOMPLETE (smoke rows are not eligible)")
        return
    gate_rows = [
        row
        for row in rows
        if not row.get("config", {}).get("smoke") and row.get("seed") not in DESIGN_SEEDS
    ]
    table_rows = [
        row
        for task in table.values()
        for n in sorted({r["n_train"] for r in gate_rows})
        for row in task_rows(gate_rows, task, n)
    ]
    print_tables(table_rows)
    if payload.get("mode") == "calibration":
        initial = (calibration.get("rounds") or [{}])[-1]
        print_tables(
            [
                row
                for params in initial.values()
                for row in task_rows(rows, Task(**params), params["primary_n"])
                if row["seed"] in DESIGN_SEEDS
            ]
        )
    checks = criteria(gate_rows, table)
    print("\nPrimary paired contrasts (95% t intervals)")
    for criterion, task, contrast, item in checks:
        stats = (
            ""
            if item.mean is None
            else f"; Δ={item.mean:+.4f} [{item.lower:+.4f}, {item.upper:+.4f}]"
        )
        print(f"{criterion} {task} {contrast}: {item.status} (n={item.n}{stats})")
    gate = overall([item for key, _, _, item in checks if key in ("PASS-A", "PASS-B", "NO-HARM")])
    unified = overall([item for key, _, _, item in checks if key.startswith("PASS-U")])
    print(f"\nGate: {'GO (PASS)' if gate == 'PASS' else gate}; unified rule: {unified}")


if __name__ == "__main__":
    main()
