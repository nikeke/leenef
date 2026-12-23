"""Create a concise, reproducible handoff from the frozen joint run."""

import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import run_joint as run
from scipy.stats import t as student

RUN = Path(".research-runs/joint/frozen").resolve()
settings, stages = run.inspect(RUN)


def interval(gaps):
    delta = mean(gaps)
    half = student.ppf(0.95, len(gaps) - 1) * stdev(gaps) / math.sqrt(len(gaps))
    return delta, delta - half, delta + half, sum(gap > 0 for gap in gaps), len(gaps)


def grouped_gaps(rows, left, right, family=None):
    by_seed = defaultdict(list)
    for row in rows:
        if family is None or row["family"] == family:
            if left == "flat49":
                lval = row["flat49_r2"]
            else:
                lval = run.synthetic_metric(row, left)["test_r2"]
            if right == "flat49":
                rval = row["flat49_r2"]
            else:
                rval = run.synthetic_metric(row, right)["test_r2"]
            by_seed[row["seed"]].append(lval - rval)
    return interval([mean(values) for values in by_seed.values()])


def summary_line(label, gaps):
    delta, lo, hi, wins, n = gaps
    print(f"{label:<50} {delta:+.5f} [{lo:+.5f}, {hi:+.5f}] {wins:2d}/{n}")


print(f"freeze={settings['environment']['git_head']} identity={settings['identity']}")
print("paired R2 differences: mean [two-sided 90% Student interval] wins/seed")
family_names = tuple(dict.fromkeys(row["family"] for row in stages["first"]))
for contrast_name, contrast in run.CONTRASTS.items():
    print(f"\n{contrast_name}")
    for stage in ("first", "repeat"):
        rows = stages[stage]
        summary_line(f"{stage} all", run.paired(rows, contrast))
        for family in family_names:
            summary_line(f"{stage} {family}", run.paired(rows, contrast, family=family))

print("\nDescriptive joint contrasts: Joint Post8 - Joint Frozen; each joint bank - flat49")
for stage in ("first", "repeat", "transfer"):
    rows = stages[stage]
    for label, left, right in (
        ("post8.joint - frozen.joint", "post8.joint", "frozen.joint"),
        ("frozen.joint - flat49", "frozen.joint", "flat49"),
        ("post8.joint - flat49", "post8.joint", "flat49"),
    ):
        summary_line(f"{stage} {label}", grouped_gaps(rows, left, right))
    families = (
        ("turnedabs_wave_v0", "turnedabs_fold_v0")
        if stage == "transfer"
        else ("turnedwave_wave_v0", "turnedwave_fold_v0")
    )
    for family in families:
        for label, left, right in (
            ("post8.joint - frozen.joint", "post8.joint", "frozen.joint"),
            ("frozen.joint - flat49", "frozen.joint", "flat49"),
            ("post8.joint - flat49", "post8.joint", "flat49"),
        ):
            summary_line(f"{stage} {family} {label}", grouped_gaps(rows, left, right, family))

print("\nTask means: selected methods (mean test R2; count >.9; count <=0)")
for stage in ("first", "repeat", "transfer"):
    rows = stages[stage]
    print(f"{stage}")
    families = (
        ("turnedabs_wave_v0", "turnedabs_fold_v0")
        if stage == "transfer"
        else ("turnedwave_wave_v0", "turnedwave_fold_v0")
    )
    for family in (None, *families):
        group = rows if family is None else [row for row in rows if row["family"] == family]
        label = "all" if family is None else family
        metrics = {
            "frozen.guided": [
                run.synthetic_metric(row, "frozen.guided")["test_r2"] for row in group
            ],
            "post8.guided": [
                run.synthetic_metric(row, "post8.guided")["test_r2"] for row in group
            ],
            "during8.guided": [
                run.synthetic_metric(row, "during8.guided")["test_r2"] for row in group
            ],
            "post32.guided": [
                run.synthetic_metric(row, "post32.guided")["test_r2"] for row in group
            ],
            "frozen.joint": [
                run.synthetic_metric(row, "frozen.joint")["test_r2"] for row in group
            ],
            "post8.joint": [run.synthetic_metric(row, "post8.joint")["test_r2"] for row in group],
            "flat49": [row["flat49_r2"] for row in group],
        }
        for name, values in metrics.items():
            print(
                f"  {label:<22} {name:<16} {mean(values):.5f} "
                f"{sum(value > 0.9 for value in values):3d} {sum(value <= 0 for value in values):3d}"
            )

print("\nHousing descriptive table (means, medians, ranges; paired wins/ties)")
rows = stages["housing"]
methods = (
    "bank.ridge",
    "bank.ridge_path",
    "bank.guided",
    "joint",
    "coordinates.ridge_path",
    "linear",
    "flat32",
    "flat256",
)
for name in methods:
    values = [run.housing_metric(row, name)["test_r2"] for row in rows]
    print(
        f"{name:<24} {mean(values):.5f} {median(values):.5f} "
        f"[{min(values):.5f}, {max(values):.5f}]"
    )
print("Housing paired differences: mean, median, range, wins/ties")
for left, right in run.HOUSING_CONTRASTS:
    gaps = [
        run.housing_metric(row, left)["test_r2"] - run.housing_metric(row, right)["test_r2"]
        for row in rows
    ]
    print(
        f"{left:<19} - {right:<23} {mean(gaps):+.5f} {median(gaps):+.5f} "
        f"[{min(gaps):+.5f}, {max(gaps):+.5f}] "
        f"{sum(gap > 0 for gap in gaps)}/{len(gaps)} wins; {sum(gap == 0 for gap in gaps)} ties"
    )

print("\nSolve and fit costs")
print(f"per-task ranking counts={run.FIT_COUNTS}")
for category in ("banking", "guided", "joint"):
    if category == "banking":
        arm_keys = ("post8", "during8", "post32")
    else:
        arm_keys = (
            ("frozen", "post8", "during8", "post32")
            if category == "guided"
            else ("frozen", "post8")
        )
    time_rows = []
    for stage in ("first", "repeat"):
        time_rows.extend({row["seed"]: row["timing"] for row in stages[stage]}.values())
    avg = {}
    for arm in arm_keys:
        values = [timing[category][arm] for timing in time_rows]
        if isinstance(values[0], dict):
            avg[arm] = {
                key: mean(timing[category][arm][key] for timing in time_rows) for key in values[0]
            }
        else:
            avg[arm] = mean(values)
    print(f"mean {category} seconds per six-task seed batch, first/repeat average={avg}")
