"""Report marginal-neuron fit scores and eligible paired 90% Student intervals."""

import argparse
from pathlib import Path
from statistics import mean

import run_addition as s


def show(rows, name, families, age, arms):
    subset = [row for row in rows if row["family"] in families]
    fits = [row["fits"][age] for row in subset]
    base = mean(fit["base"]["r2"] for fit in fits)
    diagnostics = (
        tuple(f"{mean(row[key] for row in subset):.6f}" for key in s.md.DIAGNOSTICS)
        if name in s.RINGS
        else ("-",) * len(s.md.DIAGNOSTICS)
    )
    print(
        name,
        f"{base:.6f}",
        *(f"{mean(fit[arm]['r2'] - fit['base']['r2'] for fit in fits):+.6f}" for arm in arms),
        *diagnostics,
    )


def report(rows, gentle):
    arms = tuple(arm for arm in s.addition.arms(gentle) if arm != "base")
    for age in s.AGE_KEYS:
        print(f"Age {age} base R² and mean change from base")
        print("group-or-task base", *arms, *s.md.DIAGNOSTICS)
        for group, families in s.GROUPS.items():
            show(rows, group, families, age, arms)
        if age in s.GATE_AGES:
            for family in s.t.ROTATED:
                show(rows, family, (family,), age, arms)
    n = len(rows) // len(s.md.FAMILIES)
    print(f"Rotated ages 4 and 12, {n} seed means, paired 90% Student intervals")
    routes = (*s.ROUTES, *s.HALF_ROUTES) if gentle else s.ROUTES
    for route in routes:
        for control in s.comparators(route):
            delta, low, high, wins = s.paired(rows, route, control)
            interval = "unavailable" if low is None else f"[{low:+.6f}, {high:+.6f}]"
            print(f"{route} vs {control} {delta:+.6f} {interval} wins {wins}/{n}")


def summarize(directory):
    stage_passes = {}
    for stage, rows in s.read_stages(directory).items():
        if not rows:
            print(f"Awaiting {stage}")
            return
        seeds, gentle = s.STAGES[stage]
        print(f"{stage} {len(rows) // len(s.md.FAMILIES)}/{len(seeds)} seeds")
        eligible = s.HALF_ROUTES if gentle else s.ROUTES
        print("Eligible routes", ", ".join(eligible))
        report(rows, gentle)
        if not s.complete(stage, rows):
            print("Incomplete, no decision")
            return
        stage_passes[stage] = s.passing(stage, rows)
        print("Stage passes", ", ".join(stage_passes[stage]) or "none")
    print("Independently confirmed routes", ", ".join(s.confirmed(stage_passes)) or "none")
    print("Protocol complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
