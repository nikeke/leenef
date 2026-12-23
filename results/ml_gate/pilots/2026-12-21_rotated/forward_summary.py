"""Summarize the forward-selection pilot using its registered stage decisions."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import run_forward as s


def breakdown(rows):
    groups = {"Primary": s.fd.PRIMARY, "Transfer": s.fd.TRANSFER}
    groups.update({family: (family,) for family in s.RINGS})
    groups.update(
        {
            f"Primary {suffix}": tuple(
                family for family in s.fd.PRIMARY if family.endswith("_" + suffix)
            )
            for suffix in s.fd.LEVELS
        }
    )
    subsets = {
        name: [row for row in rows if row["family"] in families]
        for name, families in groups.items()
    }
    print("Mean clean test R²")
    print(
        "Group | Rows | Now first | Now second | Next first | Next second | "
        + " | ".join(s.GROUPS)
        + " | Flat | Shuffle"
    )
    for name, subset in subsets.items():
        averages = []
        for choice in ("now", "next"):
            averages.append(mean(row["fits"][row[choice]]["first"] for row in subset))
            averages.append(mean(s.second_score(row, choice) for row in subset))
        averages.extend(
            mean(s.second_score(row, arm) for row in subset) for arm in (*s.GROUPS, "flat")
        )
        averages.append(mean(row["shuffle"] for row in subset))
        print(" | ".join([name, str(len(subset)), *(f"{value:.6f}" for value in averages)]))
    print("Validation choices by group")
    print("Group | Selector | " + " | ".join(s.GROUPS))
    for name, subset in subsets.items():
        for choice, label in (("now", "Now"), ("next", "Next"), ("shuffle_next", "Shuffle")):
            counts = Counter(row[choice] for row in subset)
            print(" | ".join([name, label, *(str(counts[arm]) for arm in s.GROUPS)]))


def summarize(directory):
    stage_passes = {}
    for stage, rows in s.read_stages(directory).items():
        if not rows:
            print(f"Awaiting {stage}")
            return
        seeds, outer = s.STAGES[stage]
        count = len(rows) // len(s.fd.FAMILIES)
        print(f"{stage} {outer}, {count}/{len(seeds)} seeds")
        breakdown(rows)
        print(
            f"Primary, {count} seed means, paired two-sided {s.CONFIDENCE:.0%} Student intervals"
        )
        for arm in s.COMPARATORS:
            delta, low, high, wins = s.paired(rows, arm)
            interval = "unavailable" if low is None else f"[{low:+.6f}, {high:+.6f}]"
            print(f"Next vs {arm} {delta:+.6f} {interval} wins {wins}/{count}")
        if not s.complete(stage, rows):
            print("Incomplete, no decision")
            return
        stage_passes[stage] = s.passing(stage, rows)
        verdict = "pass" if stage_passes[stage] else "fail"
        print(f"{stage} verdict {verdict}")
    if "abs" in stage_passes:
        print(
            "Fourier replicated. Absolute-value robustness "
            + ("passed" if stage_passes["abs"] else "failed")
        )
    else:
        print("Fourier did not replicate. Absolute-value stage ineligible.")
    print("Protocol complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
