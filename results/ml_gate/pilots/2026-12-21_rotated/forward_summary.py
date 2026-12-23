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


def diagnostics(rows):
    """Compare choices to a hindsight bound, never used to make a decision."""
    primary = [r for r in rows if r["family"] in s.fd.PRIMARY]
    transfer = [r for r in rows if r["family"] in s.fd.TRANSFER]
    groups = {
        "Primary": primary,
        "Transfer": transfer,
        "Turned wave": [r for r in transfer if r["family"].startswith("turnedwave_")],
        "Linear fold v0": [r for r in primary if r["family"] == "linear_fold_v0"],
    }
    for link in s.fd.LINKS:
        for level in s.fd.LEVELS:
            suffix = f"{link}_{level}"
            groups[suffix] = [r for r in primary if r["family"].endswith(suffix)]
    print("Post hoc diagnostics, final test R² and squared correlation with the hidden coordinate")
    print(
        "Subset | Now | Next | Flat | Best of five on test | Next alignment | Next quadratic count"
    )
    for name, subset in groups.items():
        scores = [mean(s.second_score(r, arm) for r in subset) for arm in ("now", "next", "flat")]
        scores.append(mean(max(f["second"] for f in r["fits"].values()) for r in subset))
        scores.append(mean(r["fits"][r["next"]]["alignment"] for r in subset))
        count = sum(r["next"] == "quadratic" for r in subset)
        print(" | ".join([name, *(f"{v:.6f}" for v in scores), f"{count}/{len(subset)}"]))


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
        diagnostics(rows)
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
