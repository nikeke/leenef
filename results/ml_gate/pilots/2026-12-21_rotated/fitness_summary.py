"""Summarize mutation fitness and the paired decisions from eligible archives."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import run_fitness as s


def subgroups(rows):
    yield "All", rows
    for kind in ("turnedabs", "turnedwave"):
        yield kind, [r for r in rows if r["family"].startswith(kind + "_")]
    for level in s.f.fd.LEVELS:
        yield level, [r for r in rows if r["family"].endswith("_" + level)]
    for kind in ("turnedabs", "turnedwave"):
        for link in s.f.fd.LINKS:
            for level in s.f.fd.LEVELS:
                family = f"{kind}_{link}_{level}"
                yield family, [r for r in rows if r["family"] == family]


def diagnostics(rows):
    print("Subset | Rows | Flat R² | Frozen R² | Now R² | Next R² | Now evolved | Next evolved")
    for name, subset in subgroups(rows):
        arms = ("flat", *s.f.ARMS)
        scores = [mean(s.selected(row, arm)["second"] for row in subset) for arm in arms]
        evolved = [
            sum(row["choices"][a] in menu for row in subset) for a, menu in s.f.EVOLVED.items()
        ]
        print(
            " | ".join([name, str(len(subset)), *(f"{v:.6f}" for v in scores), *map(str, evolved)])
        )
    for arm in s.f.ARMS:
        counts = Counter(row["choices"][arm] for row in rows)
        print(f"{arm} final choices " + " ".join(f"{k}={counts[k]}" for k in s.f.MENUS[arm]))
    print(
        "Candidate | Ranking first MSE | Ranking final MSE | Final validation MSE | "
        "First test R² | Final test R² | Hidden correlation² | Replacements | Slots changed"
    )
    for name in s.f.NAMES:
        fits = [row["fits"][name] for row in rows]
        metrics = ("rank_first", "rank_second", "val_second", "first", "second", "alignment")
        means = [mean(fit[k] for fit in fits) for k in metrics]
        print(" | ".join([name, *(f"{v:.6f}" for v in means)]), end="")
        if name not in s.f.FIXED:
            paths = [[round_["winner"] for round_ in row["history"][name]] for row in rows]
            print(
                f" | {mean(sum(bool(v) for v in path) for path in paths):.3f}"
                f" | {mean(len(set(path) - {0}) for path in paths):.3f}",
                end="",
            )
        print()


def summarize(directory):
    verdicts = {}
    for stage, rows in s.read_stages(directory).items():
        seeds, outer = s.STAGES[stage]
        count = len(rows) // len(s.FAMILIES)
        print(f"{stage} {outer}, {count}/{len(seeds)} seeds")
        if not rows:
            print("Awaiting results")
            return
        print(f"Paired {s.CONFIDENCE:.0%} two-sided Student intervals across seed means")
        for arm in s.COMPARATORS:
            delta, low, high, wins = s.paired(rows, arm)
            interval = "unavailable" if low is None else f"[{low:+.6f}, {high:+.6f}]"
            print(f"Next vs {arm} {delta:+.6f} {interval}, wins {wins}/{count}")
        diagnostics(rows)
        if not s.complete(stage, rows):
            print("Incomplete, no decision")
            return
        verdicts[stage] = s.passing(stage, rows)
        print(f"{stage} verdict {'pass' if verdicts[stage] else 'fail'}")
    if "abs" in verdicts:
        print(
            f"Fourier replicated. Absolute-value robustness {'passed' if verdicts['abs'] else 'failed'}"
        )
    else:
        print("Fourier did not replicate. Absolute-value stage ineligible.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
