"""Report eligible graph stages using paired two-sided 90% Student intervals."""

import argparse
from pathlib import Path
from statistics import mean

import run_graph as s


def show(rows, name, families, strides):
    subset = [row for row in rows if row["family"] in families]
    print(
        name,
        len(subset),
        *(f"{mean(row['fits'][arm]['r2'] for row in subset):.6f}" for arm in s.arms(strides)),
    )


def report(rows, strides):
    print("group n", *s.arms(strides))
    for group, families in s.GROUPS.items():
        show(rows, group, families, strides)
    print("family n", *s.arms(strides))
    for family in (*s.t.SHARED, *s.t.ROTATED):
        show(rows, family, [family], strides)
    for group, families in s.GROUPS.items():
        print(group)
        subset = [row for row in rows if row["family"] in families]

        def contrast(left, right, right_score="r2"):
            m, low, high, wins = s.paired(subset, families, left, right, right_score)
            baseline = right if right_score == "r2" else f"{right} stripped"
            print(f"{left} vs {baseline} {m:+.6f} [{low:+.6f}, {high:+.6f}] wins {wins}")

        for stride in strides:
            shallow, recursive = f"shallow_{stride}", f"recursive_{stride}"
            contrast(recursive, "free")
            contrast(recursive, shallow)
            contrast(shallow, "free")
            contrast(recursive, recursive, "plain_r2")
            for arm in (shallow, recursive):
                fits = [row["fits"][arm] for row in subset]
                print(
                    arm,
                    *(f"{key}={mean(fit[key] for fit in fits):.3f}" for key in s.COUNTS),
                    f"fraction_with_depth_at_least_two={mean(f['depth_two'] > 0 for f in fits):.3f}",
                )
        if len(strides) == 2:
            contrast("recursive_6", "recursive_2")


def summarize(directory):
    stage = "first"
    visited = []
    while stage:
        visited.append(stage)
        path = directory / f"{stage}.json"
        if not path.exists():
            s.reject_extra(directory, visited)
            print(f"Awaiting {stage}")
            return
        rows = s.load(path, stage)["rows"]
        seeds, strides = s.STAGES[stage]
        print(stage, len(rows), "rows")
        if len(rows) != len(seeds) * len(s.t.FAMILIES):
            s.reject_extra(directory, visited)
            print("Incomplete, no decision")
            return
        report(rows, strides)
        print("Rotated benefit and Between tolerance met", {k: s.passes(rows, k) for k in strides})
        stage = s.following(stage, rows)
    s.reject_extra(directory, visited)
    print("Protocol complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
