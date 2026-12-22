"""Summarize paired clean prediction errors and block selection on eligible seeds."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import run_space as u

T95_19 = 1.729132812


def value(row, arm):
    return row["metrics"][arm]["r2"]


def paired(rows, left, right):
    by_seed = defaultdict(list)
    wins = 0
    for row in rows:
        delta = value(row, left) - value(row, right)
        wins += delta > 0
        by_seed[row["seed"]].append(delta)
    diffs = list(map(mean, by_seed.values()))
    avg = mean(diffs)
    half = T95_19 * stdev(diffs) / math.sqrt(len(diffs))
    leave = [(sum(diffs) - d) / (len(diffs) - 1) for d in diffs]
    print(
        f"{left}-{right} {avg:+.7f} [{avg - half:+.7f}, {avg + half:+.7f}] wins {wins}/{len(rows)} omit {min(leave):+.7f} to {max(leave):+.7f}"
    )
    return avg - half


def blocks(rows, method):
    exact = 0
    omitted, extra = [], []
    for row in rows:
        mask = row["selection"][method]
        active = row["true_mask"]
        exact += mask == active
        sizes = (4, 9, 1, 16, 4, 25, 10) if row["family"] == "hidden" else (3, 5, 1, 7, 3, 9, 6)
        omitted.append(
            sum(power for i, power in enumerate(row["fractions"]) if not (mask >> i) & 1)
        )
        extra.append(sum(size for i, size in enumerate(sizes) if ((mask & ~active) >> i) & 1))
    return f"{exact}/{len(rows)} omit {mean(omitted):.7f} extra {mean(extra):.3f}"


def describe(name, rows):
    changed = [r for r in rows if r["selection"]["gram"] != r["selection"]["fitted"]]
    print(name, len(rows), *(f"{mean(value(r, a) for r in rows):.7f}" for a in u.s.ARMS))
    print(
        "  G",
        blocks(rows, "gram"),
        "V",
        blocks(rows, "fitted"),
        "changed",
        len(changed),
        "better",
        sum(value(r, "pick_v") > value(r, "freeze") for r in changed),
    )
    if name == "hidden":
        print("  mean unseen", mean(r["unseen"] for r in rows))


def screen(group, rows):
    print("arm minimum, >=.95, negative")
    for arm in u.s.ARMS:
        scores = [value(row, arm) for row in rows]
        print(arm, min(scores), sum(v >= 0.95 for v in scores), sum(v < 0 for v in scores))
    print(
        "max condition raw and weighted",
        max(r["design"]["condition"] for r in rows),
        max(r["selection"]["weighted"]["condition"] for r in rows),
    )
    lower = {
        a: paired(rows, "pick_v", a)
        for a in ("full_v", "freeze", "pick_g", "poly", "plain", "direct")
    }
    paired(rows, "freeze", "pick_g")
    paired(rows, "full_v", "full_g")
    if group == "varied":
        print(
            "subset vs full",
            lower["full_v"] > 0,
            "improved selection",
            min(lower["freeze"], lower["pick_g"]) > 0,
        )
    else:
        print("portability to original", lower["poly"] > -0.001)


def summarize(path):
    archive = json.loads(path.read_text())
    if archive["config"]["source_hashes"] != u.hashes():
        raise ValueError("source hashes differ")
    identity = u.gate_code_identity()
    rows = [row for row in archive["rows"] if row["code_identity"] == identity]
    keys = {(row["seed"], row["n"], row["family"]) for row in rows}
    expected = {(seed, n, f) for seed in u.SEEDS for n in u.SIZES for f in u.FAMILIES}
    if not rows or not keys <= expected or len(keys) != len(rows):
        raise ValueError("empty, duplicate or unexpected cells")
    print(f"{len(keys)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    for n in u.SIZES:
        print(n, *u.s.ARMS)
        for group, families in (
            ("varied", u.VARIED),
            ("original", u.OLD),
            ("controls", u.CONTROLS),
        ):
            subset = [r for r in rows if r["n"] == n and r["family"] in families]
            if not subset:
                continue
            if group != "controls":
                describe(group, subset)
                if n == 4000 and len(subset) == len(u.SEEDS) * len(families):
                    screen(group, subset)
            for family in families:
                sub = [r for r in subset if r["family"] == family]
                if sub:
                    describe(family, sub)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(parser.parse_args().path)
