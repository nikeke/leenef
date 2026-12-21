"""Paired prediction summaries for the tree-free covariance pilot."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import run_weight as u

T95_19 = 1.729132812
MARGIN = 0.001


def value(row, k, arm):
    if arm == "direct":
        return row["direct"]["r2"]
    return row["metrics"][str(k)][arm]["r2"]


def paired(rows, k, left, right, ref_k=None):
    ref_k = ref_k or k
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(value(row, k, left) - value(row, ref_k, right))
    delta = list(map(mean, by_seed.values()))
    estimate = mean(delta)
    se = stdev(delta) / math.sqrt(len(delta))
    wins = sum(value(row, k, left) > value(row, ref_k, right) for row in rows)
    print(f"{k}/{left} minus {ref_k}/{right}: {estimate:+.7f} SE {se:.7f} wins {wins}/{len(rows)}")
    return estimate, se, delta


def screen(rows):
    if len(rows) != 140:
        print("Incomplete primary group, no decision")
        return
    d, se, delta = paired(rows, 32, "poly", "tree")
    lo, hi = d - T95_19 * se, d + T95_19 * se
    omit = [(sum(delta) - v) / 19 for v in delta]
    print("90% interval", lo, hi, "leave-one-seed-out range", min(omit), max(omit))
    control = [
        paired(rows, 32, "poly", arm)[0] for arm in ("plain", "direct", "gram", "gram_poly")
    ]
    paired(rows, 32, "gram", "plain")
    for width in u.WIDTHS[:-1]:
        paired(rows, 32, "poly", "poly", width)
    criterion = lo > -MARGIN and min(control[:2]) > 0
    print("Operational screen", "pass" if criterion else "fail")
    if any(not row["list_size"] for row in rows):
        print("Covariance-only screen inconclusive: missing tree")
    for f in u.PRIMARY:
        group = [row for row in rows if row["family"] == f]
        print(f, *(f"{mean(value(row, 32, a) for row in group):.7f}" for a in (*u.ARMS, "direct")))


def describe(rows, name, n):
    counts = Counter(row["list_size"] for row in rows)
    print(name, n, len(rows), "list sizes", dict(counts))
    print("width and means", *u.ARMS, "direct")
    for k in u.WIDTHS:
        print(k, *(f"{mean(value(row, k, a) for row in rows):.7f}" for a in (*u.ARMS, "direct")))
        if name == "primary" and n == 4000:
            print("  arm median minimum >=.95 negative max_condition eigenvalue_floors ranks")
            for a in (*u.ARMS, "direct"):
                scores = [value(row, k, a) for row in rows]
                ds = [
                    row["diagnostics"][str(k)][a]
                    for row in rows
                    if a != "direct" and (a != "tree" or row["list_size"])
                ]
                print(
                    f"  {a} {median(scores):.7f} {min(scores):.7f}",
                    sum(v >= 0.95 for v in scores),
                    sum(v < 0 for v in scores),
                    max((d["condition"] for d in ds), default=None),
                    sum(d["floored"] for d in ds),
                    dict(Counter(d["rank"] for d in ds)),
                )
    available = [row for row in rows if row["list_size"]]
    if available and len(available) != len(rows):
        print(
            "Available tree pairs at 32, n and mean difference",
            len(available),
            mean(value(row, 32, "poly") - value(row, 32, "tree") for row in available),
        )
    if name == "primary" and n == 4000:
        screen(rows)
    elif len(rows) == len(u.SEEDS) * (len(u.PRIMARY) if name == "primary" else 1):
        paired(rows, 32, "poly", "tree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    archive = json.loads(parser.parse_args().path.read_text())
    if u.hashes() != archive["config"]["source_hashes"]:
        raise ValueError("source hashes differ")
    identity = u.gate_code_identity()
    rows = [row for row in archive["rows"] if row["code_identity"] == identity]
    keys = {(row["family"], row["seed"], row["n"]) for row in rows}
    expected = {(f, s, n) for f in (*u.PRIMARY, *u.CONTROLS) for s in u.SEEDS for n in u.p.SIZES}
    if len(keys) != len(rows) or not keys <= expected or not rows:
        raise ValueError("empty, duplicate or unexpected cells")
    print(f"{len(keys)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    for name in ("primary", *u.CONTROLS):
        group = u.PRIMARY if name == "primary" else (name,)
        for n in u.p.SIZES:
            subset = [row for row in rows if row["family"] in group and row["n"] == n]
            if subset:
                describe(subset, name, n)


if __name__ == "__main__":
    main()
