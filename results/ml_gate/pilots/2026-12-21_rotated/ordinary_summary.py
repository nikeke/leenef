"""Paired seed means for the analytical and ordinary-neuron reference pilot."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import run_ordinary as u
from scipy.stats import t


def record(row, m):
    return row["exact"] if m == "exact" else row["fits"][str(m)]


def value(row, m, arm):
    return record(row, m)["r2"][arm]


def paired(rows, m, left, right, other=None):
    other = m if other is None else other
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(value(r, m, left) - value(r, other, right))
    delta = list(map(mean, by_seed.values()))
    assert len(delta) == len(u.SEEDS)
    avg = mean(delta)
    half = t.ppf(0.95, len(delta) - 1) * stdev(delta) / math.sqrt(len(delta))
    omit = [(sum(delta) - d) / (len(delta) - 1) for d in delta]
    absolute = mean(abs(d) for values in by_seed.values() for d in values)
    print(
        f"{m}/{left} minus {other}/{right} {avg:+.7f} [{avg - half:+.7f}, {avg + half:+.7f}] median {median(delta):+.7f} positive {sum(d > 0 for d in delta)} zero {delta.count(0)} omit {min(omit):+.7f} to {max(omit):+.7f} mean absolute cell change {absolute:.7f}"
    )
    return avg - half, avg + half


def describe(name, rows, m):
    arms = u.PROBE_ARMS if m == "exact" else u.ARMS
    print(name, m, len(rows), *(f"{mean(value(r, m, a) for r in rows):.7f}" for a in arms))
    changed = [r for r in rows if (diag := record(r, m)["selection"])["gram"] != diag["fitted"]]
    better = sum(value(r, m, "pick_v") > value(r, m, "freeze") for r in changed)
    print(
        "  changed",
        len(changed),
        "better",
        better,
        "negative",
        sum(value(r, m, "pick_v") < 0 for r in rows),
    )


def summary(rows, name, families):
    if not rows:
        return
    poly = name == "polynomial"
    complete = len(rows) == len(u.SEEDS) * len(families)
    primary = max(u.REFS)
    print(name, *u.ARMS)
    if poly:
        describe(name, rows, "exact")
    for m in u.REFS:
        describe(name, rows, m)
        if poly:
            print(
                "  mean relative errors A G V",
                *(
                    f"{mean(record(r, m)[k] for r in rows):.7f}"
                    for k in ("map_error", "gram_error", "covariance_error")
                ),
            )
            if complete:
                lo, hi = paired(rows, m, "pick_v", "pick_v", "exact")
                if m == primary:
                    print("within .01", lo > -0.01 and hi < 0.01)
    if complete and not poly and name != "controls":
        gaps = {
            ref: paired(rows, primary, "pick_v", ref)[0]
            for ref in ("full_v", "pick_g", "freeze", "ref_ridge", "ridge", "light")
        }
        paired(rows, primary, "freeze", "pick_g")
        paired(rows, primary, "full_v", "full_g")
        print(
            "overall",
            min(gaps["full_v"], gaps["pick_g"]) > 0,
            "changed choice",
            min(gaps["freeze"], gaps["pick_g"]) > 0,
        )
    for family in families:
        subset = [r for r in rows if r["family"] == family]
        if subset:
            describe(family, subset, primary)


def eligible(path):
    archive = json.loads(path.read_text())
    if archive["config"]["source_hashes"] != u.hashes():
        raise ValueError("source hashes differ")
    identity = u.gate_code_identity()
    rows = [r for r in archive["rows"] if r["code_identity"] == identity]
    keys = {(r["seed"], r["panel"], r["family"], r["n"]) for r in rows}
    expected = {
        (seed, panel, f, u.N)
        for seed in u.SEEDS
        for panel, group in (("polynomial", u.old.VARIED), ("ordinary", u.neurons.FAMILIES))
        for f in group
    }
    if not rows or not keys <= expected or len(keys) != len(rows):
        raise ValueError("empty, duplicate or unexpected cells")
    print(f"{len(keys)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    rows = eligible(parser.parse_args().path)
    for name, families in (
        ("polynomial", u.old.VARIED),
        ("aligned", u.ALIGNED),
        ("between", u.BETWEEN),
        ("controls", u.CONTROLS),
    ):
        subset = [r for r in rows if r["family"] in families]
        summary(subset, name, families)


if __name__ == "__main__":
    main()
