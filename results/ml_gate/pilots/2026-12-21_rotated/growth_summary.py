"""Paired clean prediction and turnover diagnostics on eligible seeds."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import run_growth as r
from scipy.stats import t


def load(path):
    archive = json.loads(path.read_text())
    if archive["config"]["source_hashes"] != r.hashes():
        raise ValueError("source hashes differ")
    identity = r.gate_code_identity()
    rows = [row for row in archive["rows"] if row["code_identity"] == identity]
    keys = {(row["seed"], row["family"], row["n"]) for row in rows}
    expected = {(seed, f, r.u.N) for seed in r.SEEDS for f in r.FAMILIES}
    if not rows or not keys <= expected or len(rows) != len(keys):
        raise ValueError("empty, duplicate or unexpected cells")
    print(f"{len(rows)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    return rows


def paired(rows, left, right):
    by_seed = defaultdict(list)
    for row in rows:
        fits = row["fits"]
        by_seed[row["seed"]].append(fits[left]["r2"] - fits[right]["r2"])
    assert set(by_seed) == set(r.SEEDS)
    delta = list(map(mean, by_seed.values()))
    m = mean(delta)
    half = t.ppf(0.95, len(delta) - 1) * stdev(delta) / math.sqrt(len(delta))
    omit = [(sum(delta) - d) / (len(delta) - 1) for d in delta]
    print(
        f"{left}-{right} {m:+.8f} [{m - half:+.8f}, {m + half:+.8f}] median {median(delta):+.8f} positive {sum(d > 0 for d in delta)} omit {min(omit):+.8f} to {max(omit):+.8f}"
    )
    return m - half


def summarize(rows):
    def group(names):
        return [row for row in rows if row["family"] in names]

    print("target", *r.ARMS)
    for f in r.FAMILIES:
        sub = group((f,))
        if sub:
            print(f, *(f"{mean(row['fits'][arm]['r2'] for row in sub):.8f}" for arm in r.ARMS))
            if f in r.u.BETWEEN:
                print(
                    "  nearest",
                    *(
                        f"{mean(mean(row['fits'][arm]['nearest_r2']) for row in sub):.6f}"
                        for arm in r.ARMS
                    ),
                )
    between, aligned = group(r.u.BETWEEN), group(r.u.ALIGNED)
    for name, sub in (("Between", between), ("Aligned", aligned)):
        if not sub:
            continue
        print(name, "arm, mean, min, training loss / initial, accepted per round, fallback slots")
        for arm in r.ARMS:
            fits = [row["fits"][arm] for row in sub]
            scores = [fit["r2"] for fit in fits]
            loss = mean(
                row["fits"][arm]["train_objective"] / row["fits"]["initial"]["train_objective"]
                for row in sub
            )
            print(
                f"{arm} {mean(scores):.8f} {min(scores):.7f} {loss:.6f}",
                f"{mean(mean(f['accepted']) for f in fits):.3f}" if arm != "initial" else "-",
                sum(f.get("fallback", 0) for f in fits),
            )
    if len(rows) != len(r.SEEDS) * len(r.FAMILIES):
        print("Incomplete sample, no decisions")
        return
    print("Between")
    initial = paired(between, "gain", "initial")
    fresh = paired(between, "gain", "fresh")
    paired(between, "mutate", "fresh")
    paired(between, "gain", "mutate")
    guided = paired(between, "guided", "gain")
    shuffled = paired(between, "guided", "shuffled")
    phd = paired(between, "phd", "fresh")
    print("Aligned")
    retain = paired(aligned, "gain", "initial")
    print("Intermediate wave, then peak")
    wave = paired(group(("wave_between",)), "frequency", "mutate")
    peak = paired(group(("peak_between",)), "gain", "frequency")
    print(
        "Gain screen",
        min(initial, fresh) > 0 and retain > -0.01,
        "guidance",
        min(guided, shuffled) > 0,
        "pHd",
        phd > 0,
        "wave",
        wave > 0,
        "peak",
        peak > 0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(load(parser.parse_args().path))
