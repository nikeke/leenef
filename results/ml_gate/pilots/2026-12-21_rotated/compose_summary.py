"""Paired prediction and survival summaries for the composition pilot."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import run_compose as t
import torch
from scipy.stats import t as student

c, u = t.c, t.u
GROUPS = dict(Shared=t.SHARED, Rotated=t.ROTATED, Aligned=u.ALIGNED, Between=u.BETWEEN)


def load(path):
    archive = json.loads(path.read_text())
    if any(archive["config"][k] != v for k, v in t.config().items()):
        raise ValueError("config or source hashes differ")
    identity = t.r.gate_code_identity()
    rows = [row for row in archive["rows"] if row["code_identity"] == identity]
    keys = {(row["seed"], row["family"], row["n"]) for row in rows}
    expected = {(seed, family, u.N) for seed in t.SEEDS for family in t.FAMILIES}
    if not rows or not keys <= expected or len(keys) != len(rows):
        raise ValueError("empty, duplicate or unexpected cells")
    stats = torch.tensor([row["partial_f"] for row in rows], dtype=torch.float64)
    passed = t.s.screen(stats[:, None])["start"] > 0
    for row, go in zip(rows, passed.tolist(), strict=True):
        assert row["passed"] == go
        assert set(row["fits"]) == set(c.ARMS)
        for key in ("raw_hashes", "processed_hashes"):
            hashes = row["dataset_metadata"][key]
            assert {
                "x",
                "y",
                "test",
                "truth",
                "calibration",
                "hidden_weights",
                "rotation",
            } <= hashes.keys()
            assert all(len(h) == 64 for h in hashes.values())
        for arm, fit in row["fits"].items():
            assert 0 <= fit["deep"] <= (c.CORE if arm in c.DEEP else 0)
            assert len(fit["model_hash"]) == 64
            assert math.isfinite(fit["r2"]) and math.isfinite(fit["train_objective"])
    print(f"{len(rows)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    return rows


def score(row, arm, guard=False):
    return row["fits"][arm if not guard or row["passed"] else "initial"]["r2"]


def paired(rows, left, right, guard=False):
    data = defaultdict(list)
    for row in rows:
        data[row["seed"]].append(score(row, left, guard) - score(row, right, guard))
    assert set(data) == set(t.SEEDS)
    delta = list(map(mean, data.values()))
    m = mean(delta)
    half = student.ppf(0.95, len(delta) - 1) * stdev(delta) / math.sqrt(len(delta))
    print(
        f"{left}-{right} {m:+.7f} [{m - half:+.7f}, {m + half:+.7f}] positive {sum(d > 0 for d in delta)}"
    )
    return m - half


def summarize(rows):
    subsets = {name: [r for r in rows if r["family"] in group] for name, group in GROUPS.items()}
    print("family N", *c.ARMS, "started, then nonzero counts and mean deep by", *c.DEEP)
    for name in (*t.FAMILIES, *GROUPS):
        sub = subsets[name] if name in subsets else [r for r in rows if r["family"] == name]
        if not sub:
            continue
        counts = [[row["fits"][a]["deep"] for row in sub] for a in c.DEEP]
        print(
            name,
            len(sub),
            *(f"{mean(score(row, a) for row in sub):.7f}" for a in c.ARMS),
            sum(row["passed"] for row in sub),
            *(f"{sum(k > 0 for k in group)}/{mean(group):.3f}" for group in counts),
        )
    if len(rows) != len(t.SEEDS) * len(t.FAMILIES):
        print("Incomplete sample, no decisions")
        return
    for name, sub in subsets.items():
        starts = {r["seed"] for r in sub if r["passed"]}
        batches = 1 + (c.g.ROUNDS - 1) * mean(r["passed"] for r in sub)
        print(name, "seeds with any start", len(starts), "mean batches", batches)
        for a in ("whole", "parts"):
            print(a, "route dependence", paired(sub, a, "plain_" + a) > 0)
        print(name, "cost of split and locking")
        paired(sub, "free3", "free")
        paired(sub, "locked", "free3")
        print(
            "guarded",
            *(f"{a}={mean(score(r, a, True) for r in sub):.7f}" for a in ("locked", *c.DEEP)),
        )
        if name == "Aligned":
            for a in ("whole", "parts"):
                paired(sub, a, "initial", True)
            continue
        for a in ("whole", "parts"):
            locked = paired(sub, a, "locked")
            null = paired(sub, a, "null_" + a)
            free = paired(sub, a, "free")
            if name == "Between":
                print(a, "transfer", free > -0.01)
            else:
                print(
                    a, "supervised", min(locked, null) > 0, "budget", min(locked, null, free) > 0
                )
        print("parts advantage", paired(sub, "parts", "whole") > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(load(parser.parse_args().path))
