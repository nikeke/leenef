"""Summarize stopping decisions on paired seeds. Never select models here."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import run_stopping as s
import torch
from scipy.stats import t


def load(path):
    archive = json.loads(path.read_text())
    if any(archive["config"][key] != value for key, value in s.config().items()):
        raise ValueError("config or source hashes differ")
    identity = s.r.gate_code_identity()
    rows = [row for row in archive["rows"] if row["code_identity"] == identity]
    keys = {(row["seed"], row["family"], row["n"]) for row in rows}
    expected = {(seed, family, s.u.N) for seed in s.SEEDS for family in s.FAMILIES}
    if not rows or not keys <= expected or len(rows) != len(keys):
        raise ValueError("empty, duplicate or unexpected cells")
    decisions = s.screen(torch.tensor([row["partial_f"] for row in rows], dtype=torch.float64))
    for j, row in enumerate(rows):
        fits = row["fits"]
        assert set(fits) == set(s.ARMS)
        assert len(row["partial_f"]) == s.g.ROUNDS
        assert len(row["validation_mse"]) == len(row["validation_margins"]) == s.g.ROUNDS + 1
        assert all(math.isfinite(v) for v in row["validation_margins"] + row["validation_mse"])
        earliest = next(i for i, gap in enumerate(row["validation_margins"]) if gap <= 0)
        assert fits["validate"]["generation"] == earliest
        for key in ("raw_hashes", "processed_hashes"):
            assert {"x", "y", "truth", "test", "scales", "calibration"} <= row["dataset_metadata"][
                key
            ].keys()
        for arm, gen in s.FIXED.items():
            assert fits[arm]["generation"] == gen
        for arm, picks in decisions.items():
            assert fits[arm]["generation"] == picks[j].item()
        assert fits["split"]["generation"] == s.g.ROUNDS
        for arm, fit in fits.items():
            gen = fit["generation"]
            assert 0 <= gen <= s.g.ROUNDS and math.isfinite(fit["r2"])
            if gen == 0:
                assert fit == fits["initial"]
            if gen == s.g.ROUNDS:
                assert fit == fits["split" if arm in ("split", "validate") else "twelve"]
    print(f"{len(rows)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    return rows


def paired(rows, left, right):
    data = defaultdict(list)
    for row in rows:
        fits = row["fits"]
        data[row["seed"]].append(fits[left]["r2"] - fits[right]["r2"])
    assert set(data) == set(s.SEEDS)
    delta = list(map(mean, data.values()))
    m = mean(delta)
    half = t.ppf(0.95, len(delta) - 1) * stdev(delta) / math.sqrt(len(delta))
    print(f"{left}-{right} {m:+.8f} [{m - half:+.8f}, {m + half:+.8f}]")
    return m - half


def counts(rows, arm):
    return Counter(row["fits"][arm]["generation"] for row in rows)


def summarize(rows):
    groups = dict(
        Aligned=s.u.ALIGNED,
        Between=s.u.BETWEEN,
        **s.BLENDS,
        **{name: (name,) for name in s.u.CONTROLS},
    )
    subsets = {
        name: [row for row in rows if row["family"] in families]
        for name, families in groups.items()
    }
    print("family", *s.ARMS)
    for name in (*s.FAMILIES, "Aligned", "Between", *s.BLENDS):
        sub = subsets[name] if name in subsets else [row for row in rows if row["family"] == name]
        if sub:
            print(name, *(f"{mean(row['fits'][arm]['r2'] for row in sub):.8f}" for arm in s.ARMS))
    if len(rows) != len(s.SEEDS) * len(s.FAMILIES):
        print("Incomplete sample, no decisions")
        return
    for name, sub in subsets.items():
        print(name, "withholding cost")
        paired(sub, "split", "twelve")
        paired(sub, "validate", "split")
        paired(sub, "stop", "start")
    aligned, between = subsets["Aligned"], subsets["Between"]
    for arm in ("start", "stop", "validate"):
        print(arm, "zero, mean chosen generation, batches inspected, histogram")
        for name, sub in subsets.items():
            c = counts(sub, arm)
            inspected = [
                s.g.ROUNDS if arm == "validate" else min(s.g.ROUNDS, k + 1) for k in c.elements()
            ]
            print(
                name,
                f"{c[0]}/{len(sub)} {mean(c.elements()):.3f} {mean(inspected):.3f}",
                sorted(c.items()),
            )
        starts = {row["seed"] for row in aligned if row["fits"][arm]["generation"] > 0}
        print("Aligned seeds with any turnover", len(starts), "of", len(s.SEEDS))
        protected = paired(aligned, arm, "initial") > -0.00001
        protected &= counts(aligned, arm)[0] >= 0.95 * len(aligned)
        print("Between")
        improvement = paired(between, arm, "initial") > 0
        retained = paired(between, arm, "twelve") > -0.0005
        weak = True
        for name in s.BLENDS:
            print(name)
            for other in ("initial", "twelve"):
                weak &= paired(subsets[name], arm, other) > -0.00005
        print(
            arm, "protection and retention", protected and improvement and retained, "graded", weak
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(load(parser.parse_args().path))
