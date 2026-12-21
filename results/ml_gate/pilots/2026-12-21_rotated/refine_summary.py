"""Compare clean prediction errors by paired seed, keeping the hidden control separate."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import run_refine as runner

p, r = runner.p, runner.r


def score(row, arm):
    k, _, name = arm.partition("/")
    return (row["metrics"][k][name] if name else row["metrics"][k])["r2"]


def show(rows, arm, baseline):
    values = []
    contrasts = defaultdict(list)
    for row in rows:
        value = score(row, arm)
        values.append(value)
        contrasts[row["seed"]].append(value - score(row, baseline))
    diff = list(map(mean, contrasts.values()))
    se = stdev(diff) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")
    wins = sum(score(row, arm) > score(row, baseline) for row in rows)
    print(
        f"{arm:15s} {mean(values):10.5f} {median(values):9.5f} {min(values):12.5f}"
        f" {sum(v >= 0.95 for v in values):4d} {sum(v < 0 for v in values):4d}"
        f" {wins:4d} {mean(diff):10.5f} {se:10.5f}"
    )


def summarize(rows, hidden):
    print("hidden" if hidden else "3D", rows[0]["n"], len(rows))
    print(
        "arm             mean      median       min          .95  neg wins  paired mean delta and SE vs 4/select"
    )
    for a in ("degree2", "best", "direct", *(f"{k}/{a}" for k in r.K for a in r.ARMS)):
        show(rows, a, "4/select")
    if hidden:
        return
    for k in map(str, r.K):
        info = [row["diagnostics"][k] for row in rows if row["list_size"]]
        print(
            k,
            "steps",
            Counter(i["step"] for i in info),
            "cov floors",
            sum(i["cov_floored"] for i in info),
        )
        if not info:
            continue
        for arm in ("joint", "free"):
            print(
                k,
                arm,
                "ranks",
                Counter(i[arm]["rank"] for i in info),
                "max condition",
                max(i[arm]["condition"] for i in info),
            )
        for arm in ("select", "tree"):
            hits = [row["metrics"][k][arm].get("axis_cos", 0) >= 0.99 for row in rows]
            print(
                k,
                arm,
                "axis hits",
                sum(hits),
                "R2 >= .95 without axes",
                sum(
                    not hit and score(row, f"{k}/{arm}") >= 0.95
                    for hit, row in zip(hits, rows, strict=True)
                ),
            )
        print(k, "within width vs select, then vs direct")
        for arm in ("tangent", "tree"):
            show(rows, f"{k}/{arm}", f"{k}/select")
            show(rows, f"{k}/{arm}", "direct")
        for other in ("unweighted", "fixed", "anchored"):
            print(k, "tangent vs", other)
            show(rows, f"{k}/tangent", f"{k}/{other}")
    print("32 vs 4 probes")
    for arm in ("select", "tangent", "tree", "free"):
        show(rows, f"32/{arm}", f"4/{arm}")
    print("Post hoc contrasts for the 32-probe fits")
    for a, baseline in (
        ("32/free", "direct"),
        ("32/free", "32/plain"),
        ("32/free", "32/tree"),
        ("32/plain", "direct"),
    ):
        print("vs", baseline)
        show(rows, a, baseline)
    missed = [row for row in rows if row["metrics"]["32"]["select"].get("axis_cos", 0) < 0.99]
    if missed:
        values = [score(row, "32/free") for row in missed]
        print(
            "32/free on missed axis matches: count, mean, minimum",
            len(values),
            mean(values),
            min(values),
        )
    for family in p.FAMILIES[:-1]:
        group = [row for row in rows if row["family"] == family]
        if group:
            print(
                family,
                "means (select4, tangent4, tree4, tangent32, tree32, free32, direct)",
                *(
                    f"{mean(score(row, a) for row in group):.5f}"
                    for a in (
                        "4/select",
                        "4/tangent",
                        "4/tree",
                        "32/tangent",
                        "32/tree",
                        "32/free",
                        "direct",
                    )
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    archive = json.loads(parser.parse_args().path.read_text())
    if runner.hashes() != archive["config"]["source_hashes"]:
        raise ValueError("source hashes differ")
    identity = runner.gate_code_identity()
    rows = [row for row in archive["rows"] if row["code_identity"] == identity]
    keys = {(row["family"], row["seed"], row["n"]) for row in rows}
    expected = {(f, s, n) for f in p.FAMILIES for s in runner.SEEDS for n in p.SIZES}
    if len(keys) != len(rows) or not keys <= expected or not rows:
        raise ValueError("empty, duplicate or unexpected cells")
    print(f"{len(keys)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    if keys != expected:
        print("Partial archive. Seed means can cover different families.")
    print("list sizes", Counter(row["list_size"] for row in rows))
    for hidden in (False, True):
        for n in p.SIZES:
            subset = [
                row for row in rows if row["n"] == n and (row["family"] == "hidden") == hidden
            ]
            if subset:
                summarize(subset, hidden)


if __name__ == "__main__":
    main()
