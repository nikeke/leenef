"""Reproduce the rotated pilot tables, keeping incomplete groups visible."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import pilot as p

from benchmarks.ml_gate import gate_code_identity

ARMS = (
    "degree2",
    "best",
    "clean_energy",
    "energy",
    "corrected",
    "probe1",
    "probe4",
    "probe10",
    "probe32",
    "tensor",
    "direct",
)


def summarize(rows):
    def scores(key):
        return [r["metrics"][key]["r2"] for r in rows]

    def axis_hit(r, key):
        hits = [(c["axis_cos"] or 0) >= 0.99 for c in r["candidates"]]
        if key == "any":
            return any(hits)
        i = r["chosen"][key]
        return i is not None and hits[i]

    def counts(fn, keys):
        return " ".join(str(sum(fn(r, key) for r in rows)) for key in keys)

    print("  list sizes", dict(sorted(Counter(len(r["candidates"]) for r in rows).items())))
    print("  R2", " ".join(f"{median(scores(k)):.4f}" for k in ARMS))
    available = [
        r for r in rows if any(c["mse"][2] <= 0.1 * r["teacher_power"][2] for c in r["candidates"])
    ]
    print("  cubic", counts(lambda r, k: r["metrics"][k]["cubic_nmse"] <= 0.1, ARMS))
    print(
        "  available",
        len(available),
        "conditional successes (list arms)",
        *(sum(r["metrics"][k]["cubic_nmse"] <= 0.1 for r in available) for k in ARMS[1:-1]),
    )
    print("  negative", counts(lambda r, k: r["metrics"][k]["r2"] < 0, ARMS))
    print(
        "  above quadratic",
        counts(lambda r, k: r["metrics"][k]["r2"] > r["metrics"]["degree2"]["r2"], ARMS),
    )
    if rows[0]["family"] != "hidden":
        print("  axes (any, then selectors)", counts(axis_hit, ("any", *ARMS[2:-1])))
    if all(r["supplied"] for r in rows):
        print(
            "  supplied",
            counts(lambda r, k: r["supplied"][str(k)]["selected"] == r["family"][-1], p.PROBES),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    data = json.loads(parser.parse_args().path.read_text())
    for path in (Path(p.__file__), Path(p.solver.__file__)):
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != data["config"]["source_hashes"][path.name]
        ):
            raise ValueError(f"stale pilot source: {path.name}")
    identity = gate_code_identity()
    rows = [r for r in data["rows"] if r["code_identity"] == identity]
    if not rows:
        raise ValueError("no matching rows")
    keys = {(r["family"], r["seed"], r["n"]) for r in rows}
    expected = {(f, s, n) for f in p.FAMILIES for s in p.SEEDS for n in p.SIZES}
    if len(keys) != len(rows) or not keys <= expected:
        raise ValueError("duplicate or unexpected cells")
    print(f"{len(rows)}/{len(expected)} eligible, {len(data['rows']) - len(rows)} stale")
    print("arms", *ARMS)
    for family in p.FAMILIES:
        for n in p.SIZES:
            subset = [r for r in rows if r["family"] == family and r["n"] == n]
            print(family, n, len(subset))
            if subset:
                summarize(subset)
    # Post hoc paired counts. These pool related teachers, not independent draws.
    for n in p.SIZES:
        subset = [r for r in rows if r["n"] == n and r["family"] != "hidden"]
        if not subset:
            continue
        print("post hoc 3D", n, len(subset))
        summarize(subset)
        print(
            "  direct above best",
            sum(r["metrics"]["direct"]["r2"] > r["metrics"]["best"]["r2"] for r in subset),
        )
        print(
            "  selected best",
            *(
                sum(
                    r["chosen"][k] is not None and r["chosen"][k] == r["chosen"]["best"]
                    for r in subset
                )
                for k in ARMS[2:-1]
            ),
        )
        pairs = [r for r in subset if r["supplied"]]
        print(
            "  supplied pairs",
            len(pairs),
            *(
                sum(r["supplied"][str(k)]["selected"] == r["family"][-1] for r in pairs)
                for k in p.PROBES
            ),
        )
        for k in ("1", "4"):
            gaps = [
                r["normalized_min_probe_gap"][k] for r in subset if r["normalized_min_probe_gap"]
            ]
            if gaps:
                print("  gap", k, min(gaps), median(gaps))
    print("rejected roots", sum(r["diagnostics"]["rejected_roots"] for r in rows))
    print("median enumeration ms", 1000 * median(r["diagnostics"]["seconds"] for r in rows))
    print("minimum R2", {k: min(r["metrics"][k]["r2"] for r in rows) for k in ARMS})


if __name__ == "__main__":
    main()
