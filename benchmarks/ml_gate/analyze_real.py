"""Summarize G2 results and evaluate the preregistered paired contrasts."""

import argparse
import math
import statistics
from pathlib import Path

from . import gate_code_identity
from .analyze_gate import Comparison, arm_scores, paired_comparison
from .real_data import ARMS, DATASETS, GATE_SEEDS, IMAGE_LOADERS, OUT
from .run_gate import load_results

NO_HARM_WIDTHS = (1000, 2000, 4000)


def registered_rows(rows: list[dict], identity: str) -> list[dict]:
    out = []
    seen = set()
    splits = {}
    raw_data = {}
    for row in rows:
        if (
            row.get("code_identity") != identity
            or row.get("dataset") not in DATASETS
            or row.get("seed") not in GATE_SEEDS
            or row.get("arm") not in ARMS
            or row["config"]["smoke"]
        ):
            continue
        dataset, seed, arm = row["dataset"], row["seed"], row["arm"]
        key = (dataset, seed, arm)
        if key in seen:
            raise ValueError(f"Duplicate G2 result row (dataset, seed, arm): {key}")
        seen.add(key)
        metadata = row["dataset_metadata"]
        if splits.setdefault((dataset, seed), metadata) != metadata:
            raise ValueError(f"Dataset metadata differs between arms for {dataset}, seed {seed}")
        if raw_data.setdefault(dataset, metadata["raw_hashes"]) != metadata["raw_hashes"]:
            raise ValueError(f"Raw dataset hashes differ across seeds for {dataset}")
        out.append(row)
    return out


def criteria(rows: list[dict]) -> list[tuple[str, str, str, Comparison]]:
    out = []
    for dataset in DATASETS:
        subset = [row for row in rows if row["dataset"] == dataset]
        margin = 0.001 if dataset in IMAGE_LOADERS else 0.005

        def add(label: str, arm: str, baseline: str, **kwargs) -> None:
            contrast = paired_comparison(
                subset, arm, baseline, GATE_SEEDS, score_key="test_score", **kwargs
            )
            out.append((label, dataset, f"{arm} vs {baseline}", contrast))

        add("PASS-2x", "A-4000", "S-8000", superiority=0.0)
        for width in NO_HARM_WIDTHS:
            add("NO-HARM", f"A-{width}", f"S-{width}", margin=margin)
        for width in (*NO_HARM_WIDTHS, 8000):
            add("Matched width", f"A-{width}", f"S-{width}")
        add("Attribution", "A-4000", "C-4000")
    return out


def verdict(items: list[tuple[str, str, str, Comparison]]) -> str:
    width = [c.status for label, _, _, c in items if label == "PASS-2x"]
    harm = [c.status for label, _, _, c in items if label == "NO-HARM"]
    if "INCOMPLETE" in (*width, *harm):
        return "INCOMPLETE"
    return "GO" if width.count("PASS") >= 3 and all(c == "PASS" for c in harm) else "NO-GO"


def print_tables(rows: list[dict]) -> None:
    for dataset in DATASETS:
        subset = [row for row in rows if row["dataset"] == dataset]
        classification = dataset in IMAGE_LOADERS
        scale = 100 if classification else 1
        unit = "accuracy (%)" if classification else "R²"
        print(f"\n{dataset} — test {unit} mean ± SE (n)")
        print(f"{'Arm':<10} {'Test score':>24}  Accepted updates by seed")
        for arm in ARMS:
            scores = arm_scores(subset, arm, "test_score")
            values = [scale * score for score in scores.values()]
            n = len(values)
            if not n:
                continue
            se = f"{statistics.stdev(values) / math.sqrt(n):.4f}" if n > 1 else "—"
            summary = f"{statistics.mean(values):.4f} ± {se} ({n})"
            updates = {
                row["seed"]: row["n_accepted_updates"] for row in subset if row["arm"] == arm
            }
            by_seed = ", ".join(f"{s}:{updates[s]}" for s in sorted(scores))
            print(f"{arm:<10} {summary:>24}  {by_seed}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=OUT)
    args = parser.parse_args()
    if not args.path.is_file():
        parser.error(f"Result file not found: {args.path}")
    try:
        rows = registered_rows(load_results(args.path)["rows"], gate_code_identity())
    except ValueError as err:
        parser.error(str(err))
    print_tables(rows)
    items = criteria(rows)
    print()
    for label, dataset, contrast, result in items:
        detail = f"n={result.n}"
        if result.mean is not None:
            scale = 100 if dataset in IMAGE_LOADERS else 1
            unit = " pp" if dataset in IMAGE_LOADERS else " R²"
            detail += (
                f", Δ={scale * result.mean:+.4f}{unit} "
                f"[{scale * result.lower:+.4f}, {scale * result.upper:+.4f}]"
            )
        print(f"{label:<14} {dataset:<14} {contrast:<19} {result.status:<12} {detail}")
    print(f"\nG2 verdict: {verdict(items)}")


if __name__ == "__main__":
    main()
