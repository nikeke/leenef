"""Verify and summarize the complete NS-2 paired panel."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median

from .analyze import _paired, _summary
from .common import atomic_write, read_results, row_key
from .pool_prune_panel import (
    CHUNK_SIZE,
    EVALUATION_SEEDS,
    FINALISTS,
    VAL_SIZE,
    Cell,
    _expected,
    _factors,
    _validate_rows,
    budget_control,
    evaluation_cells,
    finalist,
)


def summarize_dataset(path: Path, calibration: Path) -> dict:
    payload = read_results(path)
    manifest = payload["meta"]["ns2_manifest"]
    dataset = manifest["dataset"]
    if (
        dataset not in FINALISTS
        or manifest["stage"] != "run"
        or manifest["seeds"] != list(EVALUATION_SEEDS)
        or manifest["val_size"] != VAL_SIZE
        or manifest["chunk_size"] != CHUNK_SIZE
    ):
        raise ValueError(f"{path}: not a registered NS-2 evaluation panel")
    shared = {
        k: v for k, v in manifest.items() if k not in ("stage", "seeds", "calibration_sha256")
    }
    budget = budget_control(calibration, shared)
    if (
        manifest["calibration_sha256"] != budget["calibration_sha256"]
        or budget != payload["meta"]["budget_control"]
    ):
        raise ValueError(f"{path}: budget control differs from pinned calibration")

    cells = evaluation_cells(budget["width"])
    rows = _validate_rows(path, manifest, _expected(manifest, cells), complete=True)
    by_cell = {
        cell: {
            seed: rows[row_key(_factors(dataset, cell, VAL_SIZE, CHUNK_SIZE), seed)]
            for seed in EVALUATION_SEEDS
        }
        for cell in cells
    }
    mlp = cells[0]
    target = finalist(dataset)
    random_pool = replace(target, method="random_pool")
    budget_cell = Cell.unpruned("patch", budget["width"])
    eigensolves = [
        solve
        for cell, seed_rows in by_cell.items()
        if cell.family == "global" and cell.method == "residual"
        for row in seed_rows.values()
        for solve in row["eigensolves"]
    ]

    def values(cell: Cell, metric: str) -> dict[int, float]:
        return {seed: row[metric] for seed, row in by_cell[cell].items()}

    def contrast(lhs: Cell, rhs: Cell, *, inference: bool = False) -> dict:
        effect = _paired(
            values(lhs, "test_accuracy"), values(rhs, "test_accuracy"), inference=inference
        )
        time_ratio = median(
            by_cell[lhs][s]["wall_time_s"] / by_cell[rhs][s]["wall_time_s"]
            for s in EVALUATION_SEEDS
        )
        return {"lhs": vars(lhs), "rhs": vars(rhs), **effect, "median_fit_time_ratio": time_ratio}

    return {
        "dataset": dataset,
        "manifest": manifest,
        "budget": budget,
        "row_count": len(rows),
        "pHd_subspace_solves": len(eigensolves),
        "pHd_subspace_not_converged": sum(not solve["converged"] for solve in eigensolves),
        "primary": {
            "proposal": contrast(target, random_pool, inference=True),
            "budget": contrast(target, budget_cell, inference=True),
        },
        "mlp": contrast(target, mlp, inference=True),
        "cells": [
            {
                **vars(cell),
                "test_accuracy": _summary(list(values(cell, "test_accuracy").values())),
                "val_accuracy": _summary(list(values(cell, "val_accuracy").values())),
                "median_fit_time_s": median(values(cell, "wall_time_s").values()),
                "max_peak_rss_mb": max(values(cell, "peak_rss_mb").values()),
                "inference_tensor_bytes": sorted(
                    set(values(cell, "inference_tensor_bytes").values())
                ),
                "inference_scalars": sorted(set(values(cell, "inference_scalars").values())),
            }
            for cell in cells
        ],
        "secondary": [
            contrast(cell, comparator)
            for cell in cells
            if cell.method == "residual"
            for comparator in dict.fromkeys(
                (
                    replace(cell, method="random_pool"),
                    Cell.unpruned(cell.family, cell.width),
                    Cell.unpruned(cell.family, cell.pool_width),
                    mlp,
                    *([replace(cell, rounds=1)] if cell.rounds == 3 else []),
                )
            )
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fashion", nargs=2, type=Path, required=True, metavar=("RESULT", "CALIBRATION")
    )
    parser.add_argument(
        "--cifar", nargs=2, type=Path, required=True, metavar=("RESULT", "CALIBRATION")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    panels = [summarize_dataset(*pair) for pair in (args.fashion, args.cifar)]
    if [panel["dataset"] for panel in panels] != list(FINALISTS):
        parser.error("provide the Fashion-MNIST and CIFAR-10 files in the requested order")
    if len({panel["manifest"]["identity"] for panel in panels}) != 1:
        parser.error("NS-2 panels have different code identities")
    lower_bounds = [test["lower_95"] for p in panels for test in p["primary"].values()]
    passed = all(lower > 0 for lower in lower_bounds)
    atomic_write(args.out, {"gate_passed": passed, "panels": panels})
    for panel in panels:
        budget = panel["budget"]
        status = (
            "time-matched in calibration" if budget["matched"] else "under budget in calibration"
        )
        print(f"{panel['dataset']} budget control: patch width {budget['width']}, {status}")
        print(
            f"{panel['dataset']} pHd subspace solves: "
            f"{panel['pHd_subspace_not_converged']}/{panel['pHd_subspace_solves']} did not converge"
        )
        for name, result in {**panel["primary"], "mlp": panel["mlp"]}.items():
            print(
                f"{panel['dataset']} {name}: {100 * result['mean']:+.3f} pp "
                f"(one-sided 95% lower bound {100 * result['lower_95']:+.3f} pp), "
                f"median fit-time ratio {result['median_fit_time_ratio']:.2f}"
            )
    print(f"NS-2 joint gate: {'pass' if passed else 'fail'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
