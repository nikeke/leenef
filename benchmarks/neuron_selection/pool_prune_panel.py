"""NS-2: fit a small layer from residual-directed candidate pools."""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import Tensor, nn

from benchmarks.sl_clean.baselines.mlp import MLPConfig, fit_mlp_on_split
from benchmarks.sl_clean.datasets import DatasetBundle, load_dataset
from leenef import NEFLayer, solve_from_normal_equations
from leenef.encoders import make_encoders
from leenef.selection import (
    phd_bases,
    prune_from_stats,
    residual_moments,
    sample_directions_from_bases,
)

from .common import (
    ALPHAS,
    IMAGE_SHAPES,
    LOOP_ALPHA,
    Results,
    Split,
    accumulate,
    encoder_kwargs,
    keyed_rng,
    make_layer,
    make_split,
    read_results,
    reset_peak_rss,
    row_key,
    stats,
)
from .growth_panel import _patch_proposals, _residual

STRATEGIES = {"global": "hypersphere", "patch": "receptive_field"}
POOL_WIDTHS = {1000: 4000, 5000: 10000}
FINALISTS = {"FashionMNIST": "global", "CIFAR10": "patch"}
RANDOM_LADDER = (1000, 3000, 5000, 8000, 10000)
CALIBRATION_SEEDS = (100, 101, 102)
EVALUATION_SEEDS = tuple(range(10, 20))
VAL_SIZE = 10000
CHUNK_SIZE = 4096
MLP_CONFIG = MLPConfig(
    depth=2,
    width=1024,
    activation="relu",
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=128,
    epochs=50,
    patience=5,
)


@torch.no_grad()
def accuracy(model: nn.Module, x: Tensor, y: Tensor, chunk_size: int) -> float:
    correct = sum(
        int((model(x_batch).argmax(dim=1) == labels).sum())
        for x_batch, labels in zip(x.split(chunk_size), y.split(chunk_size), strict=True)
    )
    return correct / len(y)


@torch.no_grad()
def _validation_decoder(layer: NEFLayer, x: Tensor, y: Tensor, chunk_size: int) -> dict:
    weights = torch.stack(
        [solve_from_normal_equations(*stats(layer), alpha=(a, "trace")) for a in ALPHAS],
        dim=1,
    ).to(layer.decoders)
    correct = torch.zeros(len(ALPHAS), dtype=torch.long)
    for x_batch, labels in zip(x.split(chunk_size), y.split(chunk_size), strict=True):
        prediction = (layer.encode(x_batch) @ weights.flatten(1)).reshape(
            len(x_batch), len(ALPHAS), layer.d_out
        )
        correct += (prediction.argmax(dim=-1) == labels[:, None]).sum(dim=0)
    best = len(ALPHAS) - 1 - int(correct.flip(0).argmax())
    layer.decoders.copy_(weights[:, best])
    return {"alpha": ALPHAS[best], "val_accuracy": int(correct[best]) / len(y)}


@torch.no_grad()
def fit_nef(
    split: Split,
    *,
    family: str,
    method: str,
    width: int,
    pool_width: int,
    rounds: int,
    seed: int,
    image_shape: tuple[int, int],
    chunk_size: int,
) -> tuple[NEFLayer, dict]:
    if method not in ("residual", "random_pool", "random_width"):
        raise ValueError(f"unknown NEF method: {method}")
    if method == "random_width":
        if rounds != 0 or pool_width != width:
            raise ValueError("unpruned models must use zero rounds and no larger pool")
    elif rounds < 1 or pool_width <= width:
        raise ValueError(
            "pool-and-prune requires positive rounds and pool width above final width"
        )

    start = perf_counter()
    strategy = STRATEGIES[family]
    layer = make_layer(split, width, strategy, image_shape, keyed_rng(seed, "pool"))
    survivors = []
    eigensolves = []
    mean = split.x_fit.mean(dim=0) if method == "residual" else None
    proposal_kwargs = encoder_kwargs(strategy, image_shape)
    # Random pools do not need a decoder or statistics before the first expansion.
    if method != "random_pool":
        accumulate(layer, split, chunk_size)
    for generation in range(1, rounds + 1):
        proposal_rng = keyed_rng(seed, "proposal", generation)
        n_new = pool_width - width
        if method == "random_pool" or family == "patch":
            directions = make_encoders(
                n_new, layer.d_in, strategy=strategy, rng=proposal_rng, **proposal_kwargs
            )
        if method == "residual":
            layer.solve_accumulated(alpha=LOOP_ALPHA)
            residual = _residual(layer, split, chunk_size)
            moments = residual_moments(split.x_fit, residual, mean=mean, batch_size=chunk_size)
            if family == "patch":
                directions = _patch_proposals(moments, directions, proposal_rng)
            else:
                info: dict = {}
                bases = phd_bases(
                    moments,
                    40,
                    method="subspace",
                    rng=keyed_rng(seed, "eig", generation),
                    info=info,
                )
                if not info["converged"]:
                    print(
                        f"pHd did not converge: seed={seed}, round={generation}: {info}",
                        flush=True,
                    )
                eigensolves.append(info)
                directions = sample_directions_from_bases(n_new, bases, rng=proposal_rng)
            del moments
        layer.grow(directions, centers=split.x_fit, rng=keyed_rng(seed, "center", generation))
        accumulate(layer, split, chunk_size)
        keep = prune_from_stats(
            *stats(layer), width, alpha=LOOP_ALPHA, method="downdate", drop_fraction=0.1
        )
        survivors.append(int((keep < width).sum()))
        layer.prune(keep)

    metrics = _validation_decoder(layer, split.x_val, split.y_val, chunk_size)
    return layer, {
        **metrics,
        "wall_time_s": perf_counter() - start,
        "previous_survivors": survivors,
        "eigensolves": eigensolves,
    }


def fit_mlp(split: Split, seed: int, config: MLPConfig = MLP_CONFIG) -> tuple[nn.Module, dict]:
    start = perf_counter()
    model, metrics = fit_mlp_on_split(
        split.x_fit,
        split.y_fit,
        split.x_val,
        split.y_val,
        config,
        n_classes=split.y_targets.shape[1],
        generator_init=keyed_rng(seed, "mlp_init"),
        generator_shuffle=keyed_rng(seed, "mlp_shuffle"),
    )
    return model, {**metrics, "wall_time_s": perf_counter() - start}


def serving_size(model: nn.Module) -> dict[str, int]:
    if isinstance(model, NEFLayer):
        # Train-time state does not participate in forward; count stored dense weights.
        tensors = (model.encoders, model.bias, model._gain, model.decoders)
    else:
        tensors = tuple(model.parameters())
    return {
        "inference_scalars": sum(t.numel() for t in tensors),
        "inference_tensor_bytes": sum(t.numel() * t.element_size() for t in tensors),
    }


@dataclass(frozen=True)
class Cell:
    family: str
    method: str
    width: int
    pool_width: int
    rounds: int

    @classmethod
    def unpruned(cls, family: str, width: int) -> Cell:
        return cls(family, "random_width", width, width, 0)


def finalist(dataset: str) -> Cell:
    return Cell(FINALISTS[dataset], "residual", 5000, POOL_WIDTHS[5000], 1)


def calibration_cells(dataset: str) -> list[Cell]:
    # Interleave the two families of timed fits, without running them concurrently.
    cells = [Cell.unpruned("patch", width) for width in RANDOM_LADDER]
    cells.insert(len(cells) // 2, finalist(dataset))
    return cells


def evaluation_cells(budget_width: int) -> list[Cell]:
    cells = [Cell("mlp", "mlp", MLP_CONFIG.width, 0, 0)]
    for family in STRATEGIES:
        for width, pool in POOL_WIDTHS.items():
            cells.extend((Cell.unpruned(family, width), Cell.unpruned(family, pool)))
            for rounds in (1, 3):
                cells.extend(
                    Cell(family, method, width, pool, rounds)
                    for method in ("random_pool", "residual")
                )
    cells.append(Cell.unpruned("patch", budget_width))
    return list(dict.fromkeys(cells))


def _factors(dataset: str, cell: Cell, val_size: int, chunk_size: int) -> dict:
    return {
        "dataset": dataset,
        **asdict(cell),
        "val_size": val_size,
        "chunk_size": chunk_size,
    }


def _validate_rows(path: Path, manifest: dict, expected: set[str], *, complete: bool) -> dict:
    payload = read_results(path)
    if not payload["rows"] and not complete:
        return {}
    if payload["meta"].get("ns2_manifest") != manifest:
        raise ValueError(f"{path}: NS-2 manifest differs from the requested protocol")
    rows = {}
    splits = {}
    for row in payload["rows"]:
        key = row["key"]
        fingerprint = row["split_sha256"]
        if (
            key not in expected
            or key in rows
            or key != row_key(row["factors"], row["seed"])
            or row["code_identity"] != manifest["identity"]
            or row["dataset_metadata"] != manifest["dataset_metadata"]
            or row["torch_threads"] != manifest["threads"]
            or not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or splits.setdefault(row["seed"], fingerprint) != fingerprint
        ):
            raise ValueError(f"{path}: unexpected, duplicate or incompatible row {key}")
        rows[key] = row
    if complete and rows.keys() != expected:
        raise ValueError(f"{path}: missing {len(expected - rows.keys())} required rows")
    return rows


def _expected(manifest: dict, cells: list[Cell]) -> set[str]:
    return {
        row_key(_factors(manifest["dataset"], c, manifest["val_size"], manifest["chunk_size"]), s)
        for c in cells
        for s in manifest["seeds"]
    }


def budget_control(calibration: Path, manifest: dict) -> dict:
    digest = hashlib.sha256(calibration.read_bytes()).hexdigest()
    protocol = {**manifest, "stage": "calibrate", "seeds": list(CALIBRATION_SEEDS)}
    cells = calibration_cells(protocol["dataset"])
    rows = _validate_rows(calibration, protocol, _expected(protocol, cells), complete=True)
    medians = {}
    for cell in cells:
        factors = _factors(protocol["dataset"], cell, protocol["val_size"], protocol["chunk_size"])
        medians[cell] = median(
            rows[row_key(factors, seed)]["wall_time_s"] for seed in CALIBRATION_SEEDS
        )
    budget = medians[finalist(protocol["dataset"])]
    ladder = {c.width: seconds for c, seconds in medians.items() if c.method == "random_width"}
    eligible = [width for width, seconds in ladder.items() if seconds <= budget]
    if not eligible:
        raise ValueError(f"{calibration}: no random width fits the measured budget")
    width = max(eligible)
    return {
        "width": width,
        "budget_s": budget,
        "control_s": ladder[width],
        "matched": ladder[width] >= 0.8 * budget,
        "ladder_s": {str(k): v for k, v in ladder.items()},
        "calibration_sha256": digest,
    }


def run_panel(
    bundle: DatasetBundle,
    out: Path,
    *,
    stage: str,
    cells: list[Cell],
    manifest: dict,
    budget: dict | None = None,
) -> None:
    results = Results(
        out,
        f"ns2_{stage}",
        bundle,
        primary_metric="wall_time_s" if stage == "calibrate" else "test_accuracy",
    )
    expected = _expected(manifest, cells)
    _validate_rows(out, manifest, expected, complete=False)
    results.payload["meta"].update(ns2_manifest=manifest, budget_control=budget)
    dataset, val_size, chunk_size = (manifest[k] for k in ("dataset", "val_size", "chunk_size"))
    for index, seed in enumerate(manifest["seeds"]):
        rotation = index % len(cells)
        ordered = cells[rotation:] + cells[:rotation]
        pending = [
            (c, _factors(dataset, c, val_size, chunk_size))
            for c in ordered
            if row_key(_factors(dataset, c, val_size, chunk_size), seed) not in results.completed
        ]
        if not pending:
            continue
        split = make_split(bundle, seed, val_size=val_size, fingerprint=True)
        for cell, factors in pending:
            rss_reset = reset_peak_rss()
            if cell.method == "mlp":
                model, metrics = fit_mlp(split, seed)
            else:
                model, metrics = fit_nef(
                    split,
                    **asdict(cell),
                    seed=seed,
                    image_shape=IMAGE_SHAPES[dataset],
                    chunk_size=chunk_size,
                )
            size = serving_size(model)
            if stage == "run":
                metrics["test_accuracy"] = accuracy(model, split.x_test, split.y_test, chunk_size)
            else:
                metrics.pop("val_accuracy")
            results.add(
                factors,
                seed,
                {**metrics, **size, "split_sha256": split.index_sha256},
                rss_reset=rss_reset,
                show_metric=False,
            )
            del model
    _validate_rows(out, manifest, expected, complete=True)


def main(argv: list[str] | None = None) -> int:
    from .common import panel_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "run"))
    parser.add_argument("--dataset", choices=FINALISTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args(argv)
    if (args.stage == "run") != (args.calibration is not None):
        parser.error("--calibration is required for run and forbidden for calibrate")
    if not 1 <= args.threads <= len(os.sched_getaffinity(0)):
        parser.error("--threads must be positive and fit within CPU affinity")
    identity = panel_identity()
    if not identity or "-dirty-" in identity:
        parser.error("NS-2 requires clean tracked benchmark source")
    torch.set_num_threads(args.threads)
    bundle = load_dataset(args.dataset, preprocessing="div255_flat")
    shared = {
        "dataset": args.dataset,
        "dataset_metadata": bundle.metadata(),
        "identity": identity,
        "threads": args.threads,
        "affinity": sorted(os.sched_getaffinity(0)),
        "val_size": VAL_SIZE,
        "chunk_size": CHUNK_SIZE,
    }
    if args.stage == "run":
        budget = budget_control(args.calibration, shared)
        cells = evaluation_cells(budget["width"])
        seeds = EVALUATION_SEEDS
    else:
        budget = None
        cells = calibration_cells(args.dataset)
        seeds = CALIBRATION_SEEDS
    manifest = {**shared, "stage": args.stage, "seeds": list(seeds)}
    if budget is not None:
        manifest["calibration_sha256"] = budget["calibration_sha256"]
    run_panel(bundle, args.out, stage=args.stage, cells=cells, manifest=manifest, budget=budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
