"""Run the real-data metric-learning gate and persist completed cells."""

import argparse
import math
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from benchmarks.sl_clean._c7_housing_exp import _load_california_housing
from benchmarks.sl_clean.datasets import _hash_tensor, load_cifar10, load_fashion_mnist, load_mnist
from benchmarks.sl_clean.sl_repro import hardware_info

from . import gate_code_identity
from .coupled import (
    ALPHAS,
    S_ARMS,
    AbsFit,
    covariance,
    encoders,
    fit_decoders,
    fit_layer,
    gradient_metric,
    metric_summary,
    r2,
    shared_features,
)
from .run_gate import load_results, parse_seeds, tokens, write_atomic
from .tasks import DTYPE, subrng

IMAGE_LOADERS = {
    "mnist": load_mnist,
    "fashion_mnist": load_fashion_mnist,
    "cifar10": load_cifar10,
}
DATASETS = (*IMAGE_LOADERS, "housing")
GATE_SEEDS = tuple(range(5))
ARMS = (*S_ARMS, *(arm.replace("S-", "A-") for arm in S_ARMS), "C-4000")
MAX_UPDATES = 5
DATA_ROOT = Path("../leenef/data")
OUT = Path("results/ml_gate/g2.json")


@dataclass(frozen=True)
class Cell:
    dataset: str
    seed: int
    arms: tuple[str, ...]
    data_root: Path = DATA_ROOT
    smoke: bool = False


@dataclass(frozen=True)
class Split:
    x: Tensor
    y: Tensor


@dataclass(frozen=True)
class RealData:
    fit: Split
    val: Split
    train: Split
    test: Split
    classification: bool
    metadata: dict


def split_indices(n: int, n_val: int, seed: int) -> tuple[Tensor, Tensor]:
    if not 0 < n_val < n:
        raise ValueError(f"Validation size must be between 0 and {n}, got {n_val}")
    val = torch.randperm(n, generator=subrng(seed, "split", n))[:n_val]
    keep = torch.ones(n, dtype=torch.bool)
    keep[val] = False
    return keep.nonzero().flatten(), val


def _processed_hashes(x: Tensor, y: Tensor, xt: Tensor, yt: Tensor) -> dict[str, str]:
    return {
        "x_train": _hash_tensor(x),
        "y_train": _hash_tensor(y),
        "x_test": _hash_tensor(xt),
        "y_test": _hash_tensor(yt),
    }


def _smoke_data(classification: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, dict]:
    x = torch.randn((192, 8), dtype=torch.float32, generator=subrng(0, "smoke_data"))
    signal = x[:, 0].square() + 0.5 * x[:, 1]
    y = (signal * 3).long().remainder(10) if classification else signal[:, None]
    x, xt, y, yt = x[:128], x[128:], y[:128], y[128:]
    hashes = _processed_hashes(x, y, xt, yt)
    meta = {
        "preprocessing": "synthetic_smoke",
        "raw_hashes": hashes,
        "processed_hashes": hashes,
    }
    return x, y, xt, yt, meta


def load_data(cell: Cell) -> RealData:
    if cell.dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {cell.dataset!r}")
    classification = cell.dataset in IMAGE_LOADERS
    if cell.smoke:
        x, y, xt, yt, meta = _smoke_data(classification)
        n_val, n_classes = 32, 10
    elif classification:
        bundle = IMAGE_LOADERS[cell.dataset](root=cell.data_root)
        x, y, xt, yt = bundle.x_train, bundle.y_train, bundle.x_test, bundle.y_test
        meta, n_val, n_classes = bundle.metadata(), 10000, bundle.n_classes
    else:
        x, y, xt, yt, meta = _load_california_housing(
            cell.seed, standardize=False, download_if_missing=False
        )
        n_val, n_classes = 3000, 0

    keep, held = split_indices(len(x), n_val, cell.seed)
    if not classification and not cell.smoke:
        fit_x = x[keep]
        mean, scale = fit_x.mean(dim=0), fit_x.std(dim=0).clamp_min_(1e-8)
        x, xt = (x - mean) / scale, (xt - mean) / scale
        meta["preprocessing"] = "standardized_on_fit_rows"
        meta["processed_hashes"] = _processed_hashes(x, y, xt, yt)
    if classification:
        y = torch.nn.functional.one_hot(y, n_classes)
        yt = torch.nn.functional.one_hot(yt, n_classes)
    x, y, xt, yt = x.to(DTYPE), y.to(DTYPE), xt.to(DTYPE), yt.to(DTYPE)
    return RealData(
        Split(x[keep], y[keep]),
        Split(x[held], y[held]),
        Split(x, y),
        Split(xt, yt),
        classification,
        {
            **meta,
            "n_fit": len(keep),
            "n_val": len(held),
            "fit_indices_hash": _hash_tensor(keep),
            "val_indices_hash": _hash_tensor(held),
        },
    )


def score(pred: Tensor, y: Tensor, classification: bool) -> float:
    if classification:
        return (pred.argmax(dim=1) == y.argmax(dim=1)).to(DTYPE).mean().item()
    return r2(pred, y)


def row_config(arm: str, smoke: bool, threads: int) -> dict:
    width = int(arm.split("-")[1])
    return {
        "smoke": smoke,
        "threads": threads,
        "dtype": "float64",
        "width": 24 * (width // 1000) if smoke else width,
        "initial_metric": "covariance" if arm.startswith("C-") else "identity",
        "max_updates": MAX_UPDATES if arm.startswith("A-") else 0,
        "alphas": list(ALPHAS),
        "alpha_policy": "trace",
    }


def _record_metric(metric: Tensor | None, d: int) -> dict:
    if metric is None:
        return {"effective_rank": float(d), "top_eigenvalue_share": 1 / d, "diagonal": [1.0] * d}
    summary = metric_summary(metric, d, None)
    return {
        "effective_rank": summary["effective_rank"],
        "top_eigenvalue_share": summary["top_eigenvalue_share"],
        "diagonal": metric.diagonal().tolist(),
    }


def fit_arm(data: RealData, seed: int, config: dict) -> dict:
    x, y = data.fit.x, data.fit.y
    xv, yv = data.val.x, data.val.y
    d = x.shape[1]
    v, g, c = shared_features(seed, 0, config["width"], d)
    records = []
    metric = None
    best: tuple[AbsFit, Tensor, dict] | None = None
    for _ in range(config["max_updates"] + 1):
        start = perf_counter()
        if best is not None:
            metric = gradient_metric(best[0], x)
        elif config["initial_metric"] == "covariance":
            metric = covariance(x)
        e = encoders(v, metric)
        layer = fit_layer(x, y, xv, yv, e, g, c, tuple(config["alphas"]))
        fit = layer.output
        mse = (layer.validation - yv).square().mean().item()
        if not math.isfinite(mse):
            raise ValueError(f"Nonfinite validation MSE for metric step {len(records)}")
        accepted = best is None or mse < best[2]["validation_mse"]
        record = {
            "alpha": fit.alpha,
            "validation_mse": mse,
            "validation_score": score(layer.validation, yv, data.classification),
            "test_score": score(fit.predict(data.test.x), data.test.y, data.classification),
            "accepted": accepted,
            "metric": _record_metric(metric, d),
            "wall_seconds": perf_counter() - start,
        }
        records.append(record)
        if not accepted:
            break
        best = fit, e, record

    if best is None:
        raise ValueError("At least one metric fit is required")
    start = perf_counter()
    best_fit, best_e, best_record = best
    alpha = best_fit.alpha
    W, b, (D,), gram = fit_decoders(data.train.x, data.train.y, best_e, g, c, (alpha,))
    del gram
    final = AbsFit(W, b, D, alpha)
    return {
        "n_accepted_updates": sum(record["accepted"] for record in records) - 1,
        "pre_refit_test_score": best_record["test_score"],
        "test_score": score(final.predict(data.test.x), data.test.y, data.classification),
        "final_refit": {
            "alpha": alpha,
            "wall_seconds": perf_counter() - start,
        },
        "fits": records,
    }


def run_cell(job: tuple[Cell, int, str, dict]) -> list[dict]:
    cell, threads, identity, stored = job
    torch.set_num_threads(threads)
    data = load_data(cell)
    hardware = hardware_info()
    rows = []
    for arm in cell.arms:
        config = row_config(arm, cell.smoke, threads)
        if any(
            config == prior_config and data.metadata == prior_data
            for prior_config, prior_data in stored.get(arm, ())
        ):
            continue
        start = perf_counter()
        result = fit_arm(data, cell.seed, config)
        rows.append(
            {
                "dataset": cell.dataset,
                "seed": cell.seed,
                "arm": arm,
                "config": config,
                "code_identity": identity,
                "hardware": hardware,
                "dataset_metadata": data.metadata,
                "wall_seconds": perf_counter() - start,
                **result,
            }
        )
    return rows


def run_cells(cells: list[Cell], path: Path, *, workers: int, threads: int, identity: str) -> int:
    payload = load_results(path)
    stored = {}
    for row in payload["rows"]:
        if row.get("code_identity") == identity and "test_score" in row:
            arms = stored.setdefault((row["dataset"], row["seed"]), {})
            arms.setdefault(row["arm"], []).append((row["config"], row["dataset_metadata"]))
    jobs = [(cell, threads, identity, stored.get((cell.dataset, cell.seed), {})) for cell in cells]

    def collect(results) -> int:
        written = 0
        for i, rows in enumerate(results, 1):
            if not rows:
                print(f"[{i}/{len(jobs)}] All requested arms current", flush=True)
                continue
            payload["rows"].extend(rows)
            write_atomic(path, payload)
            written += 1
            key = rows[0]
            seconds = sum(row["wall_seconds"] for row in rows)
            print(
                f"[{i}/{len(jobs)}] {key['dataset']} seed={key['seed']}: "
                f"{len(rows)} arms ({seconds:.2f}s)",
                flush=True,
            )
        return written

    if workers == 1:
        return collect(map(run_cell, jobs))
    with mp.get_context("spawn").Pool(workers) as pool:
        return collect(pool.imap_unordered(run_cell, jobs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1:
        parser.error("--workers and --threads must be positive")
    if args.smoke and args.out is None:
        parser.error("--smoke requires a separate --out path")
    try:
        seeds = parse_seeds(args.seeds) if args.seeds else (0,) if args.smoke else GATE_SEEDS
    except ValueError as err:
        parser.error(str(err))
    if not seeds:
        parser.error("Provide at least one seed")
    datasets, arms = tokens(args.datasets or list(DATASETS)), tokens(args.arms or list(ARMS))
    if unknown := (set(datasets) - set(DATASETS)) | (set(arms) - set(ARMS)):
        parser.error(f"Unknown datasets or arms: {sorted(unknown)}")
    cells = [
        Cell(dataset, seed, arms, args.data_root.resolve(), args.smoke)
        for dataset in datasets
        for seed in seeds
    ]
    run_cells(
        cells,
        args.out or OUT,
        workers=args.workers,
        threads=args.threads,
        identity=gate_code_identity(),
    )


if __name__ == "__main__":
    main()
