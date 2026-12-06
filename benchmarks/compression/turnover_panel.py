"""Run and analyze the CT-1 calibration, evaluation and drift panels."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import resource
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median, stdev
from time import perf_counter
from typing import Literal

import torch
from torch import Tensor

import leenef

from . import series
from .baselines import AdaptiveCategorical
from .quantization import UniformQuantizer
from .run_henon_pilot import _ROOT, _bytes, _clean_identity, _write_atomic
from .turnover import BlockConfig, Method, score_blocks, sub_seed

SOURCES = ("mackey_glass", "lorenz", "rossler", "henon")
NOISE = {"low": 1e-3, "high": 1e-2}
ALPHAS = (1e-3, 1e-4, 1e-5)
WINDOWS = (4, 8, 20)
WIDTHS = (200, 300, 400, 600, 800, 1200, 1600)
CAL_SEEDS = (100, 101, 102)
EVAL_SEEDS = tuple(range(10))
N = 20_000
# One-sided 95% Student-t quantile with nine degrees of freedom.
T_CRITICAL = 1.8331129326536335


def _json(data: object) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Cell:
    method: Method | Literal["order0"]
    window: int = 1
    alpha: float = 1e-3
    width: int = 200
    history: int | None = None

    def config(self, variance: float, seed: int) -> BlockConfig:
        if self.method == "order0":
            raise ValueError("order-0 does not use blockwise fit configuration")
        return BlockConfig(
            self.window,
            self.width,
            self.alpha,
            variance,
            sub_seed(seed, "model"),
            self.method,
            history=self.history,
        )

    @property
    def key(self) -> str:
        return f"{self.method}:{self.window}:{self.alpha:g}:{self.width}:{self.history}"


def _clean(source: str, seed: int, *, drift: str | None = None, n: int | None = None) -> Tensor:
    seed = sub_seed(seed, f"{source}:trajectory")
    n = N if n is None else n
    if source == "mackey_glass":
        if drift is not None:
            tau = (17, 30, 22) if drift == "switch" else 17
            return series.mackey_glass(n, seed=seed, noise_std=0, tau=tau, history_delay=30)
        return series.mackey_glass(n, seed=seed, noise_std=0)
    generator = {"lorenz": series.lorenz, "rossler": series.rossler, "henon": series.henon}[source]
    return generator(n, seed=seed, noise_std=0, perturb_initial=True)


def _noisy(path: Tensor, source: str, seed: int, level: str, sd: float) -> Tensor:
    rng = torch.Generator().manual_seed(sub_seed(seed, f"{source}:noise"))
    return path + (NOISE[level] * sd) * torch.randn(path.shape, generator=rng, dtype=path.dtype)


def _grid(source: str, paths: dict[int, Tensor], *other_regimes: dict[int, Tensor]) -> dict:
    pooled = [(seed, path) for group in (paths, *other_regimes) for seed, path in group.items()]
    sd = float(torch.cat([path for _, path in pooled]).std(correction=0))
    high = torch.cat([_noisy(path, source, seed, "high", sd) for seed, path in pooled])
    lo, hi = float(high.min()), float(high.max())
    pad = (hi - lo) / 10
    return {"sd": sd, "grid": asdict(UniformQuantizer(lo - pad, hi + pad, 12))}


@dataclass(frozen=True)
class Stream:
    symbols: Tensor
    metadata: dict


def _stream(raw: Tensor, grid: UniformQuantizer) -> Stream:
    symbols = grid.quantize(raw)
    return Stream(
        symbols,
        {
            "raw_sha256": _sha(_bytes(raw, "<f8")),
            "symbols_sha256": _sha(_bytes(symbols, "<u2")),
            "saturated": int(((raw < grid.lo) | (raw > grid.hi)).sum()),
        },
    )


def _score(
    cell: Cell, item: Stream, grid: UniformQuantizer, sd: float, seed: int, *, drift: bool
) -> dict:
    started = perf_counter()
    if cell.method == "order0":
        bits = AdaptiveCategorical(grid, pseudocount=0.5).score_symbols(item.symbols)
        seconds = perf_counter() - started
        modeled = bits
        extra = {}
    else:
        result = score_blocks(item.symbols, grid, cell.config(sd**2, seed))
        seconds = perf_counter() - started
        bits = result.scores.bits
        modeled = bits[result.scores.uniform_prefix :]
        errors = (
            grid.reconstruct(item.symbols[result.scores.uniform_prefix :]) - result.scores.mean
        )
        extra = {
            "replay_rows": result.replay_rows,
            "decoder_factorizations": {str(k): v for k, v in result.factorizations.items()},
            "obs_stages": len(result.retained) if cell.method == "turnover" else 0,
            "obs_joint_dimension": 2 * cell.width if cell.method == "turnover" else None,
            "floor_fraction": result.floor_hits / len(modeled),
            "rmse_cells": float(errors.square().mean().sqrt()) / grid.delta,
            "first_block_after_turnover": {
                str(i): float(bits[i : i + 100].mean()) for i in result.retained
            },
            "modeled_segments_bps": [float(part.mean()) for part in modeled.split(1000)],
        }
    if drift:
        extra["post_switch_bps"] = [float(bits[i : i + 2000].mean()) for i in (N // 3, 2 * N // 3)]
    return {
        **extra,
        "bps": float(bits.mean()),
        "second_half_bps": float(bits[len(bits) // 2 :].mean()),
        "modeled_bps": float(modeled.mean()),
        "common_suffix_bps": float(bits[(532 if drift else 520) :].mean()),
        "seconds": seconds,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


class Journal:
    def __init__(self, path: Path, manifest: dict, directory_fd: int):
        self.path = path
        self.manifest = manifest
        self.directory_fd = directory_fd
        if path.exists():
            payload = json.loads(path.read_bytes())
            if payload["manifest"] != manifest:
                raise ValueError(f"{path}: cannot resume with different run provenance")
            self.rows = payload["rows"]
        else:
            self.rows = {}

    def write(self, name: str, payload: dict) -> None:
        _write_atomic(self.path.parent / name, _json(payload), self.directory_fd)

    def stage(
        self,
        name: str,
        source: str,
        level: str,
        streams: dict[int, Stream],
        cells: list[Cell],
        grid_info: dict,
        *,
        drift: bool = False,
    ) -> tuple[dict[Cell, list[dict]], set[str]]:
        grid = UniformQuantizer(**grid_info["grid"])
        expected: set[str] = set()
        rows: dict[Cell, list[dict]] = {cell: [] for cell in cells}
        warm = name != "timing"
        for index, (seed, item) in enumerate(streams.items()):
            offset = index % len(cells)
            for cell in cells[offset:] + cells[:offset]:
                key = f"{name}/{source}/{level}/{seed}/{cell.key}"
                expected.add(key)
                metadata = {
                    **item.metadata,
                    "code_identity": self.manifest["code_identity"],
                    "config_sha256": _sha(
                        _json(
                            {
                                "cell": asdict(cell),
                                "grid": grid_info,
                                "model_seed": sub_seed(seed, "model"),
                                "n_symbols": len(item.symbols),
                                "stage": name,
                                "noise": level,
                                "source": source,
                            }
                        )
                    ),
                    "source": source,
                    "seed": seed,
                    "noise": level,
                    "cell": asdict(cell),
                    "delta_over_sd": grid.delta / grid_info["sd"],
                    "noise_sd_cells": NOISE[level] * grid_info["sd"] / grid.delta,
                }
                if key not in self.rows:
                    if not warm:
                        score_blocks(item.symbols, grid, cell.config(grid_info["sd"] ** 2, seed))
                        warm = True
                    self.rows[key] = {
                        **metadata,
                        **_score(cell, item, grid, grid_info["sd"], seed, drift=drift),
                    }
                    self.write(self.path.name, {"manifest": self.manifest, "rows": self.rows})
                    print(f"{key}: {self.rows[key]['seconds']:.2f}s", flush=True)
                elif any(self.rows[key].get(k) != v for k, v in metadata.items()):
                    raise ValueError(f"{self.path}: mismatched row {key}")
                rows[cell].append(self.rows[key])
        return rows, expected


def _best(rows: dict[Cell, list[dict]]) -> Cell:
    return min(rows, key=lambda c: (fmean(r["bps"] for r in rows[c]), c.key))


def _practical(rows: dict[Cell, list[dict]], turnover: Cell) -> tuple[Cell | None, dict]:
    times = {c: median(r["seconds"] for r in group) for c, group in rows.items()}
    budget = times[turnover]
    fixed = {c: rows[c] for c in times if c.method == "fixed" and times[c] <= budget}
    control = _best(fixed) if any(c.width > 200 for c in fixed) else None
    next_width = next((w for w in WIDTHS if control is not None and w > control.width), None)
    next_times = [t for c, t in times.items() if c.method == "fixed" and c.width == next_width]
    return control, {
        "turnover_s": budget,
        "control_s": times[control] if control is not None else None,
        "calibration_time_ratio": budget / times[control] if control is not None else None,
        "next_wider_width": next_width,
        "next_wider_fastest_s": min(next_times) if next_times else None,
        "fixed_times_s": {c.key: t for c, t in times.items() if c.method == "fixed"},
    }


def _paired(lhs: list[dict], rhs: list[dict]) -> dict:
    if [r["seed"] for r in lhs] != [r["seed"] for r in rhs]:
        raise ValueError("contrast requires identical ordered seed pairs")
    diffs = [a["bps"] - b["bps"] for a, b in zip(lhs, rhs, strict=True)]
    if len(diffs) != len(EVAL_SEEDS):
        raise ValueError("contrast requires all ten evaluation pairs")
    return {
        "differences_bps": diffs,
        "mean_bps": fmean(diffs),
        "upper_95_bps": fmean(diffs) + T_CRITICAL * stdev(diffs) / math.sqrt(len(diffs)),
        "median_time_ratio": median(
            a["seconds"] / b["seconds"] for a, b in zip(lhs, rhs, strict=True)
        ),
    }


def _choices(
    stage: Callable[[str, dict[int, Stream], list[Cell]], dict[Cell, list[dict]]],
    streams: dict[int, Stream],
    source: str,
) -> tuple[Cell, Cell | None, list[Cell], dict]:
    tuning = [Cell("fixed", window, alpha) for window in WINDOWS for alpha in ALPHAS]
    methods: tuple[Literal["ar", "ar2"], ...] = ("ar", "ar2") if source == "henon" else ("ar",)
    tuning.extend(
        Cell(method, window, alpha) for method in methods for window in WINDOWS for alpha in ALPHAS
    )
    scores = stage("tune", streams, tuning)
    fixed = _best({c: r for c, r in scores.items() if c.method == "fixed"})
    forward = Cell("turnover", fixed.window, fixed.alpha)
    ladder = [Cell("fixed", fixed.window, alpha, width) for width in WIDTHS for alpha in ALPHAS]
    # Repeat common-window width-200 timings in the same warmed timing sequence as the ladder.
    ladder.insert(len(ladder) // 2, forward)
    timed = stage("timing", streams, ladder)
    alternative, time_info = _practical(timed, forward)
    wide = _best({c: r for c, r in timed.items() if c.width == 800})
    context = [_best({c: r for c, r in scores.items() if c.method == m}) for m in methods]
    return (
        fixed,
        alternative,
        [forward, Cell("randkeep", fixed.window, fixed.alpha), wide, *context, Cell("order0")],
        time_info,
    )


def run(journal: Journal) -> dict:
    expected = set()
    grids = {}
    choices = {}
    summaries = {}
    drift_alpha = None
    for source in SOURCES:
        clean = {seed: _clean(source, seed) for seed in CAL_SEEDS}
        info = grids[source] = _grid(source, clean)
        grid = UniformQuantizer(**info["grid"])
        evaluation = {seed: _clean(source, seed) for seed in EVAL_SEEDS}
        for level in NOISE:

            def streams(bases: dict[int, Tensor]) -> dict[int, Stream]:
                return {
                    s: _stream(_noisy(path, source, s, level, info["sd"]), grid)
                    for s, path in bases.items()
                }

            def stage(name: str, inputs: dict[int, Stream], cells: list[Cell]) -> dict:
                rows, keys = journal.stage(name, source, level, inputs, cells, info)
                expected.update(keys)
                return rows

            fixed, alternative, others, time_info = _choices(stage, streams(clean), source)
            if source == "mackey_glass" and level == "low":
                drift_alpha = fixed.alpha
            k = f"{source}/{level}"
            cells = list(dict.fromkeys([fixed, *others, *([alternative] if alternative else [])]))
            choices[k] = {
                "width_control": fixed.key,
                "practical_control": alternative.key if alternative else None,
                "cells": [asdict(c) for c in cells],
                **time_info,
            }
            journal.write(
                "calibrations.json",
                {"manifest": journal.manifest, "grids": grids, "choices": choices},
            )
            scored = stage("evaluate", streams(evaluation), cells)
            lhs = scored[others[0]]
            summaries[k] = {
                "width": _paired(lhs, scored[fixed]),
                "practical": _paired(lhs, scored[alternative]) if alternative else None,
                "means_bps": {c.key: fmean(r["bps"] for r in rr) for c, rr in scored.items()},
                "second_half_bps": {
                    c.key: fmean(r["second_half_bps"] for r in rr) for c, rr in scored.items()
                },
                "common_suffix_bps": {
                    c.key: fmean(r["common_suffix_bps"] for r in rr) for c, rr in scored.items()
                },
                "median_seconds": {
                    c.key: median(r["seconds"] for r in rr) for c, rr in scored.items()
                },
            }

    regimes = ("stationary", "switch")
    drift_calibration = [
        {s: _clean("mackey_glass", s, drift=regime) for s in CAL_SEEDS} for regime in regimes
    ]
    info = grids["mackey_glass_drift"] = _grid("mackey_glass", *drift_calibration)
    journal.write(
        "calibrations.json", {"manifest": journal.manifest, "grids": grids, "choices": choices}
    )
    grid = UniformQuantizer(**info["grid"])
    assert drift_alpha is not None
    drift_cells = [
        Cell("fixed", 32, drift_alpha, history=3000),
        Cell("turnover", 32, drift_alpha, history=3000),
    ]
    drift_rows = {}
    for regime in regimes:
        items = {
            s: _stream(
                _noisy(
                    _clean("mackey_glass", s, drift=regime), "mackey_glass", s, "low", info["sd"]
                ),
                grid,
            )
            for s in EVAL_SEEDS
        }
        rows, keys = journal.stage(
            f"drift_{regime}", "mackey_glass", "low", items, drift_cells, info, drift=True
        )
        expected.update(keys)
        drift_rows[regime] = [
            [a - b for a, b in zip(t["post_switch_bps"], c["post_switch_bps"], strict=True)]
            for t, c in zip(rows[drift_cells[1]], rows[drift_cells[0]], strict=True)
        ]
    if journal.rows.keys() != expected:
        raise ValueError("run journal contains unregistered cells")
    low = [summaries[f"{s}/low"] for s in SOURCES]
    return {
        "manifest": journal.manifest,
        "row_count": len(expected),
        "cells": summaries,
        "width_gate": all(p["width"]["upper_95_bps"] < 0 for p in low),
        "practical_gate": all(p["practical"] and p["practical"]["upper_95_bps"] < 0 for p in low),
        "drift": {
            **drift_rows,
            "switch_minus_stationary": [
                [a - b for a, b in zip(switch, stationary, strict=True)]
                for switch, stationary in zip(
                    drift_rows["switch"], drift_rows["stationary"], strict=True
                )
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.out.resolve()
    if output.is_relative_to(_ROOT):
        parser.error("--out must be outside the pinned worktree")
    if len(os.sched_getaffinity(0)) < 4:
        parser.error("CT-1 needs four logical CPUs in its affinity")
    identity = _clean_identity(_ROOT)
    source_file = Path(leenef.__file__).resolve() if leenef.__file__ else None
    if source_file is None or not source_file.is_relative_to(_ROOT / "src"):
        parser.error(f"leenef imported outside pinned checkout: {source_file}")
    if os.environ.get("CT_IDENTITY", identity) != identity:
        parser.error("checkout differs from CT_IDENTITY")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cpu_model = next(
        (
            line.partition(":")[2].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    manifest = {
        "code_identity": identity,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "torch_parallel": torch.__config__.parallel_info(),
        "threads": torch.get_num_threads(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "n_symbols": N,
        "calibration_seeds": list(CAL_SEEDS),
        "evaluation_seeds": list(EVAL_SEEDS),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            journal = Journal(output / "rows.json", manifest, fd)
            summary = run(journal)
            journal.write("summary.json", summary)
            print(
                f"CT-1: width={summary['width_gate']} practical={summary['practical_gate']}",
                flush=True,
            )
        finally:
            os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
