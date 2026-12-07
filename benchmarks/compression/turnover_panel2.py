"""Run a registered CT-2 source family or summarize its verified journals."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean, median, stdev
from time import perf_counter

import torch
from scipy.stats import t
from torch import Tensor

import leenef

from . import ecg
from .baselines import AdaptiveCategorical
from .quantization import UniformQuantizer
from .run_henon_pilot import _ROOT, _bytes, _clean_identity, _write_atomic
from .turnover import Bank, BlockConfig, DecoderStats, Method, score_blocks, sub_seed
from .turnover_panel import (
    CAL_SEEDS,
    SOURCES,
    Journal,
    Stream,
    _clean,
    _json,
    _noisy,
    _sha,
    _stream,
)

FAMILIES = (*SOURCES, "ecg")
CONTRASTS = ("S", "F", "C")
ALPHAS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
EVAL_SEEDS = tuple(range(300, 310))
N_CAL = 20_000
N_EVAL = 100_000
FREEZE_AFTER = 20_000
TIMING_SPLIT = 20_000
REPLAY_CHUNK = 32768
_CT1_SHA = "f7e8d954a80d03375e87ecfa3766da73d82e6939"


@dataclass(frozen=True)
class Arm:
    name: str
    method: Method
    width: int


FIXED_800 = Arm("fixed-800", "fixed", 800)
T200 = Arm("T200", "turnover", 200)
LEENEF = (
    Arm("fixed-200", "fixed", 200),
    Arm("fixed-400", "fixed", 400),
    FIXED_800,
    Arm("fixed-1600", "fixed", 1600),
    Arm("fixed-3200", "fixed", 3200),
    Arm("refresh-800", "refresh", 800),
    Arm("refresh-3200", "refresh", 3200),
    Arm("recenter-800", "recenter", 800),
    T200,
    Arm("T100", "turnover", 100),
    Arm("T400", "turnover", 400),
    Arm("T800", "turnover", 800),
)


@dataclass(frozen=True)
class Cell:
    arm: Arm
    window: int
    alpha: float
    variance: bool = True
    freeze: int | None = None
    replay_window: int | None = None

    @property
    def name(self) -> str:
        return self.arm.name

    @property
    def key(self) -> str:
        return f"{self.name}:{self.window}:{self.alpha:g}"

    def config(self, variance: float, seed: int) -> BlockConfig:
        turning = self.arm.method in ("turnover", "randkeep")
        return BlockConfig(
            self.window,
            self.arm.width,
            self.alpha,
            variance,
            sub_seed(seed, "model"),
            self.arm.method,
            bank_width=3200,
            candidates=self.arm.width if turning else None,
            early_until=4000 if turning else 0,
            replay_window=self.replay_window,
            freeze_after=self.freeze,
            variance_alpha=1e-3 if self.variance else None,
            replay_chunk=REPLAY_CHUNK,
        )


@dataclass(frozen=True)
class Inputs:
    grid: UniformQuantizer
    variance: float
    calibration: dict[int, Stream]
    evaluation: dict[int, Stream]
    skipped_records: tuple[int, ...] = ()
    grid_archive_sha256: str | None = None


def _load_inputs(family: str, data: Path) -> Inputs:
    if family != "ecg":
        archive = (_ROOT / "results/compression/ct1/calibrations.json").read_bytes()
        registered = json.loads(archive)
        if registered["manifest"]["code_identity"] != _CT1_SHA:
            raise ValueError("expected the pinned CT-1 grid archive")
        info = registered["grids"][family]
        grid = UniformQuantizer(**info["grid"])

        def streams(seeds: Iterable[int], n: int) -> dict[int, Stream]:
            return {
                seed: _stream(
                    _noisy(_clean(family, seed, n=n), family, seed, "low", info["sd"]), grid
                )
                for seed in seeds
            }

        return Inputs(
            grid,
            info["sd"] ** 2,
            streams(CAL_SEEDS, N_CAL),
            streams(EVAL_SEEDS, N_EVAL),
            grid_archive_sha256=_sha(archive),
        )

    def load(record: int, n: int) -> Stream:
        item = ecg.read_record(data, record)
        if len(item.adc) < n:
            raise ValueError(f"ECG {record}: expected at least {n} samples")
        adc = item.adc[:n]
        outside = int(((adc < 0) | (adc > ecg.GRID.last_symbol)).sum())
        return Stream(
            adc,
            {
                "raw_sha256": item.raw_sha256,
                "header_sha256": item.header_sha256,
                "symbols_sha256": _sha(_bytes(adc, "<i2")),
                "lead": item.lead,
                "paced": item.paced,
                "sample_rate": item.sample_rate,
                "saturated": outside,
            },
        )

    cal = {record: load(record, N_CAL) for record in ecg.CAL_RECORDS}
    if any(stream.metadata["saturated"] for stream in cal.values()):
        raise ValueError("CT-2 ECG calibration contains an out-of-range record")
    eval_streams = {}
    skipped = []
    for record in ecg.RECORD_DRAW:
        stream = load(record, N_EVAL)
        if stream.metadata["saturated"]:
            print(f"ECG {record}: ineligible ADC range; taking next registered record", flush=True)
            skipped.append(record)
        else:
            eval_streams[record] = stream
        if len(eval_streams) == len(EVAL_SEEDS):
            break
    if len(eval_streams) != len(EVAL_SEEDS):
        raise ValueError("not enough eligible ECG evaluation records")
    return Inputs(ecg.GRID, 1.0, cal, eval_streams, tuple(skipped))


def _score(
    cell: Cell | None,
    symbols: Tensor,
    inputs: Inputs,
    seed: int,
    *,
    bank: Bank | None = None,
    mutation_scale: float | None = None,
    turnover_start: int | None = None,
    prior: DecoderStats | None = None,
    warmup: int | None = None,
    common_suffix: int | None = None,
) -> dict:
    started = perf_counter()
    split_at = min(TIMING_SPLIT, len(symbols))
    boundary_seconds = None
    boundary_index = None

    def finished(index: int) -> None:
        nonlocal boundary_seconds, boundary_index
        if boundary_seconds is None and index >= split_at:
            boundary_seconds = perf_counter() - started
            boundary_index = index

    extra: dict = {}
    if cell is None:
        coder = AdaptiveCategorical(inputs.grid, pseudocount=0.5)
        head = coder.score_symbols(symbols[:split_at])
        finished(split_at)
        bits = torch.cat((head, coder.score_symbols(symbols[split_at:])))
    else:
        cfg = cell.config(inputs.variance, seed)
        if warmup is not None:
            cfg = replace(cfg, warmup=warmup)
        if turnover_start is not None:
            cfg = replace(cfg, early_until=0)
        result = score_blocks(
            symbols,
            inputs.grid,
            cfg,
            block_finished=finished,
            initial_bank=bank,
            mutation_scale=mutation_scale,
            turnover_start=turnover_start,
            prior=prior,
        )
        bits = result.scores.bits
        extra = {
            "mean_factorizations": result.factorizations,
            "variance_factorizations": result.variance_factorizations,
            "mean_replay_rows": result.replay_rows,
            "variance_replay_rows": result.variance_replay_rows,
            "turnover_events": len(result.retained),
            "refresh_events": result.refreshes,
            "max_replay_feature_elements": result.max_replay_feature_elements,
        }
        tail = bits[cfg.window + cfg.warmup + FREEZE_AFTER :]
        if len(tail):
            extra["post_freeze_bps"] = float(tail.mean())
        if cfg.method not in ("ar", "ar2"):
            columns = 1 + int(cfg.variance_alpha is not None)
            extra["steady_state_gram_elements"] = columns * cfg.width**2
            extra["steady_state_cross_elements"] = columns * cfg.width
            extra["predictor_madds_per_symbol"] = cfg.width * (cfg.window + columns)
    seconds = perf_counter() - started
    if common_suffix is not None:
        extra["common_suffix_bps"] = float(bits[common_suffix:].mean())
    return {
        **extra,
        "bps": float(bits.mean()),
        "segments_5000_bps": [float(segment.mean()) for segment in bits.split(5000)],
        "scorer_seconds": seconds,
        "timing_split_symbol": boundary_index,
        "startup_seconds": boundary_seconds,
        "suffix_seconds": None if boundary_seconds is None else seconds - boundary_seconds,
    }


def _best(rows: dict[Cell, list[dict]]) -> Cell:
    return min(rows, key=lambda cell: (fmean(row["bps"] for row in rows[cell]), cell.key))


def _grid(arm: Arm, windows: Iterable[int]) -> list[Cell]:
    return [Cell(arm, window, alpha) for window in windows for alpha in ALPHAS]


def run_family(journal: Journal, inputs: Inputs) -> dict:
    family = journal.manifest["family"]
    expected = set()

    def stage(name: str, streams: dict[int, Stream], cells: list[Cell | None]) -> dict:
        rows: dict = {cell: [] for cell in cells}
        for seed, stream in streams.items():
            for cell in cells:
                label = "order0" if cell is None else cell.key
                key = f"{name}/{seed}/{label}"
                expected.add(key)
                metadata = {
                    **stream.metadata,
                    "seed": seed,
                    "cell": asdict(cell) if cell is not None else None,
                    "code_identity": journal.manifest["code_identity"],
                    "config_sha256": _sha(
                        _json(
                            {
                                "family": family,
                                "n_symbols": len(stream.symbols),
                                "grid": asdict(inputs.grid),
                                "config": asdict(cell.config(inputs.variance, seed))
                                if cell
                                else None,
                                "stage": name,
                            }
                        )
                    ),
                }
                if key not in journal.rows:
                    journal.rows[key] = {**metadata, **_score(cell, stream.symbols, inputs, seed)}
                    journal.write(
                        journal.path.name, {"manifest": journal.manifest, "rows": journal.rows}
                    )
                    print(
                        f"{family}/{key}: {journal.rows[key]['scorer_seconds']:.2f}s", flush=True
                    )
                elif any(journal.rows[key].get(k) != v for k, v in metadata.items()):
                    raise ValueError(f"mismatched CT-2 row {family}/{key}")
                rows[cell].append(journal.rows[key])
        return rows

    windows = (8, 20, 32) if family == "ecg" else (4, 8, 20)
    cal = inputs.calibration
    fixed_800 = _best(stage("window", cal, _grid(FIXED_800, windows)))
    tuning = stage(
        "tune",
        cal,
        [cell for arm in LEENEF if arm != FIXED_800 for cell in _grid(arm, (fixed_800.window,))],
    )
    selected = {FIXED_800.name: fixed_800}
    for arm in LEENEF:
        if arm != FIXED_800:
            selected[arm.name] = _best(
                {cell: rows for cell, rows in tuning.items() if cell.arm == arm}
            )
    ar_arms = [Arm("ar", "ar", 200)]
    if family == "henon":
        ar_arms.append(Arm("ar2", "ar2", 200))
    for arm in ar_arms:
        selected[arm.name] = _best(stage("ar-tune", cal, _grid(arm, (4, 8, 20, 32))))

    def calibrated_rate(cell: Cell) -> tuple[float, str]:
        phase = "window" if cell.arm == FIXED_800 else "tune"
        return fmean(journal.rows[f"{phase}/{seed}/{cell.key}"]["bps"] for seed in cal), cell.key

    best800, best3200 = (
        min((selected[f"fixed-{width}"], selected[f"refresh-{width}"]), key=calibrated_rate)
        for width in (800, 3200)
    )
    unused3200 = "refresh-3200" if best3200.name == "fixed-3200" else "fixed-3200"
    t200 = selected["T200"]
    evaluation = [
        *(cell for name, cell in selected.items() if name != unused3200),
        replace(t200, arm=replace(T200, name="T200-freeze"), freeze=FREEZE_AFTER),
        replace(t200, arm=Arm("T200-rand", "randkeep", 200)),
        replace(t200, arm=replace(T200, name="T200-w10k"), replay_window=10_000),
        replace(t200, arm=replace(T200, name="T200-ewma"), variance=False),
        replace(best800, arm=replace(best800.arm, name=f"{best800.name}-ewma"), variance=False),
        None,
    ]
    choices = {
        "window": fixed_800.window,
        "best800": best800.name,
        "best3200": best3200.name,
        "selected": {name: asdict(cell) for name, cell in selected.items()},
        "ridge_grid_end_hits": {
            name: cell.alpha
            for name, cell in selected.items()
            if cell.alpha in (ALPHAS[0], ALPHAS[-1])
        },
    }
    journal.write("choices.json", choices)
    evaluated = stage("evaluate", inputs.evaluation, evaluation)
    if family == "ecg":
        versions = journal.manifest["external_coders"]
        for seed, stream in inputs.evaluation.items():
            key = f"external/{seed}"
            expected.add(key)
            metadata = {
                **stream.metadata,
                "seed": seed,
                "code_identity": journal.manifest["code_identity"],
                "config_sha256": _sha(
                    _json(
                        {
                            "family": family,
                            "n_symbols": len(stream.symbols),
                            "pcm": "mono-i16le-adc-minus-1024",
                            "options": ["flac -8 -e -p", "wavpack -hh -x6", "xz -9e", "bzip2 -9"],
                            "versions": versions,
                        }
                    )
                ),
            }
            if key not in journal.rows:
                codecs = ecg.external_scores(
                    stream.symbols, stream.metadata["sample_rate"], versions
                )
                journal.rows[key] = {**metadata, "codecs": codecs}
                journal.write(
                    journal.path.name, {"manifest": journal.manifest, "rows": journal.rows}
                )
                print(f"{family}/{key} saved", flush=True)
            elif any(journal.rows[key].get(k) != v for k, v in metadata.items()):
                raise ValueError(f"mismatched CT-2 row {family}/{key}")
    if journal.rows.keys() != expected:
        raise ValueError("CT-2 journal contains unregistered cells")
    package = {
        "manifest": journal.manifest,
        "row_count": len(expected),
        "rows_sha256": _sha(journal.path.read_bytes()),
        "choices": choices,
        "evaluation_keys": {
            cell.name if cell else "order0": [
                f"evaluate/{row['seed']}/{cell.key if cell else 'order0'}" for row in rows
            ]
            for cell, rows in evaluated.items()
        },
        "external_keys": sorted(key for key in expected if key.startswith("external/")),
    }
    journal.write("complete.json", package)
    return package


def _paired(lhs: list[dict], rhs: list[dict], metric: str) -> dict:
    ids = [row["seed"] for row in lhs]
    if len(ids) != len(EVAL_SEEDS) or len(set(ids)) != len(ids) or ids != [r["seed"] for r in rhs]:
        raise ValueError("CT-2 contrast requires ten distinct ordered pairs")
    differences = [a[metric] - b[metric] for a, b in zip(lhs, rhs, strict=True)]
    if not all(math.isfinite(d) for d in differences):
        raise ValueError("nonfinite CT-2 difference")
    mean = fmean(differences)
    se = stdev(differences) / math.sqrt(len(differences))
    p = float(t.cdf(mean / se, len(differences) - 1)) if se else float(mean >= 0)
    return {
        "ids": ids,
        "differences_bps": differences,
        "mean_bps": mean,
        "upper_95_bps_unadjusted": mean + float(t.isf(0.05, len(differences) - 1)) * se,
        "p_one_sided": p,
    }


def _holm(p_values: dict[str, float]) -> dict[str, float]:
    result = {}
    previous = 0.0
    for index, key in enumerate(sorted(p_values, key=lambda k: (p_values[k], k))):
        previous = max(previous, min(1.0, (len(p_values) - index) * p_values[key]))
        result[key] = previous
    return result


def _crossing(target: float, ladder: list[tuple[int, float]]) -> dict:
    left_width, left = ladder[0]
    if target >= left:
        return {"width": left_width, "censor": "below" if target > left else None}
    for right_width, right in ladder[1:]:
        if target >= right:
            fraction = (left - target) / (left - right)
            return {"width": left_width * (right_width / left_width) ** fraction, "censor": None}
        left_width, left = right_width, right
    return {"width": left_width, "censor": "above"}


def _family_summary(package: dict, rows: dict) -> dict:
    arms = {name: [rows[key] for key in keys] for name, keys in package["evaluation_keys"].items()}
    best800, best3200 = (package["choices"][key] for key in ("best800", "best3200"))
    contrasts = {
        "S": _paired(arms["T200"], arms[best800], "bps"),
        "F": _paired(arms["T200-freeze"], arms[best800], "post_freeze_bps"),
        "C": _paired(arms["T800"], arms[best3200], "bps"),
    }
    if package["manifest"]["family"] == "ecg":
        for contrast in contrasts.values():
            diffs = contrast["differences_bps"]
            contrast["leave_one_out_bps"] = [
                fmean(diffs[:i] + diffs[i + 1 :]) for i in range(len(diffs))
            ]
    fixed = sorted(
        (int(name[6:]), values)
        for name, values in arms.items()
        if name.startswith("fixed-") and name[6:].isdigit()
    )
    ladder = {}
    for name, metric in (("T200", "bps"), ("T200-freeze", "post_freeze_bps")):
        ladder[name] = [
            {
                "seed": row["seed"],
                **_crossing(row[metric], [(w, values[i][metric]) for w, values in fixed]),
            }
            for i, row in enumerate(arms[name])
        ]
    descriptions = {}
    for name, values in arms.items():
        entry = {
            "mean_bps": fmean(row["bps"] for row in values),
            "median_scorer_seconds": median(row["scorer_seconds"] for row in values),
            "median_startup_seconds": median(row["startup_seconds"] for row in values),
            "median_suffix_seconds": median(row["suffix_seconds"] for row in values),
            "segments_5000_bps": [
                fmean(segment)
                for segment in zip(*(row["segments_5000_bps"] for row in values), strict=True)
            ],
        }
        if name != "order0":
            entry.update(
                {
                    "post_freeze_bps": fmean(row["post_freeze_bps"] for row in values),
                    "max_replay_feature_elements": max(
                        row["max_replay_feature_elements"] for row in values
                    ),
                    "mean_replay_rows": values[0]["mean_replay_rows"],
                    "variance_replay_rows": values[0]["variance_replay_rows"],
                    "mean_factorizations": values[0]["mean_factorizations"],
                    "variance_factorizations": values[0]["variance_factorizations"],
                }
            )
            for key in (
                "predictor_madds_per_symbol",
                "steady_state_gram_elements",
                "steady_state_cross_elements",
            ):
                if key in values[0]:
                    entry[key] = values[0][key]
        descriptions[name] = entry
    return {
        "status": "complete",
        "manifest": package["manifest"],
        "row_count": package["row_count"],
        "choices": package["choices"],
        "contrasts": contrasts,
        "arms": descriptions,
        "fixed_ladder_crossings": ladder,
        "freeze_minus_continuous_suffix": _paired(
            arms["T200-freeze"], arms["T200"], "post_freeze_bps"
        )["differences_bps"],
        "window_minus_full_bps": _paired(arms["T200-w10k"], arms["T200"], "bps")[
            "differences_bps"
        ],
        "external": [rows[key] for key in package["external_keys"]],
    }


def summarize(output: Path) -> dict:
    families = {}
    identities = set()
    p_values = {f"{family}/{contrast}": 1.0 for family in FAMILIES for contrast in CONTRASTS}
    for family in FAMILIES:
        source = output / family
        sentinel = source / "complete.json"
        if not sentinel.exists():
            families[family] = {"status": "incomplete"}
            continue
        package = json.loads(sentinel.read_bytes())
        raw = (source / "rows.json").read_bytes()
        payload = json.loads(raw)
        if (
            _sha(raw) != package["rows_sha256"]
            or package["manifest"] != payload["manifest"]
            or family != payload["manifest"]["family"]
            or len(payload["rows"]) != package["row_count"]
        ):
            raise ValueError(f"CT-2 completion record does not match {source}")
        identities.add(payload["manifest"]["code_identity"])
        item = families[family] = _family_summary(package, payload["rows"])
        for contrast, summary in item["contrasts"].items():
            p_values[f"{family}/{contrast}"] = summary["p_one_sided"]
    if len(identities) > 1:
        raise ValueError("CT-2 family journals have different code identities")
    adjusted = _holm(p_values)
    for family, item in families.items():
        for contrast, test in item.get("contrasts", {}).items():
            test["p_holm"] = adjusted[f"{family}/{contrast}"]
            test["reject"] = test["p_holm"] <= 0.05
    return {
        "status": "complete"
        if len(identities) == 1 and all(item["status"] == "complete" for item in families.values())
        else "incomplete",
        "hypothesis_count": len(adjusted),
        "families": families,
    }


def _output(path: Path) -> Path:
    path = path.resolve()
    if path.is_relative_to(_ROOT):
        raise ValueError("CT-2 output must be outside the pinned worktree")
    path.mkdir(parents=True, exist_ok=True)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--family", choices=FAMILIES, required=True)
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--data", type=Path, default=_ROOT / "data/physionet_mitdb")
    sum_parser = commands.add_parser("summarize")
    sum_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    output = _output(args.out)
    if args.command == "summarize":
        with (output / ".summary.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            summary = summarize(output)
            fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
            try:
                _write_atomic(output / "summary.json", _json(summary), fd)
            finally:
                os.close(fd)
        print(f"CT-2 summary: {summary['status']}", flush=True)
        return int(summary["status"] != "complete")

    identity = _clean_identity(_ROOT)
    if os.environ.get("CT_IDENTITY", identity) != identity:
        parser.error("checkout differs from CT_IDENTITY")
    if leenef.__file__ is None or not Path(leenef.__file__).resolve().is_relative_to(
        _ROOT / "src"
    ):
        parser.error("leenef imported outside pinned checkout")
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) < 3:
        parser.error("CT-2 needs at least three logical CPUs in its affinity")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    directory = output / args.family
    directory.mkdir(exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = _load_inputs(args.family, args.data)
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
            "family": args.family,
            "torch": str(torch.__version__),
            "platform": platform.platform(),
            "cpu_model": cpu_model,
            "torch_parallel": torch.__config__.parallel_info(),
            "threads": torch.get_num_threads(),
            "affinity": affinity,
            "grid": asdict(inputs.grid),
            "initial_variance": inputs.variance,
            "grid_archive_sha256": inputs.grid_archive_sha256,
            "calibration": {
                str(seed): stream.metadata for seed, stream in inputs.calibration.items()
            },
            "evaluation": {
                str(seed): stream.metadata for seed, stream in inputs.evaluation.items()
            },
            "skipped_records": list(inputs.skipped_records),
            "external_coders": ecg.external_versions() if args.family == "ecg" else {},
        }
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            package = run_family(Journal(directory / "rows.json", manifest, fd), inputs)
        finally:
            os.close(fd)
    print(f"CT-2 {args.family}: {package['row_count']} rows complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
