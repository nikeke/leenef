"""Prepare, freeze, evaluate, or summarize the registered CT-3 compression panel."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean, median, stdev
from time import perf_counter

import torch
from torch import Tensor

import leenef

from . import ecg
from .pretrain import GradientRecipe, decoder_prior, gradient_bank, lag_rows, select_banks
from .quantization import UniformQuantizer
from .run_henon_pilot import _ROOT, _bytes, _clean_identity, _write_atomic
from .turnover import Bank, DecoderStats, Moments
from .turnover_panel import CAL_SEEDS, Journal, Stream, _clean, _json, _noisy, _sha, _stream
from .turnover_panel2 import (
    _CT1_SHA,
    FAMILIES,
    Arm,
    Cell,
    Inputs,
    _holm,
    _paired,
    _score,
)

TRAIN_ECG = (100, 112, 208, 101, 209, 230, 102, 231, 207, 212, 222, 114, 107)
EVAL_ECG = (219, 105, 119, 217, 121, 234, 115, 116, 210, 233)
RESERVE_ECG = (113, 108, 203)
EVAL_SEEDS = tuple(range(400, 410))
ECG_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1)
NUMERICAL_FAILURES = (FloatingPointError, torch.linalg.LinAlgError)


@dataclass(frozen=True)
class Settings:
    n: int = 100_000
    n_cal: int = 20_000
    width200: int = 200
    width400: int = 400
    snapshots: tuple[int, int, int, int, int] = (0, 25, 50, 100, 200)
    bp_epochs: tuple[int, int] = (40, 120)
    polish_steps: int = 500
    turnover_start: int = 5000
    # Only the local smoke test overrides the registered comparator widths.
    comparator_cap: int = 3200


REGISTERED = Settings()


@dataclass(frozen=True)
class Source:
    family: str
    grid: UniformQuantizer
    variance: float
    grid_sha: str | None
    choices_sha: str
    inherited: dict[str, Cell]
    wide: str
    read: Callable[[int, int], Stream]

    @property
    def score_inputs(self) -> Inputs:
        return Inputs(self.grid, self.variance, {}, {})


def _ecg_stream(data: Path, record: int, n: int) -> Stream:
    item = ecg.read_record(data, record)
    if len(item.adc) < n:
        raise ValueError(f"ECG {record}: expected at least {n} samples")
    adc = item.adc[:n]
    return Stream(
        adc,
        {
            "raw_sha256": item.raw_sha256,
            "header_sha256": item.header_sha256,
            "symbols_sha256": _sha(_bytes(adc, "<i2")),
            "lead": item.lead,
            "paced": item.paced,
            "sample_rate": item.sample_rate,
            "saturated": int(((adc < 0) | (adc > ecg.GRID.last_symbol)).sum()),
        },
    )


def source_for(family: str, data: Path, settings: Settings) -> Source:
    raw_choices = (_ROOT / f"results/compression/ct2/{family}/choices.json").read_bytes()
    choices = json.loads(raw_choices)
    inherited = {}
    for name, raw_cell in choices["selected"].items():
        cell = Cell(**{**raw_cell, "arm": Arm(**raw_cell["arm"])})
        inherited[name] = replace(
            cell, arm=replace(cell.arm, width=min(cell.arm.width, settings.comparator_cap))
        )
    if choices["best800"] != "refresh-800":
        raise ValueError(f"{family}: expected CT-2's registered refresh-800")
    if family == "ecg":
        return Source(
            family,
            ecg.GRID,
            1.0,
            None,
            _sha(raw_choices),
            inherited,
            choices["best3200"],
            lambda ident, n: _ecg_stream(data, ident, n),
        )
    raw_grid = (_ROOT / "results/compression/ct1/calibrations.json").read_bytes()
    registered = json.loads(raw_grid)
    if registered["manifest"]["code_identity"] != _CT1_SHA:
        raise ValueError("expected the pinned CT-1 grid archive")
    info = registered["grids"][family]
    grid = UniformQuantizer(**info["grid"])

    def read(ident: int, n: int) -> Stream:
        return _stream(_noisy(_clean(family, ident, n=n), family, ident, "low", info["sd"]), grid)

    return Source(
        family,
        grid,
        info["sd"] ** 2,
        _sha(raw_grid),
        _sha(raw_choices),
        inherited,
        choices["best3200"],
        read,
    )


def _training(source: Source, settings: Settings) -> dict[int, Stream]:
    ids = TRAIN_ECG if source.family == "ecg" else CAL_SEEDS
    streams = {ident: source.read(ident, settings.n) for ident in ids}
    if source.family == "ecg" and any(s.metadata["saturated"] for s in streams.values()):
        raise ValueError("CT-3 ECG training contains an out-of-range record")
    return streams


def _evaluation(source: Source, settings: Settings) -> tuple[dict[int, Stream], dict]:
    if source.family != "ecg":
        return {seed: source.read(seed, settings.n) for seed in EVAL_SEEDS}, {}
    streams, skipped = {}, {}
    for ident in (*EVAL_ECG, *RESERVE_ECG):
        stream = source.read(ident, settings.n)
        if stream.metadata["saturated"]:
            print(f"ECG {ident}: ineligible ADC range; taking next registered record", flush=True)
            skipped[str(ident)] = stream.metadata
        else:
            streams[ident] = stream
        if len(streams) == len(EVAL_ECG):
            break
    if len(streams) != len(EVAL_ECG):
        raise ValueError("not enough eligible ECG evaluation records")
    return streams, skipped


def _acf(symbols: Tensor) -> Tensor:
    values = symbols[:20_000].double()
    values -= values.mean()
    energy = values.square().sum()
    if len(values) <= 32 or not float(energy) > 0:
        raise ValueError("ECG autocorrelation requires nonconstant data and at least 33 samples")
    fft = torch.fft.rfft(values, n=2 * len(values))
    return torch.fft.irfft(fft.abs().square(), n=2 * len(values))[1:33] / energy


def _tensor_bytes(*values: Tensor) -> bytes:
    return b"".join(_bytes(value, "<f8") for value in values)


def _bank_bytes(bank: Bank) -> bytes:
    return _tensor_bytes(bank.encoders, bank.bias, bank.gain)


def _read_artifact(directory: Path, info: dict) -> bytes:
    raw = (directory / info["file"]).read_bytes()
    if _sha(raw) != info["sha256"] or len(raw) != info["bytes"]:
        raise ValueError(f"{directory}: invalid frozen artifact {info['file']}")
    return raw


def _bank(directory: Path, info: dict) -> Bank:
    width, window = info["shape"]
    raw = _read_artifact(directory, info)
    values = torch.frombuffer(bytearray(raw), dtype=torch.float64)
    enc, bias, gain = values.split((width * window, width, width))
    return Bank(enc.view(width, window), bias, gain)


def _prior(directory: Path, info: dict) -> DecoderStats:
    width = info["width"]
    raw = _read_artifact(directory, info)
    values = torch.frombuffer(bytearray(raw), dtype=torch.float64)
    mg, mc, vg, vc = values.split((width**2, width, width**2, width))
    mean_rows, variance_rows = info["rows"]
    return DecoderStats(
        Moments(mg.view(width, width), mc.view(width, 1), mean_rows),
        Moments(vg.view(width, width), vc.view(width, 1), variance_rows),
    )


def _record_artifact(journal: Journal, name: str, raw: bytes, **metadata: object) -> dict:
    filename = f"{name}.f64le"
    _write_atomic(journal.path.parent / filename, raw, journal.directory_fd)
    return {"file": filename, "sha256": _sha(raw), "bytes": len(raw), **metadata}


def _flush(journal: Journal) -> None:
    journal.write(journal.path.name, {"manifest": journal.manifest, "rows": journal.rows})


def _save(journal: Journal, key: str, row: dict) -> dict:
    if journal.manifest["stage"] == "prepare":
        row = {
            **row,
            "code_identity": journal.manifest["code_identity"],
            "config_sha256": _sha(_json({"key": key, "manifest": journal.manifest})),
        }
    journal.rows[key] = row
    _flush(journal)
    status = row["status"] if row["status"] == "ok" else f"failed: {row['error']}"
    print(f"{journal.manifest['family']}/{key}: {status}", flush=True)
    return row


def _numeric_row(fn: Callable[[], dict]) -> dict:
    try:
        result = fn()
        if "bps" in result and not math.isfinite(result["bps"]):
            raise FloatingPointError("nonfinite codelength")
    except NUMERICAL_FAILURES as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    except RuntimeError as exc:
        if str(exc) != "OBS saliency requires a finite, positive inverse diagonal":
            raise
        return {"status": "failed", "error": str(exc)}
    return {"status": "ok", **result}


def _fit_cell(source: Source, settings: Settings, name: str, *, turning: bool = False) -> Cell:
    wide = name == "pre400"
    basis = source.inherited["T400" if wide else "T200"]
    width = settings.width400 if wide else settings.width200
    return replace(basis, arm=Arm(name, "turnover" if turning else "fixed", width))


def _score_calibration(
    source: Source, settings: Settings, train: dict[int, Stream], journal: Journal
) -> dict:
    if source.family != "ecg":
        return {"status": "ok", "cell": asdict(source.inherited[source.wide])}
    scores = {}
    rows = {
        record: Stream(
            train[record].symbols[: settings.n_cal],
            {
                **train[record].metadata,
                "symbols_sha256": _sha(_bytes(train[record].symbols[: settings.n_cal], "<i2")),
            },
        )
        for record in ecg.CAL_RECORDS
    }
    for name in ("fixed-3200", "refresh-3200"):
        for alpha in ECG_ALPHAS:
            cell = replace(source.inherited[name], alpha=alpha)
            observed = []
            for record, stream in rows.items():
                key = f"ecg3200/{cell.key}/{record}"
                if key not in journal.rows:
                    metrics = _numeric_row(
                        lambda: _score(cell, stream.symbols, source.score_inputs, record)
                    )
                    _save(
                        journal,
                        key,
                        {
                            **metrics,
                            "record": record,
                            "input": stream.metadata,
                            "cell": asdict(cell),
                        },
                    )
                observed.append(journal.rows[key])
            if all(row["status"] == "ok" for row in observed):
                scores[cell] = fmean(row["bps"] for row in observed)
    if not scores:
        return {"status": "failed", "error": "no ECG 3200 arm completed all calibration records"}
    best = min(scores, key=lambda cell: (scores[cell], cell.key))
    return {
        "status": "ok",
        "cell": asdict(best),
        "mean_cal_bps": scores[best],
        "top_of_grid": best.alpha == ECG_ALPHAS[-1],
    }


def _select(
    source: Source,
    settings: Settings,
    x: Tensor,
    y: Tensor,
    journal: Journal,
) -> dict[str, dict]:
    zero, low, mid, base, high = settings.snapshots
    runs = (
        (
            0,
            "pre200",
            0.3,
            {
                zero: "init200",
                low: "pre200@25",
                mid: "pre200@50",
                base: "pre200",
                high: "pre200@200",
            },
        ),
        (1, "pre200", 0.3, {base: "pre200-s1"}),
        (2, "pre200", 0.3, {base: "pre200-s2"}),
        (0, "pre400", 0.3, {base: "pre400"}),
        (0, "pre200", 0.1, {base: "pre200-rho0.1"}),
        (0, "pre200", 0.6, {base: "pre200-rho0.6"}),
    )
    for seed, kind, rho, checkpoints in runs:
        cell = _fit_cell(source, settings, kind)
        started = perf_counter()
        completed = [turn for turn, name in checkpoints.items() if name in journal.rows]
        if len(completed) == len(checkpoints):
            continue
        resume = None
        carried = 0.0
        if completed:
            turn = max(completed)
            prior = journal.rows[checkpoints[turn]]
            if prior["status"] != "ok":
                for name in checkpoints.values():
                    if name not in journal.rows:
                        _save(journal, name, prior)
                continue
            resume = turn, _bank(journal.path.parent, prior)
            carried = prior["training_seconds"]

        def checkpoint(turn: int, bank: Bank) -> None:
            name = checkpoints[turn]
            info = _record_artifact(
                journal,
                name,
                _bank_bytes(bank),
                shape=list(bank.encoders.shape),
                training_seconds=carried + perf_counter() - started,
                seed=seed,
                rho=rho,
                rounds=turn,
            )
            _save(journal, name, {"status": "ok", **info})

        result = _numeric_row(
            lambda: _select_run(
                x, y, seed, cell, checkpoints, rho, checkpoint, resume, source.family
            )
        )
        if result["status"] == "failed":
            for name in checkpoints.values():
                if name not in journal.rows:
                    _save(journal, name, result)
    return {name: journal.rows[name] for _, _, _, run in runs for name in run.values()}


def _select_run(x, y, seed, cell, checkpoints, rho, checkpoint, resume, family) -> dict:
    select_banks(
        x,
        y,
        seed=seed,
        width=cell.arm.width,
        alpha=cell.alpha,
        checkpoints=tuple(checkpoints),
        rho=rho,
        checkpoint=checkpoint,
        resume=resume,
        progress=lambda turn: (
            print(f"{family}/selection {seed}/{rho}/{cell.name}: round {turn}", flush=True)
            if turn % 10 == 0
            else None
        ),
    )
    return {}


def _gradient(
    source: Source,
    settings: Settings,
    train: dict[int, Stream],
    journal: Journal,
    x: Tensor,
    y: Tensor,
) -> tuple[dict, dict]:
    cell = _fit_cell(source, settings, "bp200")
    entries = list(train.items())
    hold_id, hold = entries[-1]
    n_fit = len(x) - (len(hold.symbols) - cell.window)
    keep = {}

    def fit(name: str, seed: int, recipe: GradientRecipe, *, tune: bool) -> dict:
        if name not in journal.rows:
            start = perf_counter()

            def progress(stage: str, count: int) -> None:
                if count == 1 or count % 10 == 0:
                    print(f"{source.family}/{name}: {stage} {count}", flush=True)

            def run() -> dict:
                bank = gradient_bank(
                    x[:n_fit] if tune else x,
                    y[:n_fit] if tune else y,
                    width=cell.arm.width,
                    alpha=cell.alpha,
                    seed=seed,
                    recipe=recipe,
                    progress=progress,
                )
                seconds = perf_counter() - start
                details = {"training_seconds": seconds}
                if tune:
                    details["bps"] = _score(
                        cell, hold.symbols, source.score_inputs, hold_id, bank=bank
                    )["bps"]
                else:
                    details.update(
                        _record_artifact(
                            journal, name, _bank_bytes(bank), shape=list(bank.encoders.shape)
                        )
                    )
                return details

            _save(
                journal,
                name,
                {
                    **_numeric_row(run),
                    "seed": seed,
                    "recipe": asdict(recipe),
                    "fit_ids": [ident for ident, _ in (entries[:-1] if tune else entries)],
                    "validation_id": hold_id if tune else None,
                },
            )
        return journal.rows[name]

    recipes = {}
    for rate in (1e-3, 3e-3):
        for epochs in settings.bp_epochs:
            recipe = GradientRecipe(rate, epochs, polish_steps=settings.polish_steps)
            name = f"bp-tune-{rate:g}-{epochs}"
            row = fit(name, 0, recipe, tune=True)
            if row["status"] == "ok":
                recipes[name] = row["bps"], recipe
    if not recipes:
        failure = {"status": "failed", "error": "no bp200 recipe completed training calibration"}
        return failure, {name: failure for name in ("bp200", "bp200-s1", "bp200-s2")}
    best = min(recipes, key=lambda name: (recipes[name][0], name))
    _, recipe = recipes[best]
    for seed, name in enumerate(("bp200", "bp200-s1", "bp200-s2")):
        keep[name] = fit(name, seed, recipe, tune=False)
    return {"status": "ok", "recipe": asdict(recipe), "winner": best}, keep


def prepare(
    source: Source, settings: Settings, journal: Journal, train: dict[int, Stream]
) -> dict:
    old = journal.path.parent / "prepared.json"
    if old.exists():
        package = _verify_prepared(old)
        if package["manifest"] != journal.manifest:
            raise ValueError(f"{old}: cannot resume with different run provenance")
        return package
    cell = _fit_cell(source, settings, "pre200")
    x, y = lag_rows((item.symbols for item in train.values()), source.grid, cell.window)
    banks = _select(source, settings, x, y, journal)
    wide = _score_calibration(source, settings, train, journal)
    bp, fitted = _gradient(source, settings, train, journal, x, y)
    banks.update(fitted)
    key = "decoder-prior"
    if key not in journal.rows:

        def make_prior() -> dict:
            started = perf_counter()
            bank = _bank(journal.path.parent, banks["pre200"])
            stats = decoder_prior(
                (item.symbols for item in train.values()),
                source.grid,
                cell.config(source.variance, 0),
                bank,
            )
            return _record_artifact(
                journal,
                key,
                _tensor_bytes(
                    stats.mean.gram, stats.mean.cross, stats.variance.gram, stats.variance.cross
                ),
                width=settings.width200,
                rows=[stats.mean.rows, stats.variance.rows],
                bank_sha256=banks["pre200"]["sha256"],
                training_seconds=perf_counter() - started,
            )

        _save(
            journal,
            key,
            _numeric_row(make_prior)
            if banks["pre200"]["status"] == "ok"
            else {"status": "failed", "error": "pre200 bank unavailable"},
        )
    package = {
        "manifest": journal.manifest,
        "banks": banks,
        "wide": wide,
        "bp200": bp,
        "prior": journal.rows[key],
        "training_rows_sha256": _sha(journal.path.read_bytes()),
        "training_acf": torch.stack([_acf(s.symbols) for s in train.values()]).mean(0).tolist()
        if source.family == "ecg"
        else None,
    }
    journal.write("prepared.json", package)
    return package


def _verify_prepared(path: Path) -> dict:
    package = json.loads(path.read_bytes())
    if (
        _sha((path.parent / "preparation_rows.json").read_bytes())
        != package["training_rows_sha256"]
    ):
        raise ValueError(f"{path}: preparation journal does not match")
    for info in (*package["banks"].values(), package["prior"]):
        if info["status"] == "ok":
            _read_artifact(path.parent, info)
    return package


def freeze(output: Path, directory_fd: int, identity: str) -> dict:
    packages = {}
    for family in FAMILIES:
        path = output / family / "prepared.json"
        package = _verify_prepared(path)
        if (package["manifest"]["code_identity"], package["manifest"]["family"]) != (
            identity,
            family,
        ):
            raise ValueError(f"{path}: wrong source identity or family")
        packages[family] = {"sha256": _sha(path.read_bytes()), **package}
    if len({_json(p["manifest"]["settings"]) for p in packages.values()}) != 1:
        raise ValueError("cannot freeze a panel with mixed settings")
    frozen = {"code_identity": identity, "families": packages}
    path = output / "frozen.json"
    raw = _json(frozen)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("CT-3 prerequisites differ from existing frozen manifest")
    else:
        _write_atomic(path, raw, directory_fd)
    return frozen


@dataclass(frozen=True)
class EvaluationArm:
    name: str
    cell: Cell | None
    bank: str | None = None
    warmup: int = 500
    mutation_scale: float | None = None
    turnover_start: int | None = None
    prior: bool = False
    blocked: str | None = None


def _evaluation_arms(source: Source, settings: Settings, prepared: dict) -> list[EvaluationArm]:
    t200 = _fit_cell(source, settings, "T200", turning=True)
    wide = prepared["wide"]
    if wide["status"] == "ok":
        data = wide["cell"]
        wide_cell = Cell(**{**data, "arm": Arm(**data["arm"])})
        comparator = EvaluationArm(wide_cell.name, wide_cell)
    else:
        comparator = EvaluationArm("3200-comparator", None, blocked=wide["error"])
    arms = [
        EvaluationArm("pre200", _fit_cell(source, settings, "pre200"), "pre200"),
        EvaluationArm("pre400", _fit_cell(source, settings, "pre400"), "pre400"),
        EvaluationArm(
            "pre200+T",
            _fit_cell(source, settings, "pre200+T", turning=True),
            "pre200",
            mutation_scale=0.3,
            turnover_start=settings.turnover_start,
        ),
        EvaluationArm("T200", t200),
        EvaluationArm("T200-mut", t200, mutation_scale=0.3),
        *(
            EvaluationArm(name, source.inherited[name])
            for name in ("refresh-800", "fixed-800", "fixed-200", "ar")
        ),
        comparator,
        EvaluationArm("order0", None),
        *(
            EvaluationArm(name, _fit_cell(source, settings, name), name)
            for name in prepared["banks"]
            if name not in ("pre200", "pre400")
        ),
        EvaluationArm("pre200+prior", _fit_cell(source, settings, "pre200"), "pre200", prior=True),
        EvaluationArm("pre200-p100", _fit_cell(source, settings, "pre200"), "pre200", warmup=100),
        EvaluationArm(
            "pre200+prior-p100",
            _fit_cell(source, settings, "pre200"),
            "pre200",
            warmup=100,
            prior=True,
        ),
    ]
    return arms


def _key(name: str, ident: int) -> str:
    return f"evaluate/{ident}/{name}"


def _eval_metadata(manifest: dict, arm: dict, ident: int) -> dict:
    prepared = manifest["prepared"]
    bank = prepared["banks"][arm["bank"]] if arm["bank"] is not None else {}
    prior = prepared["prior"] if arm["prior"] else {}
    return {
        **manifest["evaluation"][str(ident)],
        "seed": ident,
        "arm": arm["name"],
        "code_identity": manifest["code_identity"],
        "bank_sha256": bank.get("sha256"),
        "bank_seed": bank.get("seed"),
        "prior_sha256": prior.get("sha256"),
        "config_sha256": _sha(
            _json(
                {
                    "arm": arm,
                    "family": manifest["family"],
                    "seed": ident,
                    "frozen_sha256": manifest["frozen_sha256"],
                    "bank_sha256": bank.get("sha256"),
                    "prior_sha256": prior.get("sha256"),
                }
            )
        ),
    }


def _external_metadata(manifest: dict, ident: int) -> dict:
    return {
        **manifest["evaluation"][str(ident)],
        "seed": ident,
        "code_identity": manifest["code_identity"],
        "config_sha256": _sha(
            _json(
                {
                    "pcm": "mono-i16le-adc-minus-1024",
                    "options": ["flac -8 -e -p", "wavpack -hh -x6", "xz -9e", "bzip2 -9"],
                    "versions": manifest["external_coders"],
                    "frozen_sha256": manifest["frozen_sha256"],
                }
            )
        ),
    }


def _expected_eval(manifest: dict) -> dict[str, dict]:
    expected = {
        _key(arm["name"], ident): _eval_metadata(manifest, arm, ident)
        for ident in manifest["ids"]
        for arm in manifest["arms"]
    }
    if manifest["family"] == "ecg":
        expected.update(
            {f"external/{ident}": _external_metadata(manifest, ident) for ident in manifest["ids"]}
        )
    return expected


def _verify_rows(rows: dict, expected: dict) -> None:
    for key, row in rows.items():
        if key not in expected or any(row.get(k) != v for k, v in expected[key].items()):
            raise ValueError(f"mismatched CT-3 row {key}")
        if row.get("status") not in ("ok", "failed"):
            raise ValueError(f"invalid CT-3 row status {key}")
        if row["status"] == "ok" and key.startswith("evaluate/") and not math.isfinite(row["bps"]):
            raise ValueError(f"nonfinite CT-3 rate {key}")


def evaluate(
    source: Source, settings: Settings, output: Path, directory_fd: int, execution: dict
) -> dict:
    family = source.family
    raw_frozen = (output / "frozen.json").read_bytes()
    frozen = json.loads(raw_frozen)
    if frozen["code_identity"] != execution["code_identity"] or set(frozen["families"]) != set(
        FAMILIES
    ):
        raise ValueError("CT-3 requires a frozen panel at this code identity")
    directory = output / family
    current = _verify_prepared(directory / "prepared.json")
    prepared = frozen["families"][family]
    if {"sha256": _sha((directory / "prepared.json").read_bytes()), **current} != prepared:
        raise ValueError("CT-3 preparation differs from the frozen manifest")
    pre_manifest = prepared["manifest"]
    if pre_manifest["settings"] != json.loads(_json(asdict(settings))) or (
        pre_manifest["choices_sha256"],
        pre_manifest["grid_archive_sha256"],
    ) != (source.choices_sha, source.grid_sha):
        raise ValueError("CT-3 evaluation settings or inherited archive changed")

    streams, skipped = _evaluation(source, settings)
    arms = sorted(_evaluation_arms(source, settings, prepared), key=lambda arm: arm.name)
    evaluation = {str(ident): item.metadata for ident, item in streams.items()}
    if family == "ecg":
        reference = torch.tensor(prepared["training_acf"], dtype=torch.float64)
        evaluation = {
            str(ident): {
                **item.metadata,
                "autocorrelation_distance": float((_acf(item.symbols) - reference).norm()),
            }
            for ident, item in streams.items()
        }
    wide_arm = prepared["wide"].get("cell", {}).get("arm", {}).get("name", "3200-comparator")
    manifest = {
        **execution,
        "family": family,
        "stage": "evaluate",
        "frozen_sha256": _sha(raw_frozen),
        "prepared": prepared,
        "ids": list(streams),
        "evaluation": evaluation,
        "skipped_records": skipped,
        "arms": [asdict(arm) for arm in arms],
        "wide_arm": wide_arm,
        "external_coders": ecg.external_versions() if family == "ecg" else {},
    }
    journal = Journal(directory / "rows.json", manifest, directory_fd)
    expected = _expected_eval(manifest)
    _verify_rows(journal.rows, expected)
    banks = {
        name: _bank(directory, info)
        for name, info in prepared["banks"].items()
        if info["status"] == "ok"
    }
    prior_info = prepared["prior"]
    prior = _prior(directory, prior_info) if prior_info["status"] == "ok" else None

    def score(arm: EvaluationArm, item: Stream, ident: int) -> dict:
        error = arm.blocked
        if arm.bank is not None and arm.bank not in banks:
            error = prepared["banks"][arm.bank]["error"]
        if arm.prior and prior is None:
            error = prior_info["error"]
        if error is not None:
            return {"status": "failed", "error": error}
        return _numeric_row(
            lambda: _score(
                arm.cell,
                item.symbols,
                source.score_inputs,
                ident,
                bank=banks.get(arm.bank),
                mutation_scale=arm.mutation_scale,
                turnover_start=arm.turnover_start,
                prior=prior if arm.prior else None,
                warmup=arm.warmup,
                common_suffix=source.inherited["T200"].window + 500,
            )
        )

    for ident, item in streams.items():
        for arm in arms:
            key = _key(arm.name, ident)
            if key not in journal.rows:
                _save(journal, key, {**expected[key], **score(arm, item, ident)})
        if family == "ecg":
            key = f"external/{ident}"
            if key not in journal.rows:
                codecs = ecg.external_scores(
                    item.symbols, item.metadata["sample_rate"], manifest["external_coders"]
                )
                _save(journal, key, {**expected[key], "status": "ok", "codecs": codecs})
    if journal.rows.keys() != expected.keys():
        raise ValueError("CT-3 evaluation journal does not cover registered cells")
    package = {
        "manifest": manifest,
        "row_count": len(expected),
        "rows_sha256": _sha(journal.path.read_bytes()),
    }
    journal.write("complete.json", package)
    return package


CONTRASTS = {
    "P": ("pre200", "refresh-800"),
    "W": ("pre400", None),
    "O": ("pre200", "T200"),
    "M": ("T200-mut", "T200"),
    "A": ("pre200+T", "pre200"),
}


def _contrast(rows: dict, ids: list[int], lhs: str, rhs: str, *, ecg_family: bool) -> dict:
    left = [rows.get(_key(lhs, ident), {}) for ident in ids]
    right = [rows.get(_key(rhs, ident), {}) for ident in ids]
    diffs = [
        a["bps"] - b["bps"] if a.get("status") == b.get("status") == "ok" else None
        for a, b in zip(left, right, strict=True)
    ]
    if len(ids) != 10 or any(d is None for d in diffs):
        return {
            "status": "missing_or_failed",
            "ids": ids,
            "differences_bps": diffs,
            "p_one_sided": 1.0,
        }
    result = _paired(left, right, "bps")
    result["status"] = "ok"
    differences = result["differences_bps"]
    result["paired_sd_bps"] = stdev(differences)
    if ecg_family:
        result["leave_one_out_bps"] = [
            fmean(differences[:i] + differences[i + 1 :]) for i in range(len(ids))
        ]
    return result


def _family_summary(directory: Path, frozen_sha: str | None, family: str, frozen: dict) -> dict:
    path = directory / "rows.json"
    done = directory / "complete.json"
    ids = list(EVAL_ECG if family == "ecg" else EVAL_SEEDS)
    wide_arm = "3200-comparator"
    rows, metadata, arms, missing = {}, {}, {}, []
    if done.exists() or path.exists():
        raw = path.read_bytes()
        payload = json.loads(raw)
        manifest, rows = payload["manifest"], payload["rows"]
        if (
            manifest["family"] != family
            or manifest["frozen_sha256"] != frozen_sha
            or manifest["code_identity"] != frozen["code_identity"]
            or manifest["prepared"] != frozen["families"][family]
        ):
            raise ValueError(f"{directory}: inconsistent CT-3 evaluation manifest")
        expected = _expected_eval(manifest)
        _verify_rows(rows, expected)
        if done.exists():
            package = json.loads(done.read_bytes())
            if (
                package
                != {"manifest": manifest, "rows_sha256": _sha(raw), "row_count": len(expected)}
                or expected.keys() != rows.keys()
            ):
                raise ValueError(f"{directory}: inconsistent CT-3 completion record")
        ids, wide_arm, metadata = manifest["ids"], manifest["wide_arm"], manifest["evaluation"]
        missing = sorted(expected.keys() - rows.keys())
        for arm in manifest["arms"]:
            name = arm["name"]
            values = [rows[_key(name, ident)] for ident in ids if _key(name, ident) in rows]
            ok = [row for row in values if row["status"] == "ok"]
            if ok:
                summary = {
                    "mean_bps": fmean(r["bps"] for r in ok),
                    "common_suffix_bps": fmean(r["common_suffix_bps"] for r in ok),
                    "first_5000_bps": fmean(r["segments_5000_bps"][0] for r in ok),
                    "segments_5000_bps": [
                        fmean(segment)
                        for segment in zip(*(r["segments_5000_bps"] for r in ok), strict=True)
                    ],
                    "median_scorer_seconds": median(r["scorer_seconds"] for r in ok),
                }
                for key in ("startup_seconds", "suffix_seconds"):
                    times = [r[key] for r in ok if r[key] is not None]
                    if times:
                        summary[f"median_{key}"] = median(times)
                for key in (
                    "predictor_madds_per_symbol",
                    "steady_state_gram_elements",
                    "steady_state_cross_elements",
                    "mean_factorizations",
                    "variance_factorizations",
                    "mean_replay_rows",
                    "variance_replay_rows",
                ):
                    if key in ok[0]:
                        summary[key] = ok[0][key]
                if "max_replay_feature_elements" in ok[0]:
                    summary["peak_replay_feature_elements"] = max(
                        r["max_replay_feature_elements"] for r in ok
                    )
            else:
                summary = {}
            arms[name] = {"ok": len(ok), "failed": len(values) - len(ok), **summary}
    secondary_pairs = {
        "frozen_minus_mut": ("pre200", "T200-mut", "bps"),
        "prior": ("pre200+prior", "pre200", "common_suffix_bps"),
        "prior_p100": ("pre200+prior-p100", "pre200-p100", "common_suffix_bps"),
        "prefix": ("pre200-p100", "pre200", "common_suffix_bps"),
        "prefix_with_prior": ("pre200+prior-p100", "pre200+prior", "common_suffix_bps"),
        "bp200_minus_pre200": ("bp200", "pre200", "bps"),
        "bp200_s1_minus_pre200_s1": ("bp200-s1", "pre200-s1", "bps"),
        "bp200_s2_minus_pre200_s2": ("bp200-s2", "pre200-s2", "bps"),
    }
    secondary = {}
    for name, (lhs, rhs, metric) in secondary_pairs.items():
        diffs = {}
        for ident in ids:
            a, b = (rows.get(_key(arm, ident), {}) for arm in (lhs, rhs))
            diffs[str(ident)] = (
                a[metric] - b[metric] if a.get("status") == b.get("status") == "ok" else None
            )
        available = [d for d in diffs.values() if d is not None]
        secondary[name] = {
            "metric": metric,
            "differences": diffs,
            "mean": fmean(available) if available else None,
        }
    return {
        "status": "complete" if done.exists() else "incomplete",
        "row_count": len(rows),
        "missing_keys": missing,
        "failed": {key: row["error"] for key, row in rows.items() if row["status"] == "failed"},
        "contrasts": {
            code: _contrast(rows, ids, lhs, rhs or wide_arm, ecg_family=family == "ecg")
            for code, (lhs, rhs) in CONTRASTS.items()
        },
        "arms": arms,
        "secondary": secondary,
        "ecg_records": [
            {
                "id": ident,
                **metadata[str(ident)],
                "ideal_bps": {arm: rows.get(_key(arm, ident), {}).get("bps") for arm in arms},
                "real_lossless_files": rows.get(f"external/{ident}", {}).get("codecs", {}),
            }
            for ident in ids
            if str(ident) in metadata
        ]
        if family == "ecg"
        else [],
    }


def summarize(output: Path) -> dict:
    path = output / "frozen.json"
    raw = path.read_bytes() if path.exists() else None
    frozen = json.loads(raw) if raw is not None else {}
    frozen_sha = _sha(raw) if raw is not None else None
    families = {
        family: _family_summary(output / family, frozen_sha, family, frozen) for family in FAMILIES
    }
    adjusted = _holm(
        {
            f"{family}/{code}": result["p_one_sided"]
            for family, item in families.items()
            for code, result in item["contrasts"].items()
        }
    )
    for family, item in families.items():
        for code, result in item["contrasts"].items():
            result["p_holm"] = adjusted[f"{family}/{code}"]
            result["reject"] = result["p_holm"] <= 0.05
    return {
        "status": "complete"
        if all(x["status"] == "complete" for x in families.values())
        else "incomplete",
        "hypothesis_count": len(adjusted),
        "frozen_sha256": frozen_sha,
        "frozen": frozen,
        "families": families,
    }


def _execution(identity: str) -> dict:
    return {
        "code_identity": identity,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "cpu_model": next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.machine(),
        ),
        "torch_parallel": torch.__config__.parallel_info(),
        "threads": torch.get_num_threads(),
        "affinity": sorted(os.sched_getaffinity(0)),
    }


def _prepare_manifest(
    source: Source, settings: Settings, train: dict[int, Stream], execution: dict
) -> dict:
    return {
        **execution,
        "family": source.family,
        "stage": "prepare",
        "settings": json.loads(_json(asdict(settings))),
        "grid": asdict(source.grid),
        "initial_variance": source.variance,
        "grid_archive_sha256": source.grid_sha,
        "choices_sha256": source.choices_sha,
        "training_ids": list(train),
        "training": {str(ident): s.metadata for ident, s in train.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "freeze", "evaluate", "summarize"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--out", type=Path, required=True)
        if command in ("prepare", "evaluate"):
            subparser.add_argument("--family", choices=FAMILIES, required=True)
            subparser.add_argument("--data", type=Path, default=_ROOT / "data/physionet_mitdb")
    args = parser.parse_args(argv)
    output = args.out.resolve()
    if output.is_relative_to(_ROOT):
        parser.error("CT-3 output must be outside the pinned worktree")
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "summarize":
        with (output / ".summary.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            summary = summarize(output)
            fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
            try:
                _write_atomic(output / "summary.json", _json(summary), fd)
            finally:
                os.close(fd)
        print(f"CT-3 summary: {summary['status']}", flush=True)
        return int(summary["status"] != "complete")

    identity = _clean_identity(_ROOT)
    if os.environ.get("CT_IDENTITY", identity) != identity:
        parser.error("checkout differs from CT_IDENTITY")
    if leenef.__file__ is None or not Path(leenef.__file__).resolve().is_relative_to(
        _ROOT / "src"
    ):
        parser.error("leenef imported outside pinned checkout")
    if args.command == "freeze":
        with (output / ".freeze.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
            try:
                freeze(output, fd, identity)
            finally:
                os.close(fd)
        print("CT-3 preparation frozen for all families", flush=True)
        return 0

    if len(os.sched_getaffinity(0)) < 3:
        parser.error("CT-3 requires at least three logical CPUs in its affinity")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    directory = output / args.family
    directory.mkdir(exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = source_for(args.family, args.data, REGISTERED)
        execution = _execution(identity)
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            if args.command == "prepare":
                train = _training(source, REGISTERED)
                manifest = _prepare_manifest(source, REGISTERED, train, execution)
                prepare(
                    source,
                    REGISTERED,
                    Journal(directory / "preparation_rows.json", manifest, fd),
                    train,
                )
            else:
                evaluate(source, REGISTERED, output, fd, execution)
        finally:
            os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
