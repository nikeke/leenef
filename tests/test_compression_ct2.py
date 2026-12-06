"""CT-2 event, scoring and journal acceptance checks."""

import json
import math
import os
import subprocess
from dataclasses import replace

import pytest
import torch

from benchmarks.compression import ecg, turnover, turnover_panel
from benchmarks.compression import turnover_panel2 as panel
from benchmarks.compression.quantization import UniformQuantizer
from benchmarks.compression.run_henon_pilot import _ROOT
from benchmarks.compression.turnover import BlockConfig, score_blocks
from leenef import NEFLayer
from leenef.solvers import solve_from_normal_equations


@pytest.fixture
def scored():
    grid = UniformQuantizer(-2, 2, 8)
    x = torch.arange(112, dtype=torch.float64)
    symbols = grid.quantize((x / 8).sin() + 0.2 * (x / 3).cos())
    cfg = BlockConfig(
        4,
        8,
        1e-3,
        1.0,
        132,
        "turnover",
        bank_width=16,
        warmup=12,
        block=5,
        period=15,
        early_until=20,
        early_period=5,
        replay_chunk=8,
        variance_alpha=1e-3,
    )
    return symbols, grid, cfg


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"replay_window": 19},
        {"freeze_after": 20},
        {"method": "refresh", "early_until": 0, "refresh_after": 20},
        {"method": "recenter", "early_until": 0, "refresh_after": 20},
    ],
    ids=["variance", "window", "freeze", "refresh", "recenter"],
)
def test_ct2_options_are_causal(scored, options):
    symbols, grid, cfg = scored
    cfg = replace(cfg, **options)
    cut = 54
    other = symbols.clone()
    other[cut:] = grid.last_symbol - other[cut:]
    original = score_blocks(symbols, grid, cfg)
    changed = score_blocks(other, grid, cfg)
    n = cut - original.scores.uniform_prefix
    assert torch.equal(original.scores.bits[:cut], changed.scores.bits[:cut])
    assert torch.equal(original.scores.variance[:n], changed.scores.variance[:n])
    assert torch.equal(original.scores.mean[:n], changed.scores.mean[:n])
    for i, keep in original.retained.items():
        if i <= cut:
            assert torch.equal(keep, changed.retained[i])
    if cfg.method in ("refresh", "recenter"):
        assert original.refreshes == 1


def test_boundary_events_and_shared_candidates(scored, monkeypatch):
    _, grid, cfg = scored
    cfg = replace(
        cfg, block=100, period=1000, early_until=4000, early_period=200, freeze_after=20000
    )
    prefix = cfg.window + cfg.warmup
    symbols = grid.quantize(torch.sin(torch.arange(prefix + 21000, dtype=torch.float64) / 9))
    grow = NEFLayer.grow
    candidates = []

    def record(layer, encoders, **kwargs):
        grow(layer, encoders, **kwargs)
        candidates.append(
            torch.stack(
                [
                    layer.gain[-cfg.width :],
                    layer.bias[-cfg.width :],
                    *layer.encoders[-cfg.width :].T,
                ]
            )
        )

    monkeypatch.setattr(NEFLayer, "grow", record)
    frozen = score_blocks(symbols, grid, cfg)
    original_candidates = candidates.copy()
    candidates.clear()
    result = score_blocks(symbols, grid, replace(cfg, method="randkeep", freeze_after=None))
    events = [*range(200, 4001, 200), *range(5000, 20001, 1000)]
    assert [i - prefix for i in frozen.retained] == events
    assert list(result.retained) == list(frozen.retained)
    assert all(torch.equal(a, b) for a, b in zip(original_candidates, candidates, strict=True))
    longer = grid.quantize(torch.sin(torch.arange(prefix + 21001, dtype=torch.float64) / 9))
    continuous = score_blocks(longer, grid, replace(cfg, freeze_after=None))
    assert list(continuous.retained)[-1] == prefix + 21000
    assert torch.equal(
        continuous.scores.bits[: prefix + 20000], frozen.scores.bits[: prefix + 20000]
    )


@pytest.mark.parametrize("method", ["turnover", "refresh", "recenter"])
def test_rebuilt_moments_with_direct_oracle(scored, monkeypatch, method):
    symbols, grid, cfg = scored
    cfg = replace(
        cfg,
        **(
            {"replay_window": 19, "early_until": 0}
            if method == "turnover"
            else {"method": method, "early_until": 0, "refresh_after": 15}
        ),
    )
    stop = cfg.warmup + 15
    bits = symbols[: cfg.window + stop + 1]
    encode = NEFLayer.encode
    last = []
    calls = []

    def remember_bank(layer, x):
        last[:] = [layer]
        return encode(layer, x)

    def capture(gram, cross, **kwargs):
        calls.append((gram.clone(), cross.clone()))
        return solve_from_normal_equations(gram, cross, **kwargs)

    monkeypatch.setattr(NEFLayer, "encode", remember_bank)
    monkeypatch.setattr(turnover, "solve_from_normal_equations", capture)
    result = score_blocks(bits, grid, cfg)
    reconstructed = grid.reconstruct(bits)
    x, y = reconstructed[:-1].unfold(0, cfg.window, 1), reconstructed[cfg.window :]
    labels = ((y[cfg.warmup : stop] - result.scores.mean[:-1]).square() + grid.delta**2 / 12).log()
    first = stop - cfg.replay_window if cfg.replay_window is not None else 0
    z = encode(last[0], x[first:stop])
    v = encode(last[0], x[max(first, cfg.warmup) : stop])
    for observed, features, targets in (
        (calls[-2], z, y[first:stop]),
        (calls[-1], v, labels),
    ):
        torch.testing.assert_close(observed[0], features.T @ features)
        torch.testing.assert_close(observed[1], features.T @ targets[:, None])


def test_frozen_suffix_matches_fixed_updates_from_final_bank(scored, monkeypatch):
    symbols, grid, cfg = scored
    cfg = replace(cfg, freeze_after=20)
    continuous = score_blocks(symbols, grid, replace(cfg, freeze_after=None))
    # As an independent reference, replace the bank once at the boundary with
    # the captured frozen bank, then refit directly on all past rows.
    encode = NEFLayer.encode
    bank = []

    def capture(layer, x):
        bank[:] = [layer]
        return encode(layer, x)

    monkeypatch.setattr(NEFLayer, "encode", capture)
    frozen = score_blocks(symbols, grid, cfg)
    reconstructed = grid.reconstruct(symbols)
    x = reconstructed[:-1].unfold(0, cfg.window, 1)
    y = reconstructed[cfg.window :]
    features = encode(bank[0], x)
    freeze = cfg.warmup + cfg.freeze_after
    first = cfg.freeze_after
    # The continuous scorer does not turn over again until target 30.
    end = first + cfg.block
    assert torch.equal(continuous.scores.variance[:end], frozen.scores.variance[:end])
    floor = grid.delta**2 / 12
    log_errors = ((y[cfg.warmup :] - frozen.scores.mean).square() + floor).log()
    state = None
    for start in range(freeze, len(y), cfg.block):
        stop = min(start + cfg.block, len(y))
        history = features[:start]
        coeff = solve_from_normal_equations(
            history.T @ history,
            history.T @ y[:start, None],
            alpha=(cfg.alpha, "trace"),
        )
        expected = (features[start:stop] @ coeff).flatten()
        i = start - cfg.warmup
        torch.testing.assert_close(
            frozen.scores.mean[i : i + stop - start],
            expected,
            atol=1e-11,
            rtol=0,
        )
        observed = history[cfg.warmup :]
        beta = solve_from_normal_equations(
            observed.T @ observed,
            observed.T @ log_errors[:i, None],
            alpha=(1e-3, "trace"),
        )
        shape = (features[start:stop] @ beta).flatten().clamp(math.log(floor) - 3, 6).exp()
        if state is None:
            assert frozen.scores.variance[i] > floor
            state = float(frozen.scores.variance[i] / shape[0])
        for j, (error, scale) in enumerate(
            zip((y[start:stop] - expected).square(), shape, strict=True)
        ):
            assert float(frozen.scores.variance[i + j]) == pytest.approx(
                max(state * float(scale), floor),
                abs=1e-10,
                rel=0,
            )
            state = 0.99 * state + 0.01 * float(error / scale)


def test_variance_targets_and_lag_by_hand():
    grid = UniformQuantizer(-4, 3, 3)
    y = torch.tensor([0, 1, 0, 3, -1, 2], dtype=torch.float64)
    cfg = BlockConfig(
        1,
        2,
        0.1,
        1.0,
        7,
        "ar",
        warmup=2,
        block=1,
        period=1,
        variance_alpha=1e-3,
    )
    result = score_blocks(grid.quantize(y), grid, cfg)
    error = float(y[3] - result.scores.mean[0])
    floor = grid.delta**2 / 12
    # The variance system for the second modeled symbol has one scored row
    # with features [1, 0]. The trace-scaled ridge is floored at 1e-3.
    log_shape = torch.log(torch.tensor(error**2 + floor, dtype=torch.float64)) / 1.001
    q = 0.99 + 0.01 * error**2
    assert result.scores.variance[0] == 1.0
    assert float(result.scores.variance[1]) == pytest.approx(
        max(q * float(log_shape.exp()), floor)
    )


def test_format212_roundtrip_and_complete_record_checksum(tmp_path):
    first = [995, -1, 2047, -2048]
    second = [-2, 1000, -2048, 2047]
    encoded = bytearray()
    for a, b in zip(first, second, strict=True):
        a, b = a % 4096, b % 4096
        encoded.extend((a % 256, (b // 256) * 16 + a // 256, b % 256))
    raw = tmp_path / "102.dat"
    raw.write_bytes(encoded)
    (tmp_path / "102.hea").write_text(
        f"102 2 360 4\n102.dat 212 200 11 1024 {first[0]} {sum(first)} 0 V5\n"
        f"102.dat 212 200 11 1024 {second[0]} {sum(second)} 0 V2\n"
    )
    record = ecg.read_record(tmp_path, 102)
    assert record.adc.tolist() == first
    assert (record.sample_rate, record.lead, record.paced) == (360, "V5", True)
    encoded[-1] ^= 1
    raw.write_bytes(encoded)
    with pytest.raises(ValueError, match="checksum mismatch"):
        ecg.read_record(tmp_path, 102)


def test_registered_ecg_draw_includes_pinned_reserves():
    assert len(ecg.RECORD_DRAW) == len(set(ecg.RECORD_DRAW)) == 44
    assert not set(ecg.RECORD_DRAW).intersection((*ecg.CAL_RECORDS, 202))
    assert ecg.RECORD_DRAW[:13] == (
        101,
        209,
        230,
        102,
        231,
        207,
        212,
        222,
        114,
        107,
        219,
        105,
        119,
    )


def test_flac_accounts_for_padding_and_seektable_but_not_required_metadata(tmp_path):
    path = tmp_path / "test.flac"
    path.write_bytes(
        b"fLaC"
        b"\x00\x00\x00\x22"
        + bytes(34)
        + b"\x01\x00\x20\x00"
        + bytes(8192)
        + b"\x82\x00\x00\x05vitalframe"
    )
    assert ecg._flac_optional_metadata_bytes(path) == 8196
    packed = path.read_bytes().replace(b"\x82\x00\x00\x05vital", b"\x83\x00\x00\x05index")
    path.write_bytes(packed)
    assert ecg._flac_optional_metadata_bytes(path) == 8205
    path.write_bytes(packed[:-8])
    with pytest.raises(ValueError, match="truncated FLAC"):
        ecg._flac_optional_metadata_bytes(path)


def test_external_version_skips_loader_noise(monkeypatch):
    process = subprocess.CompletedProcess(
        ["bzip2", "--version"],
        0,
        b"",
        b"[proxychains] DLL init: proxychains-ng 4.17\nbzip2, Version 1.0.8\n",
    )
    monkeypatch.setattr(ecg, "_run", lambda *_args: process)
    assert ecg._version("bzip2") == "bzip2, Version 1.0.8"


@pytest.mark.parametrize("method", ["fixed", "turnover"])
def test_ct1_archived_scoring_is_preserved(method):
    archive = _ROOT / "results/compression/ct1"
    info = json.loads((archive / "calibrations.json").read_bytes())["grids"]["henon"]
    rows = json.loads((archive / "rows.json").read_bytes())["rows"]
    expected = rows[f"evaluate/henon/low/0/{method}:4:1e-05:200:None"]
    grid = UniformQuantizer(**info["grid"])
    stream = turnover_panel._stream(
        turnover_panel._noisy(turnover_panel._clean("henon", 0), "henon", 0, "low", info["sd"]),
        grid,
    )
    assert stream.metadata["symbols_sha256"] == expected["symbols_sha256"]
    actual = turnover_panel._score(
        turnover_panel.Cell(**expected["cell"]), stream, grid, info["sd"], 0, drift=False
    )
    # BLAS and Torch may differ from the archived host; the parent also
    # verifies exact agreement at the pinned runtime and affinity.
    for key in ("replay_rows", "decoder_factorizations", "obs_stages", "obs_joint_dimension"):
        assert actual[key] == expected[key]
    for key in (
        "bps",
        "second_half_bps",
        "modeled_bps",
        "common_suffix_bps",
        "floor_fraction",
        "rmse_cells",
        "first_block_after_turnover",
        "modeled_segments_bps",
    ):
        assert actual[key] == pytest.approx(expected[key], abs=1e-8, rel=1e-8)


def test_holm_ties_and_monotone_adjustment():
    p = {"a": 0.014, "b": 0.014, "c": 0.04, "d": 1.0}
    assert panel._holm(p) == pytest.approx({"a": 0.056, "b": 0.056, "c": 0.08, "d": 1.0})


def test_nonmonotone_ladder_uses_first_crossing():
    ladder = [(200, 5), (800, 3), (1600, 4), (3200, 2)]
    assert panel._crossing(4, ladder) == {"width": 400, "censor": None}
    assert panel._crossing(1, ladder) == {"width": 3200, "censor": "above"}


def test_family_journal_resumes_and_preserves_incomplete_holm_family(
    scored, tmp_path, monkeypatch
):
    symbols, grid, _ = scored
    inputs = panel.Inputs(
        grid,
        1.0,
        {100: turnover_panel._stream(grid.reconstruct(symbols), grid)},
        {i: turnover_panel._stream(grid.reconstruct(symbols), grid) for i in panel.EVAL_SEEDS},
    )
    monkeypatch.setattr(panel, "ALPHAS", (1e-3, 1e-4))
    seen = set()

    def fake_score(cell, _symbols, _inputs, seed):
        key = None if cell is None else cell.key
        assert (key, seed) not in seen
        seen.add((key, seed))
        name = "" if cell is None else cell.name
        bps = 4.0 - int(name.startswith("T")) + (seed % 10) / 100
        bps += 0 if cell is None else cell.alpha
        return {
            "bps": bps,
            "scorer_seconds": 0.2,
            "post_freeze_bps": bps,
            "segments_5000_bps": [bps],
            "startup_seconds": 0.1,
            "suffix_seconds": 0.1,
            "max_replay_feature_elements": 0,
            "mean_replay_rows": 0,
            "variance_replay_rows": 0,
            "mean_factorizations": {},
            "variance_factorizations": {},
        }

    monkeypatch.setattr(panel, "_score", fake_score)
    out = tmp_path / "henon"
    out.mkdir()
    manifest = {"family": "henon", "code_identity": "fake"}
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    path = out / "rows.json"
    try:
        first = panel.run_family(turnover_panel.Journal(path, manifest, fd), inputs)
        second = panel.run_family(turnover_panel.Journal(path, manifest, fd), inputs)
    finally:
        os.close(fd)
    assert first == second
    assert first["choices"]["best800"] == "fixed-800"
    assert "refresh-800" in first["evaluation_keys"]
    assert "refresh-3200" not in first["evaluation_keys"]
    assert first["choices"]["selected"]["fixed-800"]["alpha"] == 1e-4
    assert "ar2" in first["choices"]["selected"]
    summary = panel.summarize(tmp_path)
    assert summary["hypothesis_count"] == 15
    assert summary["status"] == "incomplete"
    assert summary["families"]["henon"]["contrasts"]["F"]["reject"]
    payload = json.loads(path.read_bytes())
    payload["rows"].pop(next(iter(payload["rows"])))
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="does not match"):
        panel.summarize(tmp_path)
