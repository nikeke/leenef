"""Causality, replay, and calibration checks for CT-1."""

import os
from dataclasses import replace

import pytest
import torch

from benchmarks.compression import series, turnover, turnover_panel
from benchmarks.compression.quantization import UniformQuantizer
from benchmarks.compression.turnover import BlockConfig, score_blocks


@pytest.fixture
def stream():
    grid = UniformQuantizer(-2, 2, 8)
    rng = torch.Generator().manual_seed(213)
    signal = torch.sin(torch.arange(97, dtype=torch.float64) / 6)
    symbols = grid.quantize(signal + 0.05 * torch.randn(signal.shape, generator=rng))
    cfg = BlockConfig(
        4, 8, 1e-3, 1.0, 132, "turnover", bank_width=16, warmup=12, block=5, period=15
    )
    return symbols, grid, cfg


@pytest.mark.parametrize("method", ["turnover", "randkeep", "ar2"])
def test_unseen_suffix_cannot_change_common_past(stream, method):
    symbols, grid, cfg = stream
    cfg = replace(cfg, method=method)
    # Changes start inside a coefficient block, after two turnover boundaries.
    cut = cfg.window + cfg.warmup + 33
    other = symbols.clone()
    other[cut:] = grid.last_symbol - other[cut:]
    before = score_blocks(symbols, grid, cfg)
    after = score_blocks(other, grid, cfg)
    prefix = cut - before.scores.uniform_prefix
    assert torch.equal(before.scores.bits[:cut], after.scores.bits[:cut])
    assert torch.equal(before.scores.mean[:prefix], after.scores.mean[:prefix])
    assert torch.equal(before.scores.variance[:prefix], after.scores.variance[:prefix])
    expected = [i for i in before.retained if i <= cut]
    for boundary in expected:
        assert torch.equal(before.retained[boundary], after.retained[boundary])
    assert len(expected) == (0 if method == "ar2" else 2)


def test_fixed_and_turnover_match_until_first_bank_change(stream):
    symbols, grid, cfg = stream
    fixed = score_blocks(symbols, grid, replace(cfg, method="fixed"))
    changed = score_blocks(symbols, grid, cfg)
    first = min(changed.retained)
    assert first == cfg.window + cfg.warmup + cfg.period
    assert torch.equal(fixed.scores.bits[:first], changed.scores.bits[:first])
    end = first - fixed.scores.uniform_prefix
    assert torch.equal(fixed.scores.mean[:end], changed.scores.mean[:end])
    assert torch.equal(fixed.scores.variance[:end], changed.scores.variance[:end])
    assert len(changed.scores.bits) == len(symbols)
    assert len(changed.scores.mean) == len(symbols) - cfg.window - cfg.warmup
    assert changed.replay_rows == sum(i - cfg.window for i in changed.retained)


def test_replay_keeping_old_bank_reproduces_fixed_fit(stream, monkeypatch):
    symbols, grid, cfg = stream
    monkeypatch.setattr(turnover, "prune_from_stats", lambda *_a, **_kw: torch.arange(cfg.width))
    replay = score_blocks(symbols, grid, cfg)
    fixed = score_blocks(symbols, grid, replace(cfg, method="fixed"))
    torch.testing.assert_close(replay.scores.mean, fixed.scores.mean, atol=1e-11, rtol=0)
    torch.testing.assert_close(replay.scores.bits, fixed.scores.bits, atol=1e-9, rtol=0)


def test_switching_uses_one_history_and_starts_with_same_path():
    kwargs = dict(seed=55, history_delay=30, noise_std=0.0, warmup=100)
    switched = series.mackey_glass(300, tau=(17, 30, 22), **kwargs)
    stationary = series.mackey_glass(300, tau=17, **kwargs)
    assert torch.equal(switched[:100], stationary[:100])
    assert switched[100] != stationary[100]


@pytest.mark.parametrize("generator", [series.lorenz, series.rossler, series.henon])
def test_initial_state_perturbation_changes_clean_trajectory(generator):
    default = generator(20, seed=17, warmup=12, noise_std=0.0)
    assert torch.equal(default, generator(20, seed=42, warmup=12, noise_std=0.0))
    kwargs = dict(warmup=12, noise_std=0.0, perturb_initial=True)
    a = generator(20, seed=17, **kwargs)
    assert torch.equal(a, generator(20, seed=17, **kwargs))
    assert not torch.equal(a, generator(20, seed=42, **kwargs))


def test_practical_control_uses_calibrated_rate_after_budget_filter():
    c = turnover_panel.Cell
    turn = c("turnover", 8)
    narrow = c("fixed", 8)
    middle = c("fixed", 8, width=400)
    wide = c("fixed", 8, width=800)
    fastest_wide = c("fixed", 8, width=1600)
    rows = {
        arm: [{"seconds": time, "bps": bits}]
        for arm, time, bits in [
            (turn, 10, 4),
            (narrow, 1, 5),
            (middle, 4, 4),
            (wide, 8, 4.5),
            (fastest_wide, 11, 3),
        ]
    }
    assert turnover_panel._practical(rows, turn)[0] == middle
    assert turnover_panel._practical({turn: rows[turn], narrow: rows[narrow]}, turn)[0] is None


def test_drift_grid_pools_both_regimes_without_overwriting_matching_seeds():
    p = turnover_panel
    stationary = {100: torch.tensor([0.5, 0.6, 0.7], dtype=torch.float64)}
    switching = {100: torch.tensor([0.2, 0.8, 0.9], dtype=torch.float64)}
    info = p._grid("mackey_glass", stationary, switching)
    grid = UniformQuantizer(**info["grid"])
    assert grid.lo < 0.2 and grid.hi > 0.9
    pooled = torch.cat([stationary[100], switching[100]])
    assert info["sd"] == pytest.approx(float(pooled.std(correction=0)))


def test_timing_resume_warms_first_missing_row(tmp_path, monkeypatch):
    p = turnover_panel
    first, second = p.Cell("fixed", width=200), p.Cell("fixed", width=400)
    info = {"sd": 1.0, "grid": {"lo": -2.0, "hi": 2.0, "n_bits": 12}}
    streams = {100: p._stream(torch.tensor([0.0]), UniformQuantizer(**info["grid"]))}
    calls = []
    monkeypatch.setattr(p, "score_blocks", lambda _s, _g, cfg: calls.append(("warm", cfg.width)))

    def score(cell, *_args, **_kwargs):
        calls.append(("record", cell.width))
        return {"seconds": 1.0}

    monkeypatch.setattr(p, "_score", score)
    path = tmp_path / "rows.json"
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        manifest = {"code_identity": "test"}
        for cells in ([first], [first, second], [first, second]):
            journal = p.Journal(path, manifest, fd)
            journal.stage("timing", "henon", "low", streams, cells, info)
    finally:
        os.close(fd)
    assert calls == [("warm", 200), ("record", 200), ("warm", 400), ("record", 400)]
