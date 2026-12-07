"""Acceptance checks for offline banks, the prior, and the CT-3 stage barrier."""

import json
import os
import sys
from contextlib import contextmanager
from dataclasses import replace

import pytest
import torch
from torch.optim import lbfgs

from benchmarks.compression import pretrain, turnover, watch_ct3
from benchmarks.compression import turnover_panel3 as panel
from benchmarks.compression.quantization import UniformQuantizer
from benchmarks.compression.run_henon_pilot import _ROOT
from benchmarks.compression.turnover import Bank, BlockConfig, score_blocks
from benchmarks.compression.turnover_panel import Journal, _json, _stream
from benchmarks.compression.turnover_panel2 import _score


@pytest.fixture
def small():
    grid = UniformQuantizer(-2, 2, 8)
    t = torch.arange(103, dtype=torch.float64)
    symbols = grid.quantize((t / 8).sin() + 0.3 * (t / 3).cos())
    cfg = BlockConfig(
        4,
        6,
        1e-3,
        1.0,
        132,
        "fixed",
        bank_width=16,
        warmup=12,
        block=5,
        period=15,
        variance_alpha=1e-3,
    )
    x, y = pretrain.lag_rows([symbols], grid, cfg.window)
    bank = Bank.from_layer(turnover._initial_layer(cfg, x, None))
    return grid, symbols, cfg, x, y, bank


def _features(bank, x):
    return (bank.gain * (x @ bank.encoders.T) + bank.bias).abs()


@pytest.mark.parametrize("name", ["fixed-200", "T200"])
def test_archived_ct2_calibration(name, tmp_path):
    source = panel.source_for("henon", tmp_path, panel.REGISTERED)
    archive = json.loads((_ROOT / "results/compression/ct2/henon/rows.json").read_bytes())
    cell = source.inherited[name]
    stream = source.read(100, 20_000)
    expected = archive["rows"][f"tune/100/{cell.key}"]
    assert stream.metadata["symbols_sha256"] == expected["symbols_sha256"]
    actual = json.loads(_json(_score(cell, stream.symbols, source.score_inputs, 100)))
    runtime = panel._execution(archive["manifest"]["code_identity"])
    exact = all(
        runtime[key] == archive["manifest"][key]
        for key in ("torch", "cpu_model", "torch_parallel", "threads", "affinity")
    )
    for key in ("bps", "segments_5000_bps"):
        target = expected[key] if exact else pytest.approx(expected[key], abs=1e-8, rel=1e-8)
        assert actual[key] == target
    for key in (
        "mean_factorizations",
        "variance_factorizations",
        "turnover_events",
        "mean_replay_rows",
        "variance_replay_rows",
    ):
        assert actual[key] == expected[key]


@pytest.mark.parametrize("kind", ["fixed", "resumed", "prior"])
def test_injected_bank_and_resumed_turnover_are_causal(small, kind):
    grid, symbols, cfg, _, _, bank = small
    settings = {"initial_bank": bank}
    if kind == "resumed":
        cfg = replace(cfg, method="turnover")
        settings.update(turnover_start=30, mutation_scale=0.3)
    elif kind == "prior":
        settings["prior"] = pretrain.decoder_prior([symbols.flip(0)], grid, cfg, bank)
    original = panel._bank_bytes(bank)
    scored = score_blocks(symbols, grid, cfg, **settings)
    if kind == "fixed":
        assert torch.equal(scored.scores.bits, score_blocks(symbols, grid, cfg).scores.bits)
    if kind == "resumed":
        assert list(scored.retained) == [16 + n for n in (30, 45, 60, 75)]
    else:
        assert not scored.retained
    cut = 73
    other = symbols.clone()
    other[cut:] = grid.last_symbol - other[cut:]
    changed = score_blocks(other, grid, cfg, **settings)
    torch.testing.assert_close(scored.scores.bits[:cut], changed.scores.bits[:cut], atol=0, rtol=0)
    assert panel._bank_bytes(bank) == original


def test_mutation_hand_example_and_precision():
    dtype = torch.float64
    gain = torch.tensor([1.000000000001, 1.5], dtype=dtype)
    bank = Bank(torch.eye(2, dtype=dtype), -gain * 2, gain)
    child = turnover._mutation(
        bank,
        torch.tensor([0, 1, 0]),
        torch.tensor([[0, 1], [1, 0], [0, -1]], dtype=dtype),
        torch.tensor([[5, 0], [0, 0], [5, 0]], dtype=dtype),
        0.5,
    )
    expected_direction = torch.tensor([[2, 1], [1, 2], [2, -1]], dtype=dtype) / 5**0.5
    torch.testing.assert_close(child.encoders, expected_direction)
    torch.testing.assert_close(
        -child.bias / child.gain, torch.tensor([1 + 5 / 5**0.5, 1, 1 + 5 / 5**0.5], dtype=dtype)
    )
    assert torch.equal(child.gain, gain[[0, 1, 0]])

    cfg = BlockConfig(2, 2, 1e-3, 1.0, 0, "turnover")
    centers = torch.ones((7, 2), dtype=dtype)
    a, b, c = (turnover._initial_layer(cfg, centers, bank) for _ in range(3))
    for layer, event in ((a, 7), (b, 6), (c, 7)):
        turnover.append_mutation(layer, 20, centers, 9, event, 0.3)
    assert torch.equal(a.encoders, c.encoders)
    assert not torch.equal(a.encoders, b.encoders)
    assert set(a.gain.tolist()) == set(gain.tolist())


def test_online_arms_share_initial_bank(small, monkeypatch):
    grid, symbols, cfg, _, _, _ = small
    created = []
    build = turnover._initial_layer

    def capture(*args):
        layer = build(*args)
        created.append(panel._bank_bytes(Bank.from_layer(layer)))
        return layer

    monkeypatch.setattr(turnover, "_initial_layer", capture)
    cfg = replace(cfg, method="turnover")
    a = score_blocks(symbols, grid, cfg)
    b = score_blocks(symbols, grid, cfg, mutation_scale=0.3)
    assert created[0] == created[1]
    first_event = next(iter(a.retained))
    assert torch.equal(a.scores.bits[:first_event], b.scores.bits[:first_event])


def test_selection_uses_separate_lags_exact_round_rows_and_resumes(small, monkeypatch):
    grid, symbols, cfg, _, _, _ = small
    streams = [symbols[:37], symbols[-45:].flip(0)]
    x, y = pretrain.lag_rows(streams, grid, cfg.window)
    assert len(x) == sum(len(stream) - cfg.window for stream in streams)
    assert torch.equal(x[37 - cfg.window], grid.reconstruct(streams[1])[: cfg.window])
    monkeypatch.setattr(pretrain, "ROW_LIMIT", 53)
    monkeypatch.setattr(pretrain, "CHUNK", 11)
    layer = pretrain._random_layer(x, cfg.width, 1, "pretrain")
    gram, cross = pretrain._round_moments(layer, x, y, 1, 2)
    indices = torch.randperm(len(x), generator=turnover._rng(1, "pretrain:rows:2"))[:53]
    z = layer.encode(x[indices])
    torch.testing.assert_close(gram, z.T @ z)
    torch.testing.assert_close(cross, z.T @ y[indices])
    kwargs = {"seed": 1, "width": cfg.width, "alpha": cfg.alpha, "checkpoints": (0, 1, 3)}
    full, partial = {}, {}
    pretrain.select_banks(x, y, checkpoint=full.__setitem__, **kwargs)
    pretrain.select_banks(
        x, y, checkpoint=partial.__setitem__, **(kwargs | {"checkpoints": (0, 1)})
    )
    pretrain.select_banks(x, y, checkpoint=partial.__setitem__, resume=(1, partial[1]), **kwargs)
    assert {i: panel._bank_bytes(b) for i, b in full.items()} == {
        i: panel._bank_bytes(b) for i, b in partial.items()
    }
    assert panel._bank_bytes(full[0]) == panel._bank_bytes(Bank.from_layer(layer))
    assert panel._bank_bytes(full[3]) != panel._bank_bytes(full[0])


def test_prior_direct_oracle_includes_final_block_and_activates_immediately(small):
    grid, symbols, cfg, _, _, bank = small
    streams = [symbols, symbols.flip(0)[:-2]]
    x, y = pretrain.lag_rows(streams, grid, cfg.window)
    features = _features(bank, x)
    eligible, logs = [], []
    start = 0
    for stream in streams:
        cold = score_blocks(stream, grid, cfg, initial_bank=bank).scores
        stop = start + len(stream) - cfg.window
        labels = y[start + cfg.warmup : stop, 0]
        logs.append(((labels - cold.mean).square() + grid.delta**2 / 12).log())
        eligible.append(features[start + cfg.warmup : stop])
        start = stop
    prior = pretrain.decoder_prior(streams, grid, cfg, bank)
    for col, z, target in (
        (prior.mean, features, y),
        (prior.variance, torch.cat(eligible), torch.cat(logs)[:, None]),
    ):
        assert col.rows == len(z)
        torch.testing.assert_close(col.gram, (z.T @ z) * (1000 / len(z)))
        torch.testing.assert_close(col.cross, (z.T @ target) * (1000 / len(z)))
    warm = score_blocks(symbols, grid, cfg, initial_bank=bank, prior=prior)
    assert warm.variance_factorizations == warm.factorizations
    with pytest.raises(ValueError, match="fixed bank"):
        score_blocks(symbols, grid, replace(cfg, method="turnover"), prior=prior)


def test_gradient_training_folds_activations_and_preserves_global_rng(small, monkeypatch):
    _, _, _, x, y, _ = small
    fold = pretrain._fold_bank
    observed = []

    def record(weight, bias, mean, scale):
        bank = fold(weight, bias, mean, scale)
        torch.testing.assert_close(
            _features(bank, x), (((x - mean) / scale) @ weight.T + bias).abs()
        )
        observed.append(bank)
        return bank

    monkeypatch.setattr(pretrain, "_fold_bank", record)
    rng = torch.random.get_rng_state()
    args = dict(
        width=6,
        alpha=1e-3,
        seed=17,
        recipe=pretrain.GradientRecipe(1e-3, 2, batch=16, resolve_every=3, polish_steps=3),
    )
    pretrain.gradient_bank(x, y, **args)
    pretrain.gradient_bank(x, y, **args)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert panel._bank_bytes(observed[0]) == panel._bank_bytes(observed[1])


def test_gradient_polish_backtracks_after_an_uphill_trial(small, monkeypatch):
    _, _, _, x, y, _ = small
    search = lbfgs._strong_wolfe
    recovered = []

    def track_search(evaluate, params, step, direction, loss, *args, **kwargs):
        trials = []

        def track_trial(params, step, direction):
            value, grad = evaluate(params, step, direction)
            trials.append(value)
            return value, grad

        result = search(track_trial, params, step, direction, loss, *args, **kwargs)
        if trials[0] > loss and len(trials) > 1:
            recovered.append(result[0] < loss and result[2] > 0)
        return result

    monkeypatch.setattr(lbfgs, "_strong_wolfe", track_search)
    pretrain.gradient_bank(
        x,
        y,
        width=6,
        alpha=1e-3,
        seed=17,
        recipe=pretrain.GradientRecipe(1e-3, 2, batch=16, resolve_every=3, polish_steps=30),
    )
    assert any(recovered)


@contextmanager
def _fd(path):
    path.mkdir(exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield fd
    finally:
        os.close(fd)


def test_all_families_smoke_freeze_resume_and_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "CAL_SEEDS", (800, 801, 802))
    monkeypatch.setattr(panel, "EVAL_SEEDS", tuple(range(900, 910)))
    monkeypatch.setattr(panel, "TRAIN_ECG", (100, 112, 208, 808))
    monkeypatch.setattr(panel, "EVAL_ECG", tuple(range(910, 920)))
    monkeypatch.setattr(panel, "RESERVE_ECG", (920,))
    monkeypatch.setattr(panel.ecg, "external_versions", lambda: {})
    settings = panel.Settings(
        n=1587,
        n_cal=833,
        width200=4,
        width400=6,
        snapshots=(0, 1, 2, 3, 4),
        bp_epochs=(1, 2),
        polish_steps=1,
        turnover_start=1000,
        comparator_cap=8,
    )

    def mock_ecg(data, ident, n):
        t = torch.arange(n, dtype=torch.float64)
        values = (t / 15).sin() + 0.1 * (t / (5 + ident % 7)).cos()
        item = _stream(values, panel.ecg.GRID)
        item.metadata.update(
            lead="MLII", paced=False, sample_rate=360, saturated=int(ident == 915)
        )
        return item

    monkeypatch.setattr(panel, "_ecg_stream", mock_ecg)
    execution = {"code_identity": "smoke"}
    sources = {family: panel.source_for(family, tmp_path, settings) for family in panel.FAMILIES}

    class Interrupted(Exception):
        pass

    save = panel._save

    def interrupt_at(key_name):
        def save_then_interrupt(journal, key, row):
            save(journal, key, row)
            if key == key_name:
                raise Interrupted

        return save_then_interrupt

    for family, source in sources.items():
        order = []
        read = source.read

        def log_read(ident, size):
            order.append(ident)
            return read(ident, size)

        source = replace(source, read=log_read)
        directory = tmp_path / family
        with _fd(directory) as fd:
            with pytest.raises(FileNotFoundError, match="frozen.json"):
                panel.evaluate(source, settings, tmp_path, fd, execution)
            assert order == []
            train = panel._training(source, settings)
            manifest = panel._prepare_manifest(source, settings, train, execution)

            def journal():
                return Journal(directory / "preparation_rows.json", manifest, fd)

            if family == "henon":
                with monkeypatch.context() as m, pytest.raises(Interrupted):
                    m.setattr(panel, "_save", interrupt_at("pre200@25"))
                    panel.prepare(source, settings, journal(), train)
                assert not (directory / "prepared.json").exists()
            result = panel.prepare(source, settings, journal(), train)
            assert order == list(train)
            prior = result["prior"]
            assert prior["rows"] == [
                len(train) * (settings.n - source.inherited["T200"].window - d) for d in (0, 500)
            ]
            prep_rows = journal().rows
            assert prep_rows["bp-tune-0.001-1"]["fit_ids"] == list(train)[:-1]
            assert prep_rows["bp-tune-0.001-1"]["validation_id"] == list(train)[-1]
            assert prep_rows["bp200"]["fit_ids"] == list(train)
            calibration = [row for k, row in prep_rows.items() if k.startswith("ecg3200/")]
            assert len(calibration) == (24 if family == "ecg" else 0)
            assert {row["cell"]["arm"]["name"] for row in calibration} == (
                {"fixed-3200", "refresh-3200"} if family == "ecg" else set()
            )
            assert all(row["record"] in panel.ecg.CAL_RECORDS for row in calibration)
            assert panel.prepare(source, settings, journal(), train) == result

    with _fd(tmp_path) as root_fd:
        frozen = panel.freeze(tmp_path, root_fd, "smoke")
        assert frozen == panel.freeze(tmp_path, root_fd, "smoke")
        file = tmp_path / "henon" / frozen["families"]["henon"]["banks"]["pre200"]["file"]
        original = file.read_bytes()
        file.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(ValueError, match="invalid frozen artifact"):
            panel.freeze(tmp_path, root_fd, "smoke")
        file.write_bytes(original)

    for family, source in sources.items():
        directory = tmp_path / family
        with _fd(directory) as fd:
            if family == "henon":
                with monkeypatch.context() as m, pytest.raises(Interrupted):
                    m.setattr(panel, "_save", interrupt_at("evaluate/900/pre200"))
                    panel.evaluate(source, settings, tmp_path, fd, execution)
                partial = json.loads((directory / "rows.json").read_bytes())["rows"]
                interim = panel.summarize(tmp_path)
                assert interim["hypothesis_count"] == 25
                assert interim["families"][family]["contrasts"]["P"]["p_holm"] == 1
            done = panel.evaluate(source, settings, tmp_path, fd, execution)
            assert done["row_count"] == (260 if family == "ecg" else 250)
            rows = json.loads((directory / "rows.json").read_bytes())["rows"]
            if family == "henon":
                assert all(rows[key] == row for key, row in partial.items())
            assert panel.evaluate(source, settings, tmp_path, fd, execution) == done

    summary = panel.summarize(tmp_path)
    assert summary["status"] == "complete"
    assert summary["hypothesis_count"] == 25
    assert len(summary["families"]["ecg"]["contrasts"]["P"]["leave_one_out_bps"]) == 10
    records = summary["families"]["ecg"]["ecg_records"]
    assert [r["id"] for r in records] == [910, 911, 912, 913, 914, 916, 917, 918, 919, 920]
    assert all(r["autocorrelation_distance"] >= 0 for r in records)
    assert _json(summary) == _json(panel.summarize(tmp_path))
    (tmp_path / "summary.json").write_bytes(_json(summary))
    monkeypatch.setattr(sys, "argv", ["watch_ct3", "--out", str(tmp_path), "--identity", "smoke"])
    assert watch_ct3.main() == 0

    done = tmp_path / "henon" / "complete.json"
    done.unlink()
    path = done.with_name("rows.json")
    payload = json.loads(path.read_bytes())
    row = payload["rows"]["evaluate/900/pre200"]
    row.update(status="failed", error="injected failure")
    row.pop("bps")
    path.write_bytes(_json(payload))
    reported = panel.summarize(tmp_path)["families"]["henon"]["contrasts"]
    assert {name for name, row in reported.items() if row["status"] == "missing_or_failed"} == {
        "P",
        "O",
        "A",
    }
    assert all(reported[name]["p_holm"] == 1 for name in ("P", "O", "A"))
