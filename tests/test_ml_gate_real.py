import json
from dataclasses import replace

import pytest
import torch

from benchmarks.ml_gate import analyze_real, real_data
from benchmarks.ml_gate.coupled import encoders, fit_decoders, fit_layer, shared_features
from benchmarks.ml_gate.real_data import ARMS, DATASETS, GATE_SEEDS, Cell
from benchmarks.ml_gate.tasks import DTYPE, subrng


@pytest.fixture(scope="module", autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_split_indices_are_disjoint_and_seeded():
    fit, val = real_data.split_indices(96, 30, 4)
    assert len(val) == 30
    torch.testing.assert_close(torch.cat((fit, val)).sort().values, torch.arange(96))
    fit_again, val_again = real_data.split_indices(96, 30, 4)
    assert torch.equal(fit, fit_again) and torch.equal(val, val_again)
    assert not torch.equal(val, real_data.split_indices(96, 30, 5)[1])


def test_housing_scaler_uses_only_fit_rows(monkeypatch):
    x = torch.randn((3100, 8), dtype=torch.float32, generator=subrng(4, "housing"))
    y, xt, yt = x[:, :1].clone(), x[:16] + 200, x[:16, :1].clone()
    fit, val = real_data.split_indices(len(x), 3000, 4)
    x[val] += 100

    def load_housing(seed, *, standardize, download_if_missing):
        assert seed == 4 and not standardize and not download_if_missing
        return x, y, xt, yt, {"raw_hashes": {"fake": "raw"}}

    monkeypatch.setattr(real_data, "_load_california_housing", load_housing)
    data = real_data.load_data(Cell("housing", 4, ARMS))
    assert data.fit.x.dtype == DTYPE
    torch.testing.assert_close(data.fit.x.mean(0), torch.zeros(8, dtype=DTYPE), atol=1e-6, rtol=0)
    torch.testing.assert_close(data.fit.x.std(0), torch.ones(8, dtype=DTYPE), atol=1e-6, rtol=0)
    assert data.val.x.min() > 50 and data.test.x.min() > 100
    torch.testing.assert_close(data.fit.y, y[fit].to(DTYPE))
    assert torch.equal(data.train.x[val], data.val.x)
    assert data.metadata["raw_hashes"] == {"fake": "raw"}
    assert data.metadata["processed_hashes"]["x_test"] == real_data._hash_tensor(
        data.test.x.float()
    )


def test_width_matched_arms_share_random_features(monkeypatch):
    data = real_data.load_data(Cell("mnist", 0, ARMS, smoke=True))
    seen = []

    def capture(*args):
        features = shared_features(*args)
        seen.append(features)
        return features

    monkeypatch.setattr(real_data, "shared_features", capture)
    for arm in ("S-4000", "A-4000", "C-4000"):
        real_data.fit_arm(data, 0, real_data.row_config(arm, True, 1))
    assert len(seen) == 3
    for features in seen[1:]:
        for actual, expected in zip(features, seen[0], strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("losses", ((3, 2, 2), (3, 2, 4), (6, 5, 4, 3, 2, 1)))
def test_strict_acceptance_and_frozen_full_refit(monkeypatch, losses):
    cell = Cell("mnist", 5, ARMS, smoke=True)
    data = real_data.load_data(cell)
    config = real_data.row_config("A-1000", True, 1)
    alpha_grid = config["alphas"]
    v, gains, centers = shared_features(cell.seed, 0, config["width"], data.fit.x.shape[1])
    attempted = []
    metrics = []
    reject = losses[-1] >= losses[-2]
    best = len(losses) - 1 - reject

    def fit_trial(x, y, xv, yv, e, g, c, alphas):
        step = len(attempted)
        assert x is data.fit.x and y is data.fit.y
        assert xv is data.val.x and yv is data.val.y
        layer = fit_layer(x, y, xv, yv, e, g, c, (alphas[step],))
        attempted.append(layer.output)
        layer.validation = yv + losses[step]
        return layer

    def metric_trial(fit, x):
        assert x is data.fit.x and fit is attempted[-1]
        diag = torch.arange(1, x.shape[1] + 1, dtype=DTYPE).roll(len(metrics))
        metrics.append(diag.diag())
        return metrics[-1]

    def refit(x, y, e, g, c, alphas):
        assert x is data.train.x and y is data.train.y
        assert len(x) == len(data.fit.x) + len(data.val.x)
        assert alphas == (alpha_grid[best],)
        torch.testing.assert_close(e, encoders(v, metrics[best - 1]))
        torch.testing.assert_close(g, gains)
        torch.testing.assert_close(c, centers)
        return fit_decoders(x, y, e, g, c, alphas)

    monkeypatch.setattr(real_data, "fit_layer", fit_trial)
    monkeypatch.setattr(real_data, "gradient_metric", metric_trial)
    monkeypatch.setattr(real_data, "fit_decoders", refit)
    result = real_data.fit_arm(data, cell.seed, config)
    assert [fit["accepted"] for fit in result["fits"]] == [True] * (best + 1) + [False] * reject
    assert result["n_accepted_updates"] == best
    assert result["pre_refit_test_score"] == result["fits"][best]["test_score"]
    assert result["final_refit"]["alpha"] == alpha_grid[best]


def test_smoke_is_deterministic_and_resumes_missing_arms(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    cell = Cell("housing", 1, ("S-1000", "A-1000"), smoke=True)
    kwargs = {"workers": 1, "threads": 1, "identity": "test"}
    assert real_data.run_cells([replace(cell, arms=("S-1000",))], a, **kwargs) == 1
    assert real_data.run_cells([cell], a, **kwargs) == 1
    before = a.read_bytes()
    assert real_data.run_cells([cell], a, **kwargs) == 0
    assert a.read_bytes() == before
    assert real_data.run_cells([cell], b, **kwargs) == 1

    def stable(value):
        if isinstance(value, dict):
            return {k: stable(v) for k, v in value.items() if k != "wall_seconds"}
        if isinstance(value, list):
            return [stable(v) for v in value]
        return value

    assert stable(json.loads(before)) == stable(json.loads(b.read_bytes()))

    payload = json.loads(before)
    payload["rows"][0]["dataset_metadata"]["fit_indices_hash"] = "stale"
    real_data.write_atomic(a, payload)
    assert real_data.run_cells([cell], a, **kwargs) == 1
    assert len(json.loads(a.read_bytes())["rows"]) == 3


def _registered_rows():
    def arm_score(dataset, arm):
        if arm == "A-4000":
            return 0.79 if dataset == "housing" else 0.81
        return 0.8 if arm == "S-8000" else 0.77

    return [
        {
            "dataset": dataset,
            "seed": seed,
            "arm": arm,
            "test_score": arm_score(dataset, arm),
            "code_identity": "current",
            "config": {"smoke": False},
            "dataset_metadata": {"raw_hashes": {"data": "same"}, "val_indices_hash": str(seed)},
        }
        for dataset in DATASETS
        for seed in GATE_SEEDS
        for arm in ARMS
    ]


def test_preregistered_verdict_with_margins_and_missing_pairs():
    rows = _registered_rows()

    def verdict():
        return analyze_real.verdict(analyze_real.criteria(rows))

    assert verdict() == "GO"
    for row in rows:
        if row["dataset"] == "housing" and row["arm"] == "A-2000":
            row["test_score"] = 0.766
    assert verdict() == "GO"
    for row in rows:
        if row["dataset"] == "mnist" and row["arm"] == "A-2000":
            row["test_score"] = 0.766
    assert verdict() == "NO-GO"
    rows.remove(next(row for row in rows if row["arm"] == "S-8000"))
    assert verdict() == "INCOMPLETE"


def test_registered_rows_exclude_probes_and_reject_inconsistent_inputs():
    first, second = _registered_rows()[:2]
    assert analyze_real.registered_rows(
        [
            first,
            {**first, "seed": 777},
            {**first, "config": {"smoke": True}},
            {**first, "code_identity": "old"},
        ],
        "current",
    ) == [first]
    with pytest.raises(ValueError, match="Duplicate G2 result row"):
        analyze_real.registered_rows([first, first], "current")
    with pytest.raises(ValueError, match="metadata differs between arms"):
        analyze_real.registered_rows([first, {**second, "dataset_metadata": {}}], "current")
