"""Reproduce the archived linear fit on Housing split 2829 and inspect its residuals."""

import json
from pathlib import Path

import scalar_data as data
import torch
from sklearn.datasets import fetch_california_housing

from benchmarks.sl_clean._c7_housing_exp import _load_california_housing

SEED = 2829
ARCHIVE = Path(__file__).resolve().parent / "archive" / "housing.json"


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    [saved] = [row for row in json.loads(ARCHIVE.read_text())["rows"] if row["seed"] == SEED]
    split = data.real_data.load_data(data.real_data.Cell(data.HOUSING, SEED, ()))
    assert split.metadata == saved["dataset_metadata"]

    x, _, test_x, _, _ = _load_california_housing(
        SEED, standardize=False, download_if_missing=False
    )
    fit_rows, _ = data.real_data.split_indices(len(x), len(split.val.x), SEED)
    fit_x = x[fit_rows]
    center = fit_x.mean(dim=0)
    scale = fit_x.std(dim=0).clamp_min(1e-8)
    assert torch.equal(split.fit.x, ((fit_x - center) / scale).to(split.fit.x))
    assert torch.equal(split.test.x, ((test_x - center) / scale).to(split.test.x))

    archived = saved["baselines"]["linear"]
    bias = split.fit.y.mean(0)
    model = data.ff._Ridge.fit(split.fit.x.T, split.fit.y - bias, (archived["alpha"], "trace"))
    val_prediction = model.predict(split.val.x.T).T + bias
    val_mse = (val_prediction - split.val.y).square().mean().item()
    assert val_mse == archived["val_mse"]
    prediction = model.predict(split.test.x.T) + bias
    truth = split.test.y.T
    score = data.r2(prediction, truth).item()
    assert score == archived["test_r2"]

    squared_error = (prediction - truth).square().flatten()
    total_error = squared_error.sum()
    worst = int(squared_error.argmax())
    feature = int(split.test.x[worst].abs().argmax())
    names = fetch_california_housing(download_if_missing=False).feature_names
    keep = torch.arange(len(squared_error)) != worst
    print(
        json.dumps(
            {
                "seed": SEED,
                "alpha": archived["alpha"],
                "validation_mse": val_mse,
                "test_r2": score,
                "test_rows": len(squared_error),
                "test_sse": total_error.item(),
                "worst_test_row_index": worst,
                "target": truth[0, worst].item(),
                "prediction": prediction[0, worst].item(),
                "largest_standardized_feature": names[feature],
                "feature_value": test_x[worst, feature].item(),
                "feature_value_in_fit_sd": split.test.x[worst, feature].item(),
                "feature_max_on_fit": fit_x[:, feature].max().item(),
                "worst_row_sse_fraction": (squared_error[worst] / total_error).item(),
                "next_row_sse_fraction": (squared_error.topk(2).values[1] / total_error).item(),
                "test_r2_without_worst_row_same_predictions": data.r2(
                    prediction[:, keep], truth[:, keep]
                ).item(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
