"""Synthetic checks for the forward selection and its fit/validation split."""

import forward_fit as f
import pytest
import torch


def _data():
    rng = torch.Generator().manual_seed(174)
    x = torch.randn(4000, 49, dtype=torch.float64, generator=rng)
    x[f.PREFIX :] *= 1.7
    x[f.PREFIX :] += 0.5
    first = 6.1 + 1.05 * x[:, 0] + 1.8 * (2.0 * x[:, 3]).cos() + 0.35 * x[:, 3]
    second = -3.6 + 1.8 * x[:, 9] + 0.9 * x[:, 17].abs()
    y = torch.stack((first, second), dim=1)
    test = torch.randn(1031, 49, dtype=torch.float64, generator=rng) + 0.3
    return x, y, test


def _ridge(train, evaluate, targets, alpha):
    """Independent ridge reference using singular values of the design matrix."""
    center = train.mean(0)
    scale = train.std(0, correction=0)
    scale[scale == 0] = 1
    standardized = (train - center) / scale
    u, s, vh = torch.linalg.svd(standardized, full_matrices=False)
    ridge = alpha * max(1.0, float(s.square().sum()) / len(s))
    bias = targets.mean(0)
    weights = vh.T @ ((s / (s.square() + ridge))[:, None] * (u.T @ (targets - bias)))
    return ((evaluate - center) / scale) @ weights + bias


def _outer(prediction, fit_prediction, outer):
    z = (prediction - fit_prediction.mean()) / fit_prediction.std(correction=0)
    if outer == "fourier":
        angle = z[:, None] * (0.4 * torch.arange(1, 15, dtype=z.dtype))
        return torch.cat((z[:, None], angle.cos(), angle.sin()), dim=1)
    centers = torch.linspace(-3, 3, 28, dtype=z.dtype)
    return torch.cat((z[:, None], (z[:, None] - centers).abs()), dim=1)


@pytest.mark.parametrize("outer", ["fourier", "abs"])
def test_matches_direct_ridge(outer):
    x, y, test = _data()
    m = f.fit(x, y, outer)
    first, second, flat = m.predict(torch.cat((x[f.PREFIX :], test)))
    assert first.shape == second.shape == (2, 5, 2031)
    assert flat.shape == (2, 2031)
    selected = m.predict_next(torch.cat((x[f.PREFIX :], test)))
    torch.testing.assert_close(selected, second[torch.arange(2), m.next], rtol=0, atol=0)
    features = torch.cat((x, test))
    torch.testing.assert_close(flat.T, _ridge(x[:3000], features[3000:], y[:3000], 1e-6))

    for i, (start, end) in enumerate(((0, 3), (3, 9), (9, 15), (15, 21), (0, 21))):
        group = features[:, start:end]
        predictions = _ridge(group[:3000], group, y[:3000], 1e-6)
        torch.testing.assert_close(first[:, i].T, predictions[3000:])
        for j in range(2):
            design = _outer(predictions[:, j], predictions[:3000, j], outer)
            expected = _ridge(design[:3000], design[3000:], y[:3000, j : j + 1], 1e-3)
            torch.testing.assert_close(second[j, i], expected[:, 0])

    for predictions, mse, choice in ((first, m.val_first, m.now), (second, m.val_second, m.next)):
        expected = (predictions[:, :, :1000] - y[3000:].T[:, None]).square().mean(-1)
        torch.testing.assert_close(mse, expected)
        assert torch.equal(choice, expected.argmin(1))


def test_validation_changes_decisions_only():
    x, y, test = _data()
    shifted_x = x.clone()
    shifted_x[f.PREFIX :] = test[:1000] * 2
    original = f.fit(x, y, "fourier")
    first_val, second_val, _ = original.predict(shifted_x[f.PREFIX :])
    valid_y = y.clone()
    valid_y[f.PREFIX :] = first_val[:, 0].T
    linear = f.fit(shifted_x, valid_y, "fourier")
    valid_y[f.PREFIX :] = first_val[:, 2].T
    absolute = f.fit(shifted_x, valid_y, "fourier")
    valid_y[f.PREFIX :] = second_val[:, 1].T
    quadratic_outer = f.fit(shifted_x, valid_y, "fourier")
    assert linear.now.tolist() == [0, 0]
    assert absolute.now.tolist() == [2, 2]
    assert quadratic_outer.next.tolist() == [1, 1]
    assert not torch.equal(quadratic_outer.now, quadratic_outer.next)
    assert linear.digest(0) != absolute.digest(0)
    for model in (linear, absolute, quadratic_outer):
        for actual, expected in zip(model.predict(test), original.predict(test), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_constant_label_ties_and_task_digest():
    x, y, test = _data()
    y[:, 0] = 2.5
    original = f.fit(x, y, "abs")
    assert original.now[0] == original.next[0] == 0
    torch.testing.assert_close(original.val_first[0], torch.zeros_like(original.val_first[0]))
    torch.testing.assert_close(original.val_second[0], torch.zeros_like(original.val_second[0]))
    for predictions in original.predict(test):
        assert torch.equal(predictions[0], torch.full_like(predictions[0], 2.5))

    y[: f.PREFIX, 1] += 0.25 * x[: f.PREFIX, 6]
    changed = f.fit(x, y, "abs")
    assert len(original.digest(0)) == 64
    assert original.digest(0) == changed.digest(0)
    assert original.digest(1) != changed.digest(1)


def test_shuffled_first_labels():
    x, y, test = _data()
    normal = f.fit(x, y, "fourier")
    perm = torch.randperm(f.PREFIX, generator=torch.Generator().manual_seed(37))
    shuffled_y = y[: f.PREFIX][perm]
    shuffled = f.fit(x, y, "fourier", first_labels=shuffled_y)
    first, second, flat = shuffled.predict(test)
    normal_first, normal_second, normal_flat = normal.predict(test)
    assert not torch.allclose(first, normal_first)
    assert not torch.allclose(second, normal_second)
    torch.testing.assert_close(flat, normal_flat, rtol=0, atol=0)

    group = torch.cat((x[: f.PREFIX, :3], test[:, :3]))
    predictions = _ridge(group[: f.PREFIX], group, shuffled_y, 1e-6)
    torch.testing.assert_close(first[:, 0].T, predictions[f.PREFIX :])
    design = _outer(predictions[:, 0], predictions[: f.PREFIX, 0], "fourier")
    expected = _ridge(design[: f.PREFIX], design[f.PREFIX :], y[: f.PREFIX, :1], 1e-3)
    torch.testing.assert_close(second[0, 0], expected[:, 0])
