"""Check batched mutation choices against independent single-task fits."""

import fitness as f
import pytest
import torch
from torch.nn.functional import normalize


def basis(x, directions, kind):
    phase = x @ directions.T
    if kind == "abs":
        return phase.abs().T
    phase = phase * x.new_tensor([1.25, 2.5] * 3)
    return (phase.cos() + phase.sin()).T


def scalar_fit(raw, noisy, outer):
    train = raw[:, : f.FIT]
    bias = noisy[: f.FIT].mean().view(1, 1)
    centered = noisy[: f.FIT, None] - bias
    first = f.ff._Ridge.fit(train, centered, f.ff.ALPHA)
    z = first.predict(train) + bias
    center, scale = f.ff._normalizer(z)
    second = f.ff._Ridge.fit(
        f.ff._outer_features(((z - center) / scale).unsqueeze(1), outer),
        centered[None],
        f.ff.OUTER_ALPHA,
    )
    return f.ff._GroupFit(first, center, scale, second), bias


def scalar_path(x, y, directions, noise, kind, arm, outer):
    rank = slice(f.FIT, f.RANK_END)

    def fit(unit_bank):
        raw = basis(x, unit_bank, kind)
        model, bias = scalar_fit(raw, y, outer)
        immediate, later = model.predict(raw[:, rank], bias, outer)
        pred = immediate if arm == "now" else later
        return float((pred - y[rank]).square().mean()), model, bias

    history = []
    active = fit(directions)
    for i, perturbation in enumerate(noise, 1):
        proposals = directions[None].expand(f.SLOTS, -1, -1).clone()
        for slot in range(f.SLOTS):
            proposals[slot, slot] = normalize(
                perturbation[slot]
                if i % f.RESTART == 0
                else directions[slot] + f.STEP * perturbation[slot],
                dim=0,
            )
        candidates = [active, *(fit(proposal) for proposal in proposals)]
        winner = min(range(len(candidates)), key=lambda j: candidates[j][0])
        active = candidates[winner]
        if winner:
            directions = proposals[winner - 1]
        history.append(winner)
    _, model, bias = active
    return history, directions, model.predict(basis(x[-23:], directions, kind), bias, outer)


@pytest.mark.parametrize("outer", ("fourier", "abs"))
def test_scalar_path_and_fixed_references(outer, monkeypatch):
    seed = 996
    x, noisy, teacher, _, _ = f.fd.prepare(seed)
    features = teacher.features(x)
    directions = teacher.directions[:, :12]
    noise = f.innovations(seed)
    noisy = noisy[:, f.TRANSFER][:, [2, 7]]
    models, bias, _, _, histories = f.fit(x, features, directions, noisy, noise, outer)
    with monkeypatch.context() as patch:
        patch.setattr(f.ff, "PREFIX", f.FIT)
        fixed = f.ff.fit(features, noisy, outer)
        first, second, flat = fixed.predict(features[-23:])
    for i, kind in enumerate(f.KINDS):
        group = directions[:, i * f.SLOTS : (i + 1) * f.SLOTS].T
        for arm in ("now", "next"):
            name = arm + "_" + kind
            expected, units, pred = scalar_path(x, noisy[:, 1], group, noise, kind, arm, outer)
            assert [winners[1] for winners, *_ in histories[name]] == expected
            model = models[name]
            torch.testing.assert_close(model.directions[1], units)
            found = model.predict(model.raw(x[-23:], features[-23:]), bias, outer)
            for a, b in zip(found, pred, strict=True):
                torch.testing.assert_close(a[1], b[0], rtol=1e-9, atol=1e-10)
    for i, name in enumerate(f.ff.GROUPS):
        model = models[name]
        p, q = model.predict(model.raw(x[-23:], features[-23:]), bias, outer)
        torch.testing.assert_close(p, first[:, i])
        torch.testing.assert_close(q, second[:, i])
    model = models["flat"]
    assert model.second is None
    _, predicted_flat = model.predict(model.raw(x[-23:], features[-23:]), bias, outer)
    torch.testing.assert_close(predicted_flat, flat)


def test_suffix_cannot_change_models_or_mutation_paths():
    seed = 997
    x, noisy, teacher, _, _ = f.fd.prepare(seed)
    y = noisy[:, f.TRANSFER][:, :2]
    args = (x, teacher.features(x), teacher.directions[:, :12])
    noise = f.innovations(seed)
    models, bias, mse, _, paths = f.fit(*args, y, noise, "fourier")
    changed = y.clone()
    changed[f.RANK_END :] += 10
    altered, bias2, mse2, choices, paths2 = f.fit(*args, changed, noise, "fourier")
    assert paths == paths2
    for name in f.NAMES:
        assert models[name].digest(0, bias) == altered[name].digest(0, bias2)
        torch.testing.assert_close(
            mse[name]["rank_second"], mse2[name]["rank_second"], rtol=0, atol=0
        )
        assert torch.all(mse2[name]["val_second"] != mse[name]["val_second"])
    for arm, names in f.MENUS.items():
        for j, choice in enumerate(choices[arm]):
            assert names[choice] == min(names, key=lambda n: mse2[n]["val_second"][j])


def test_constant_targets_keep_parent_and_choose_flat():
    seed = 998
    x, noisy, teacher, _, _ = f.fd.prepare(seed)
    y = torch.full_like(noisy[:, :1], 2)
    models, _, _, choices, paths = f.fit(
        x, teacher.features(x), teacher.directions[:, :12], y, f.innovations(seed), "abs"
    )
    assert all(menu[choices[arm][0]] == "flat" for arm, menu in f.MENUS.items())
    for name, history in paths.items():
        assert all(
            winners == [0] and scores == [[0.0] * (f.SLOTS + 1)] for winners, scores, _ in history
        )
        start = f.KINDS.index(models[name].kind) * f.SLOTS
        torch.testing.assert_close(
            models[name].directions[0], teacher.directions[:, start : start + f.SLOTS].T
        )
