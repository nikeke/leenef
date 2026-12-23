"""Check analytic joint feedback, the shared starts, and validation isolation."""

import fitness as f
import joint_fit as jf
import pytest
import scalar_feedback as sf
import torch
from torch.nn.functional import normalize

from leenef.solvers import solve_from_normal_equations


def draw(stream, *shape):
    p = f.fd.u.p
    return torch.randn(*shape, dtype=p.DTYPE, generator=p.subrng(995, stream))


def bank(rows=73, tasks=2, width=6, dim=3):
    x = draw("joint_check_x", rows, dim)
    directions = normalize(draw("joint_check_e", tasks, width, dim), dim=-1)
    gains = torch.linspace(0.7, 2.5, width, dtype=x.dtype)
    centers = draw("joint_check_centers", width, dim)
    return x, directions, gains, centers


@pytest.mark.parametrize("kind", ["wave", "abs"])
def test_standardized_activity_and_retracted_readout_derivatives(kind):
    x, directions, gains, centers = bank()
    directions = directions[:, None]
    projected = jf._projection(x, directions, centers)

    def standardized(e):
        raw = jf.activities(x, e, gains, centers, kind)
        center, scale = jf.ff._normalizer(raw)
        return (raw - center) / scale, scale

    a, scale = standardized(directions)
    w = sf.unit_index(a, draw("joint_check_w", 2, 1, 1, 6)).squeeze(-2)
    z = (w.unsqueeze(-2) @ a).squeeze(-2)
    dw, de = draw("joint_check_dw", *w.shape), draw("joint_check_de", *directions.shape)
    action = torch.cat((dw, de.flatten(-2)), dim=-1)
    gradient = jf._direction_gradient(
        projected, directions, gains, x - centers[:, None], a, scale, kind
    )
    design, radial = jf._joint_design(a, w, z, gradient)
    dz = (design @ action.unsqueeze(-1)).squeeze(-1)

    outer = f.outer_features(z, jf.OUTER)
    y = draw("joint_check_y", 2, 1, x.size(0), 1)
    readout = jf.ff._Ridge.fit(outer, y, jf.ff.OUTER_ALPHA)

    def perturb(step):
        e = normalize(directions + step * de, dim=-1)
        a_step, _ = standardized(e)
        w_step = sf.unit_index(a_step, (w + step * dw).unsqueeze(-2))
        index = (w_step @ a_step).squeeze(-2)
        prediction = readout.predict(f.outer_features(index, jf.OUTER)).squeeze(-2)
        return a_step, index, prediction

    if kind == "abs":
        assert projected.abs().amin() > 1e-5
    eps = 1e-6
    minus = perturb(-eps)
    plus = perturb(eps)
    da = (gradient * de.unsqueeze(-2)).sum(-1)
    dy = sf.sensitivity(z, outer, readout, jf.OUTER) * dz
    for analytical, lo, hi in zip((da, dz, dy), minus, plus, strict=True):
        torch.testing.assert_close(analytical, (hi - lo) / (2 * eps), rtol=1e-7, atol=1e-7)

    # Standardization kills the activity mean and RMS directions. The index
    # retraction removes the scalar radial contribution from both parameter blocks.
    torch.testing.assert_close(da.mean(-1), torch.zeros_like(da[..., 0]), rtol=0, atol=1e-14)
    torch.testing.assert_close((a * da).mean(-1), torch.zeros_like(da[..., 0]), rtol=0, atol=1e-14)
    radial_move = (z * (da * w.unsqueeze(-1)).sum(-2)).mean(-1)
    torch.testing.assert_close((radial[..., w.size(-1) :] * de.flatten(-2)).sum(-1), radial_move)
    torch.testing.assert_close((dz * z).mean(-1), torch.zeros_like(z[..., 0]), rtol=0, atol=1e-14)


def test_frozen_block_reduces_to_scalar_feedback():
    x, directions, gains, centers = bank()
    raw = jf.activities(x, directions, gains, centers, "wave")
    center, scale = jf.ff._normalizer(raw)
    fixed_a = (raw - center) / scale
    w = sf.unit_index(fixed_a, draw("joint_frozen_w", 2, 3, 6))
    z = w @ fixed_a
    directions = directions[:, None].expand(-1, 3, -1, -1)
    a = fixed_a[:, None].expand(-1, 3, -1, -1)
    gradient = jf._direction_gradient(
        jf._projection(x, directions, centers),
        directions,
        gains,
        x - centers[:, None],
        a,
        scale[:, None],
        "wave",
    )
    design, radial = jf._joint_design(a, w, z, gradient)
    scalar_design, scalar_radial = sf.tangent(fixed_a, z)
    torch.testing.assert_close(design[..., :6], scalar_design)
    torch.testing.assert_close(radial[..., :6], scalar_radial)

    # Remove the frozen columns before computing the ridge trace denominator.
    sensitivity = draw("joint_frozen_sensitivity", *z.shape)
    residual = 100 * draw("joint_frozen_residual", *z.shape)
    active = design[..., :6]
    weighted = active * sensitivity.unsqueeze(-1)
    delta_w = solve_from_normal_equations(
        weighted.mT @ weighted, weighted.mT @ residual.unsqueeze(-1), alpha=sf.FEEDBACK_ALPHA
    ).squeeze(-1)
    delta = torch.cat((delta_w, torch.zeros_like(directions.flatten(-2))), dim=-1)
    dw, de = jf._bounded_step(delta, design, radial, w, directions)
    torch.testing.assert_close(de, torch.zeros_like(de), rtol=0, atol=0)
    torch.testing.assert_close(
        sf.unit_index(fixed_a, w + dw),
        sf.update(fixed_a, w, z, sensitivity, residual),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(("slope", "bound"), [(0.125, 1.0), (1.0, 2.25)])
def test_either_cap_shrinks_both_parameter_blocks(slope, bound):
    x, *_ = bank()
    e = x.new_tensor([[[[1.0, 0.0]]]])
    w = x.new_tensor([[[0.5]]])
    design = x.new_tensor([[[[-slope, 0.0, -0.25], [slope, 0.0, 0.25]]]])
    radial = x.new_tensor([[[0.2, 0.0, -0.1]]])
    delta = x.new_tensor([[[2.0, 1e6, 1.0]]])
    dw, de = jf._bounded_step(delta, design, radial, w, e)
    shrink = sf.CAP / bound
    torch.testing.assert_close(dw, x.new_tensor([[[1.85 * shrink]]]), rtol=1e-15, atol=1e-15)
    torch.testing.assert_close(de, x.new_tensor([[[[0.0, shrink]]]]), rtol=0, atol=0)
    assert float((e * de).sum()) == 0
    assert float(de.norm()) <= sf.CAP
    assert float((design @ (delta.unsqueeze(-1) * shrink)).square().mean().sqrt()) <= sf.CAP


def test_initial_wave_and_starts_match_scalar_fit():
    x, directions, _, centers = bank()
    gains = x.new_tensor([1.25, 2.5] * 3)
    centers = torch.zeros_like(centers)
    raw = jf.activities(x, directions, gains, centers, "wave")
    torch.testing.assert_close(raw, f.activities(x, directions, "wave"), rtol=0, atol=0)
    draws = sf.directions(995, directions.size(-2))
    y = draw("joint_shared_y", 2, len(x))
    fit_raw = jf.activities(x[:50], directions, gains, centers, "wave")
    val_raw = jf.activities(x[50:], directions, gains, centers, "wave")
    torch.testing.assert_close(fit_raw, raw[..., :50], rtol=0, atol=1e-14)
    torch.testing.assert_close(val_raw, raw[..., 50:], rtol=0, atol=1e-14)
    scalar = sf.fit(fit_raw, val_raw, y[:, :50], y[:, 50:], draws, jf.OUTER)
    joint = jf.fit(x[:50], x[50:], y[:, :50], y[:, 50:], directions, gains, centers, "wave", draws)
    torch.testing.assert_close(
        joint.trajectory_mse[:, 0], scalar.trajectory_mse[:, 0], rtol=0, atol=0
    )
    assert joint.trajectory_mse.shape == (2, sf.STEPS + 1, sf.STARTS)
    torch.testing.assert_close(
        joint.steps * sf.STARTS + joint.starts, joint.trajectory_mse.flatten(1).argmin(1)
    )
    z, _ = joint.predict(x[:50])
    torch.testing.assert_close(z.mean(-1), torch.zeros_like(z[:, 0]), rtol=0, atol=1e-14)
    torch.testing.assert_close(z.square().mean(-1), torch.ones_like(z[:, 0]), rtol=0, atol=1e-14)
    torch.testing.assert_close(
        joint.selected.directions.norm(dim=-1),
        torch.ones_like(directions[..., 0]),
        rtol=0,
        atol=1e-14,
    )
    _, pred = joint.predict(x[50:])
    torch.testing.assert_close((pred - y[:, 50:]).square().mean(-1), joint.selected.mse)
    replay = jf.fit(
        x[:50], x[50:], y[:, :50], y[:, 50:], directions, gains, centers, "wave", draws
    )
    assert [joint.model_hash(j) for j in range(2)] == [replay.model_hash(j) for j in range(2)]


def test_validation_changes_selection_only(monkeypatch):
    x, directions, gains, centers = bank(tasks=1, width=32, dim=8)
    y = draw("joint_isolation_y", 1, len(x))
    update = jf._update
    trajectory = []

    def record(*args):
        w, e = update(*args)
        trajectory.append((w.clone(), e.clone()))
        return w, e

    monkeypatch.setattr(jf, "_update", record)
    first = jf.fit(
        x[:50],
        x[50:],
        y[:, :50],
        y[:, 50:],
        directions,
        gains,
        centers,
        "abs",
        None,
        ridge_only=True,
    )
    second = jf.fit(
        x[:50],
        -x[50:],
        y[:, :50],
        -100 * y[:, 50:],
        directions,
        gains,
        centers,
        "abs",
        None,
        ridge_only=True,
    )
    assert len(trajectory) == sf.STEPS * 2
    for before, after in zip(trajectory[: sf.STEPS], trajectory[sf.STEPS :], strict=True):
        for v1, v2 in zip(before, after, strict=True):
            torch.testing.assert_close(v1, v2, rtol=0, atol=0)
    assert first.trajectory_mse.shape == second.trajectory_mse.shape == (1, sf.STEPS + 1, 1)
    assert first.starts.item() == second.starts.item() == 0
    assert not torch.equal(first.trajectory_mse, second.trajectory_mse)
