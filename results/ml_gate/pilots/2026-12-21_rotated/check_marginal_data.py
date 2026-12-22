"""Check task compatibility, representability and evaluation isolation."""

import marginal_data as md
import torch


def test_unchanged_tasks_and_new_targets():
    x, noisy, _, teacher, rms, cal = md.prepare(995)
    original = md.t.Teachers(teacher.pop, cal)
    _, noise, _ = md.u.p.streams(995, 3, md.u.N)
    expected = (
        original.targets(x)
        + md.u.p.NOISE * noise[:, None] * original.targets(cal).square().mean(0).sqrt()
    )
    torch.testing.assert_close(noisy[:, :-2], expected, rtol=0, atol=0)
    clean = teacher.targets(x)[:, -2:]
    torch.testing.assert_close(noisy[:, -2:], clean + md.u.p.NOISE * noise[:, None] * rms[-2:])
    h = md.radius(x)
    torch.testing.assert_close(clean[:, 1] - clean[:, 0], h - md.radius(cal).mean())
    torch.testing.assert_close(clean[:, 0] + teacher.shell_means[0], (5 * h).cos() + (5 * h).sin())


def test_known_composition_and_independent_transforms():
    x, noisy, _, teacher, _, _ = md.prepare(996)
    test = md.u.inputs(996, "test", 512)
    rng = torch.get_rng_state()
    preds = md.references(996, x, noisy[:, -2:], test)
    prefix = md.references(996, x, noisy[:, -2:], test[:87])
    assert torch.equal(rng, torch.get_rng_state())
    assert set(preds) | {"index_alignment"} == set(md.DIAGNOSTICS)
    for name, values in preds.items():
        torch.testing.assert_close(values[:, :87], prefix[name])
    assert (md.scores(preds["oracle_r2"], teacher.targets(test)[:, -2:]) > 0.999).all()
    assert md.quadratics(x).shape[1] + md.harmonics(test.T[:, None]).size(1) == md.g.WIDTH
    # The index direction is invariant to rescaling and sign of all labels.
    negated = md.references(996, x, -noisy[:, -2:], test)
    for name in preds:
        torch.testing.assert_close(preds[name], -negated[name])
    torch.testing.assert_close(md.alignment(-md.radius(test)[None], test), test.new_ones(1))
