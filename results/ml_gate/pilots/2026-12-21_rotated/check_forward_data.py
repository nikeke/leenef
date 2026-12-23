"""Task definitions, shared streams and consistency with the earlier shell controls."""

import forward_data as fd
import torch


def test_grid_and_shells():
    state = torch.random.get_rng_state()
    x, noisy, teacher, rms, calibration = fd.prepare(995)
    assert torch.equal(state, torch.random.get_rng_state())
    assert len(set(fd.FAMILIES)) == 50
    assert len(fd.PRIMARY) == 36 and len(fd.TRANSFER) == 12
    old_x, old_noisy, _, _, old_rms, _ = fd.md.prepare(995)
    torch.testing.assert_close(x, old_x)
    torch.testing.assert_close(noisy[:, -2:], old_noisy[:, -2:])
    torch.testing.assert_close(rms[-2:], old_rms[-2:])
    truth, hidden = teacher.targets(calibration)
    torch.testing.assert_close(truth.mean(0), truth.new_zeros(50))
    torch.testing.assert_close(hidden[:, :-2].mean(0), truth.new_zeros(48))
    torch.testing.assert_close(hidden[:, :-2].square().mean(0), truth.new_ones(48))
    residual = (noisy - teacher.targets(x)[0]) / rms
    torch.testing.assert_close(residual, residual[:, :1].expand_as(residual))
    for j, name in enumerate(fd.GRID):
        kind, link, v = name.split("_")
        h = teacher.latents(x)[:, fd.KINDS.index(kind)]
        wave = (4.25 * h).cos() + (4.25 * h).sin()
        raw = (wave if link == "wave" else h.abs()) + dict(v0=0, v03=0.3, v1=1)[v] * h
        torch.testing.assert_close(raw, teacher.targets(x)[0][:, j] + teacher.means[j])


def test_basis_and_rotation():
    x, _, teacher, _, _ = fd.prepare(996)
    f = teacher.features(x)
    assert f.shape == (4000, 49)
    torch.testing.assert_close(f[:, :3], x)
    torch.testing.assert_close(f[:, 3:9], fd.md.quadratics(x))
    rotated = teacher.features(x @ teacher.rotation)
    h = teacher.raw(x)
    for features, start in ((f, 3), (rotated, 5)):
        torch.testing.assert_close(h[:, start], features[:, 9:15] @ teacher.weights[0])
        torch.testing.assert_close(h[:, start + 1], features[:, 15:21] @ teacher.weights[1])
    torch.testing.assert_close(f[:, 21:35].square() + f[:, 35:].square(), x.new_ones(len(x), 14))
    assert not torch.allclose(h[:, 3:5], h[:, 5:7])
