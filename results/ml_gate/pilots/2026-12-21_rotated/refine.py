"""Single analytic corrections to a three-axis candidate using only additive sums."""

import math

import pilot as p
import probe_cov
import torch

K = (4, 7, 10, 32)
ARMS = ("select", "unweighted", "fixed", "tangent", "tree", "free", "anchored", "plain")
RCOND = 1e-10
IDENTITY = torch.eye(3, dtype=p.DTYPE)
PAIRS = torch.triu_indices(3, 3, 1)
UPPER = IDENTITY[PAIRS[0], :, None] * IDENTITY[PAIRS[1], None, :]
SKEW = UPPER - UPPER.mT
STEPS = IDENTITY.new_tensor([2.0 ** (-i) for i in range(8)] + [0.0])


def bases():
    # Gaussian-orthonormal symmetric trace-free forms. Quadratic off-diagonals
    # evaluate to z1*z2, z1*z3, z2*z3. Seven independent harmonics remain at degree 3.
    diag = torch.diag_embed(IDENTITY.new_tensor([[1, -1, 0], [1, 1, -2]]))
    diag /= IDENTITY.new_tensor([2, math.sqrt(12)])[:, None, None]
    quadratic = torch.cat(((UPPER + UPPER.mT) / 2, diag))
    unit = torch.eye(27, dtype=p.DTYPE).reshape(27, 3, 3, 3)
    projected = torch.vmap(p.harmonic)(torch.vmap(p.sym)(unit))
    _, eigenvectors = torch.linalg.eigh(projected.flatten(1))
    cubic = eigenvectors[:, -7:].T.reshape(7, 3, 3, 3) / math.sqrt(6)
    return quadratic, cubic


B, C = bases()


def coefficients(theta):
    d, e, f, h, q = theta.unbind(-1)
    return torch.stack((d, e, f, h, d * q, e * q, h * q), -1)


def encode(coeff, axes):
    """Coordinates of a rotated square-free polynomial in the fixed 15-D basis."""
    u, v, z = axes.unbind(-2)
    linear = (coeff[..., :3, None] * axes).sum(-2)
    products = torch.stack(
        (
            u[..., :, None] * v[..., None, :],
            u[..., :, None] * z[..., None, :],
            v[..., :, None] * z[..., None, :],
        ),
        -3,
    )
    quadratic = (coeff[..., 3:6, None, None] * products).sum(-3)
    cubic = coeff[..., 6, None, None, None] * products[..., 0, :, :, None] * z[..., None, None, :]
    return torch.cat(
        (
            linear,
            2 * quadratic.flatten(-2) @ B.flatten(1).T,
            6 * cubic.flatten(-3) @ C.flatten(1).T,
        ),
        -1,
    )


def jacobian(theta):
    # Order: d1,d2,d3,h,q, then the three infinitesimal plane rotations.
    d, e, _, h, q = theta
    derivatives = torch.eye(7, dtype=p.DTYPE)[:5]
    derivatives[0, 4] = derivatives[1, 5] = derivatives[3, 6] = q
    derivatives[4, 4:] = torch.stack((d, e, h))
    fixed = encode(derivatives, IDENTITY)
    coeff = coefficients(theta)
    linear = coeff[:3] @ SKEW
    pair = (coeff[3:6, None, None] * UPPER).sum(0)
    pairs = SKEW.mT @ pair + pair @ SKEW
    # Every factor z_i in the cubic can receive the perturbation (S z)_i.
    cubic = (
        SKEW[:, 0] @ C[:, :, 1, 2].T + SKEW[:, 1] @ C[:, 0, :, 2].T + SKEW[:, 2] @ C[:, 0, 1, :].T
    )
    rotation = torch.cat((linear, 2 * pairs.flatten(1) @ B.flatten(1).T, 6 * coeff[6] * cubic), 1)
    return torch.cat((fixed, rotation)).T


def polynomial(vector, axes):
    m = vector[:3] @ axes
    h = axes.T @ (2 * (vector[3:8, None, None] * B).sum(0)) @ axes
    local = (vector[8:, None, None, None] * C).sum(0)
    cubic = torch.einsum("ijk,ia,jb,kc->abc", local, axes, axes, axes)
    return p.Polynomial(m, h, cubic)


def design(w, local):
    # Gaussian Fourier moments of harmonic forms. The envelope uses the ambient norm.
    quad = torch.einsum("ni,nj,bij->nb", local, local, B)
    cubic = torch.einsum("ni,nj,nk,bijk->nb", local, local, local, C)
    probes = torch.cat((local, -quad, -cubic), 1) * (-w.square().sum(1, keepdim=True) / 2).exp()
    return torch.cat((torch.eye(15, dtype=p.DTYPE)[:8], probes))


def inverse_map(matrix):
    # Moment inversion, unrelated to NEF ridge. The SVD threshold removes numerical
    # null directions and yields minimum Gaussian L2 norm in the unrestricted basis.
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    keep = s > s[0] * RCOND
    return (vh[keep].T / s[keep]) @ u[:, keep].T, dict(
        rank=int(keep.sum()), condition=float(s[0] / s[keep][-1])
    )


def refine(trees, base, m, h, probes, w):
    """Fit one width. No labels, direct third moments, clean energy or axes supplied."""
    if not trees:
        return dict.fromkeys(ARMS, base), dict(selected=None), None
    scores = torch.stack(
        [(t.polynomial().evaluate(w, True) - probes).square().sum() for t in trees]
    )
    idx = int(scores.argmin())
    t = trees[idx]
    axes = t.axes
    theta = torch.cat((t.d, torch.stack((t.a * t.d[0] * t.d[1], t.r * t.d[2]))))
    coeff = coefficients(theta)
    origin = encode(coeff, IDENTITY)
    local = w @ axes.T
    matrix = design(w, local)
    target = torch.cat((axes @ m, (B * (axes @ h @ axes.T)).sum((1, 2)), probes))
    residual = target - matrix @ origin
    cov = probe_cov.covariance(coeff, B, local, w - local @ axes, p.NOISE)
    vals, vecs = torch.linalg.eigh(cov)
    if vals[0] < -RCOND * vals[-1] or vals[-1] <= 0:
        raise ValueError("invalid plug-in covariance")
    floor = vals[-1] * RCOND
    whiten = vecs.T / vals.clamp_min(floor).sqrt()[:, None]
    a, b = whiten @ matrix, whiten @ target
    delta = whiten @ residual
    j = jacobian(theta)
    raw, _ = inverse_map(matrix @ j)
    fixed, fix_diag = inverse_map(a @ j[:, :5])
    joint, joint_diag = inverse_map(a @ j)
    free, free_diag = inverse_map(a)
    plain, _ = inverse_map(matrix)
    correction = joint @ delta

    # Keep covariance, target, and polynomial coordinates frozen during retraction.
    angles = (correction[5:, None, None] * SKEW).sum(0)
    rotations = torch.matrix_exp(STEPS[:, None, None] * angles)
    trial = coefficients(theta + STEPS[:, None] * correction[:5])
    candidates = encode(trial, rotations)
    losses = (candidates @ a.T - b).square().sum(1)
    best = int(losses.argmin())
    predictions = {
        "select": origin,
        "unweighted": origin + j @ (raw @ residual),
        "fixed": origin + j[:, :5] @ (fixed @ delta),
        "tangent": origin + j @ correction,
        "tree": candidates[best],
        "free": free @ b,
        "plain": plain @ target,
        "anchored": origin + free @ delta,
    }
    diag = dict(
        selected=idx,
        step=float(STEPS[best]),
        loss_before=float(losses[-1]),
        loss_after=float(losses[best]),
        cov_floored=int((vals < floor).sum()),
        fixed=fix_diag,
        joint=joint_diag,
        free=free_diag,
    )
    return (
        {name: polynomial(v, axes) for name, v in predictions.items()},
        diag,
        rotations[best] @ axes,
    )
