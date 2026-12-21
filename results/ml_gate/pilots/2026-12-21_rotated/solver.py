"""Enumerate three-leaf trees from first and second label moments."""

import math

import torch

_EPS = 64 * torch.finfo(torch.float64).eps
_MOMENT_TOL = 1e-7


def _quartic_roots(eigenvalues, overlap):
    left = eigenvalues.roll(1)
    right = eigenvalues.roll(2)
    # In the eigenbasis, adj(H - zI)m has components m_i (left_i - z)(right_i - z).
    p0 = overlap * left * right
    p1 = -overlap * (left + right)
    p2 = overlap
    coefficients = torch.stack(
        (
            (eigenvalues * p0) @ p0,
            2 * ((eigenvalues * p0) @ p1),
            (eigenvalues * p1) @ p1 + 2 * ((eigenvalues * p0) @ p2),
            2 * ((eigenvalues * p1) @ p2),
            (eigenvalues * p2) @ p2,
        )
    )
    significant = torch.where(coefficients.abs() > _EPS * coefficients.abs().max())[0]
    if not significant.numel() or int(significant[-1]) == 0:
        return torch.empty(0, dtype=torch.complex128), 0
    degree = int(significant[-1])
    companion = torch.eye(degree, dtype=torch.float64).roll(1, dims=0)
    companion[:, -1] = -coefficients[:degree] / coefficients[degree]
    return torch.linalg.eigvals(companion), degree


def _refine_real_roots(roots, eigenvalues, overlap):
    if not roots.numel():
        return roots.real
    near_real = roots.imag.abs() <= _MOMENT_TOL * roots.real.abs().clamp_min(1)
    real = roots.real[near_real]
    root_scale = real.abs().clamp_min(1)
    left = (eigenvalues.roll(1) - real[:, None]) / root_scale[:, None]
    right = (eigenvalues.roll(2) - real[:, None]) / root_scale[:, None]
    p = overlap * left * right
    p_derivative = -overlap * (left + right) / root_scale[:, None]
    weighted = eigenvalues * p
    value = (weighted * p).sum(dim=1)
    derivative_terms = 2 * weighted * p_derivative
    derivative = derivative_terms.sum(dim=1)
    step = value / derivative

    # Keep the correction in the root's neighborhood and preserve exact zero roots.
    distances = (roots[:, None] - roots).abs()
    distances.fill_diagonal_(math.inf)
    radius = torch.minimum(distances.min(dim=1).values[near_real], root_scale) / 4
    simple = derivative.abs() > _EPS * derivative_terms.abs().sum(dim=1)
    refine = simple & (roots.imag[near_real] == 0) & (real != 0) & (step.abs() < radius)
    return torch.where(refine, real - step, real)


def _candidate(root, eigenvalues, eigenvectors, overlap, m, H):
    # Rescale the adjugate before forming the product for a large root.
    offsets = (eigenvalues - root) / max(1.0, abs(root))
    adjugate_m = overlap * offsets.roll(1) * offsets.roll(2)
    adjugate_norm = torch.linalg.vector_norm(adjugate_m)
    if adjugate_norm <= _EPS:
        return None
    singleton = eigenvectors @ (adjugate_m / adjugate_norm)
    singleton_overlap = m @ singleton
    projected = m - singleton_overlap * singleton
    projected_norm = torch.linalg.vector_norm(projected)
    if singleton_overlap.abs() <= _EPS or projected_norm <= _EPS:
        return None

    first = projected / projected_norm
    plane = torch.stack((first, torch.linalg.cross(singleton, first)), dim=1)
    compression = plane.T @ H @ plane
    if torch.linalg.matrix_norm(compression) > _EPS:
        _, directions = torch.linalg.eigh(compression)
        plane = plane @ directions
    sibling_1 = (plane[:, 0] + plane[:, 1]) / math.sqrt(2)
    sibling_2 = (plane[:, 0] - plane[:, 1]) / math.sqrt(2)
    axes = torch.stack((sibling_1, sibling_2, singleton))
    d = axes @ m
    if d.abs().min() <= _EPS:
        return None
    a = (sibling_1 @ H @ sibling_2) / (d[0] * d[1])
    r = -root / d[2].square()
    h12 = a * d[0] * d[1]
    h13, h23 = r * d[2] * d[:2]
    zero = torch.zeros_like(h12)
    latent_H = torch.stack((zero, h12, h13, h12, zero, h23, h13, h23, zero)).reshape(3, 3)
    if torch.linalg.vector_norm(axes.T @ d - m) > _MOMENT_TOL * torch.linalg.vector_norm(
        m
    ) or torch.linalg.matrix_norm(
        axes.T @ latent_H @ axes - H
    ) > _MOMENT_TOL * torch.linalg.matrix_norm(H):
        return None
    return axes, float(a), float(r)


def enumerate_trees(m, H):
    """Return candidate (axes, d, a, r) tuples and numerical diagnostics.

    Input moments are in a three-dimensional orthonormal basis, with H symmetric
    and trace-free. Axes are rows, with the two siblings followed by the singleton.
    Spectral gaps and overlaps are relative to the Frobenius norm of H and the
    Euclidean norm of m. Root separation is measured in units of the largest
    absolute entry of H or the larger root magnitude, whichever is greater.
    """
    diagnostics = {
        "status": "invalid_moments",
        "min_spectral_gap": None,
        "min_m_overlap": None,
        "min_root_separation": None,
        "polynomial_degree": None,
        "real_roots": 0,
        "rejected_roots": 0,
        "duplicate_roots": 0,
    }
    original_m = torch.as_tensor(m, dtype=torch.float64, device="cpu")
    H = torch.as_tensor(H, dtype=torch.float64, device="cpu")
    if original_m.shape != (3,) or H.shape != (3, 3):
        return [], diagnostics
    if not (torch.isfinite(original_m).all() and torch.isfinite(H).all()):
        return [], diagnostics
    m_scale, H_scale = float(original_m.abs().max()), float(H.abs().max())
    if not m_scale or not H_scale:
        diagnostics["status"] = "noncyclic"
        return [], diagnostics
    m, H = original_m / m_scale, H / H_scale
    if float((H - H.T).abs().max()) > _EPS or float(H.trace().abs()) > _EPS:
        return [], diagnostics

    eigenvalues, eigenvectors = torch.linalg.eigh(H)
    overlap = eigenvectors.T @ m
    gap = float(torch.diff(eigenvalues).min() / torch.linalg.matrix_norm(H))
    projection = float(overlap.abs().min() / torch.linalg.vector_norm(m))
    diagnostics.update(min_spectral_gap=gap, min_m_overlap=projection)
    if min(gap, projection) <= _EPS:
        diagnostics["status"] = "noncyclic"
        return [], diagnostics

    # A singular H can have an exact double root at zero (the r = 0 split).
    eigenvalues = eigenvalues.masked_fill(eigenvalues.abs() <= _EPS, 0)
    roots, degree = _quartic_roots(eigenvalues, overlap)
    diagnostics["polynomial_degree"] = degree
    if roots.numel() > 1:
        i, j = torch.triu_indices(len(roots), len(roots), offset=1)
        magnitude = torch.maximum(roots[i].abs(), roots[j].abs()).clamp_min(1)
        diagnostics["min_root_separation"] = float(((roots[i] - roots[j]).abs() / magnitude).min())
    real = _refine_real_roots(roots, eigenvalues, overlap)
    distinct = torch.unique(real)
    diagnostics.update(real_roots=real.numel(), duplicate_roots=real.numel() - distinct.numel())

    # Scale ratios by H_scale / m_scale**2 without intermediate overflow.
    H_fraction, H_exponent = math.frexp(H_scale)
    m_fraction, m_exponent = math.frexp(m_scale)
    exponent = H_exponent - 2 * m_exponent
    fraction = H_fraction / m_fraction**2
    candidates = []
    for root in distinct.tolist():
        candidate = _candidate(root, eigenvalues, eigenvectors, overlap, m, H)
        if candidate is None:
            continue
        axes, a, r = candidate
        try:
            scaled_a = math.ldexp(a * fraction, exponent)
            scaled_r = math.ldexp(r * fraction, exponent)
        except OverflowError:
            continue
        d = axes @ original_m
        if (a and not scaled_a) or (r and not scaled_r) or not torch.isfinite(d).all():
            continue
        candidates.append((axes, d, scaled_a, scaled_r))

    diagnostics["rejected_roots"] = distinct.numel() - len(candidates)
    diagnostics["status"] = "ok" if candidates else "no_candidates"
    return candidates, diagnostics
