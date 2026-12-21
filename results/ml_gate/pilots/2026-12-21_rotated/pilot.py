"""Off-protocol three-axis recovery from additive Gaussian label moments."""

import argparse
import hashlib
import itertools
import math
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import solver
import torch
from torch import Tensor

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, orthogonal, subrng

FAMILIES = ("dense", "generic", "tie_a", "tie_b", "near", "reflection_a", "reflection_b", "hidden")
SIZES = (4000, 16000, 64000, 256000)
SEEDS = range(890, 910)
PROBES = (1, 4, 10, 32)
NOISE = 0.1
PERMS = tuple(itertools.permutations(range(3)))


def sym(t):
    return sum(t.permute(order) for order in PERMS) / 6


@dataclass
class Polynomial:
    m: Tensor
    h: Tensor
    cubic: Tensor
    quartic_power: float = 0.0

    def powers(self):
        # Symmetric trace-free coefficients are pure Gaussian chaos of their degree.
        return torch.stack(
            (
                self.m @ self.m,
                self.h.square().sum() / 2,
                6 * self.cubic.square().sum(),
                self.m.new_tensor(self.quartic_power),
            )
        )

    def error(self, truth):
        assert self.quartic_power == 0
        return Polynomial(
            self.m - truth.m, self.h - truth.h, self.cubic - truth.cubic, truth.quartic_power
        ).powers()

    def evaluate(self, x, probe=False):
        assert self.quartic_power == 0
        linear = x @ self.m
        high = ((x @ self.h) * x).sum(1) / 2 + torch.einsum("ni,nj,nk,ijk->n", x, x, x, self.cubic)
        if probe:
            return (-x.square().sum(1) / 2).exp() * (linear - high)
        return linear + high


@dataclass
class Tree:
    axes: Tensor
    d: Tensor
    a: float
    r: float

    def evaluate(self, x):
        z = (x @ self.axes.T) * self.d
        left = z[:, 0] + z[:, 1] + self.a * z[:, 0] * z[:, 1]
        right = z[:, 2]
        if len(self.d) == 4:
            right = right + z[:, 3] + self.a * right * z[:, 3]
        return left + right + self.r * left * right

    def polynomial(self):
        z = self.d[:, None] * self.axes
        left, right = z[:2].sum(0), z[2:].sum(0)
        u = self.a * torch.outer(z[0], z[1])
        v = self.a * torch.outer(z[2], z[3]) if len(z) == 4 else torch.zeros_like(u)
        pair = u + v + self.r * torch.outer(left, right)
        cubic = self.r * sym(u[:, :, None] * right + v[:, :, None] * left)
        return Polynomial(
            left + right,
            pair + pair.T,
            cubic,
            float(self.r**2 * u.square().sum() * v.square().sum()),
        )


def tied_pair():
    # Construct the second teacher directly from the certificate, independently of the solver.
    lo, hi = 0.729670, 0.729671
    for _ in range(40):
        q = (lo + hi) / 2
        value = 125 * q**6 - 375 * q**5 + 202 * q**4 + 416 * q**3 + 1856 * q * q - 3328 * q + 1280
        if value > 0:
            lo = q
        else:
            hi = q
    first = Tree(torch.eye(3, dtype=DTYPE), torch.tensor([2.0, 1.0, 1.0], dtype=DTYPE), 2.0, q)
    lam = (
        278375 * q**5 - 631625 * q**4 - 11646 * q**3 + 914288 * q**2 + 4807344 * q - 3927040
    ) / 8400
    h, m = first.polynomial().h, first.d
    p = h @ (h @ m) + lam * (h @ m) + (lam**2 - h.square().sum() / 2) * m
    e = p / p.norm()
    proj = first.axes - torch.outer(e, e)
    _, basis = torch.linalg.eigh(proj @ h @ proj)
    axes = torch.stack(
        ((basis[:, 0] + basis[:, 2]) / math.sqrt(2), (basis[:, 0] - basis[:, 2]) / math.sqrt(2), e)
    )
    return first, Tree(axes, axes @ m, 2.0, float(-lam / (m @ e) ** 2))


def teacher(seed, family):
    p = 4 if family == "hidden" else 3
    rot = orthogonal(p, p, subrng(seed, "rot_axes", p))
    if family.startswith("tie"):
        t = tied_pair()[int(family == "tie_b")]
        return Tree(t.axes @ rot, t.d, t.a, t.r)
    if family == "generic":
        rng = subrng(seed, "rot_parameters")
        d = 0.5 + 2.5 * torch.rand(3, dtype=DTYPE, generator=rng)
        ratios = (0.5 + 1.5 * torch.rand(2, dtype=DTYPE, generator=rng)) * (
            2 * torch.randint(2, (2,), generator=rng) - 1
        )
        return Tree(rot, d, *ratios.tolist())
    if family.startswith("reflection") or family == "near":
        if family == "reflection_b":
            rot = rot.new_tensor([[2, -9, 6], [-9, 2, 6], [6, 6, 7]]) @ rot / 11
        return Tree(rot, rot.new_tensor([1, 1.01 if family == "near" else 1, 3]), -7.0, 1.0)
    assert family in ("dense", "hidden")
    return Tree(rot, torch.arange(1, p + 1, dtype=DTYPE), 2.0, 1.0)


def accumulate(x, y, w):
    # All entries are additive. Store symmetric tensors densely here for convenience.
    xy = x * y[:, None]
    phase = x @ w.T
    return (
        len(x),
        xy.sum(0),
        xy.T @ x - y.sum() * torch.eye(x.size(1), dtype=x.dtype),
        y @ y,
        y @ (phase.cos() + phase.sin()),
        torch.einsum("ni,nj,nk->ijk", xy, x, x),
    )


def harmonic(t):
    p = len(t)
    trace = t.diagonal(dim1=0, dim2=1).sum(-1)
    return t - 3 * sym(torch.eye(p, dtype=t.dtype)[:, :, None] * trace) / (p + 2)


def fit(bank, w):
    n, *sums = bank
    m, h, energy, probes, third = [s / n for s in sums]
    h = (h + h.T) / 2
    basis = torch.eye(len(m), dtype=DTYPE)
    if len(m) > 3:
        basis = torch.linalg.eigh(h @ h + torch.outer(m, m)).eigenvectors[:, -3:]
    block = basis.T @ h @ basis
    block -= torch.eye(3, dtype=DTYPE) * block.trace() / 3
    base = Polynomial(basis @ (basis.T @ m), basis @ block @ basis.T, torch.zeros_like(third))
    direct = Polynomial(base.m, base.h, harmonic(sym(third)) / 6)
    start = time.perf_counter()
    candidates, diagnostics = solver.enumerate_trees(basis.T @ m, block)
    diagnostics["seconds"] = time.perf_counter() - start
    trees = [Tree(axes @ basis.T, d, a, r) for axes, d, a, r in candidates]
    functions = [t.polynomial() for t in trees]
    losses = {
        "corrected": [abs(float(f.powers().sum() - energy / (1 + NOISE**2))) for f in functions],
        "energy": [abs(float(f.powers().sum() - energy)) for f in functions],
        "tensor": [float(f.error(direct)[2]) for f in functions],
    }
    predicted = [f.evaluate(w, probe=True) for f in functions]
    for k in PROBES:
        losses[f"probe{k}"] = [float((v[:k] - probes[:k]).square().mean()) for v in predicted]
    return base, direct, trees, functions, losses, diagnostics


def match_axes(t, truth):
    if len(truth.d) != 3:
        return None
    overlaps = (t.axes @ truth.axes.T).abs()
    return float(overlaps[torch.arange(3), torch.tensor(PERMS)].amin(1).max())


def score(result, teacher, w):
    base, direct, trees, functions, losses, diag = result
    truth = teacher.polynomial()
    power = truth.powers()
    total = float(power.sum())
    errors = [f.error(truth) for f in functions]
    # Only these two selectors have access to the teacher.
    losses = losses.copy()
    losses["clean_energy"] = [abs(float(f.powers().sum()) - total) for f in functions]
    losses["best"] = [float(err.sum()) for err in errors]
    chosen = {
        name: min(range(len(values)), key=values.__getitem__) if values else None
        for name, values in losses.items()
    }
    metrics = {}
    for key, f in {
        "degree2": base,
        "direct": direct,
        **{name: base if i is None else functions[i] for name, i in chosen.items()},
    }.items():
        err = f.error(truth)
        metrics[key] = {"r2": 1 - float(err.sum()) / total, "cubic_nmse": float(err[2] / power[2])}
    records = []
    for t, f, err in zip(trees, functions, errors, strict=True):
        records.append(
            dict(
                axes=t.axes.tolist(),
                d=t.d.tolist(),
                a=t.a,
                r=t.r,
                axis_cos=match_axes(t, teacher),
                power=f.powers().tolist(),
                mse=err.tolist(),
            )
        )
    gaps = {}
    if len(functions) > 1:
        predictions = torch.stack([f.evaluate(w, True) for f in functions])
        for k in PROBES:
            delta = torch.pdist(predictions[:, :k])
            gaps[str(k)] = float(delta.min() / math.sqrt(k * total))
    return dict(
        diagnostics=diag,
        teacher_power=power.tolist(),
        candidates=records,
        normalized_min_probe_gap=gaps,
        losses=losses,
        chosen=chosen,
        metrics=metrics,
    )


def streams(seed, p, n):
    def draw(name, *dims):
        return torch.randn(*dims, dtype=DTYPE, generator=subrng(seed, "rot_" + name, p))

    return draw("x", n, p), draw("noise", n), draw("w", max(PROBES), p)


def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def hashes(x, y, w):
    tensors = dict(x=x, y=y, w=w)
    return {
        "raw_hashes": {k: digest(t) for k, t in tensors.items()},
        "processed_hashes": {k: digest(t.float()) for k, t in tensors.items()},
    }


def supplied_pair(seed, family, bank, w):
    if not family.startswith(("tie", "reflection")):
        return None
    pair = [teacher(seed, family[:-1] + suffix).polynomial() for suffix in "ab"]
    a, b = pair
    for x, y in [(a.m, b.m), (a.h, b.h), (a.powers(), b.powers())]:
        torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-10)
    predictions = torch.stack([f.evaluate(w, True) for f in pair])
    delta = predictions[0] - predictions[1]
    assert abs(delta[0]) > 1e-12
    residual = predictions - bank[4] / bank[0]
    return {
        str(k): dict(
            gap=float(delta[:k].norm() / math.sqrt(k * float(a.powers().sum()))),
            selected="ab"[int(residual[:, :k].square().sum(1).argmin())],
        )
        for k in PROBES
    }


def quadrature(p, order):
    offsets = torch.arange(1, order, dtype=DTYPE).sqrt()
    nodes, vec = torch.linalg.eigh(torch.diag(offsets, 1) + torch.diag(offsets, -1))
    return torch.cartesian_prod(*([nodes] * p)), torch.cartesian_prod(
        *([vec[0].square()] * p)
    ).prod(1)


def check():
    four = Tree(torch.eye(3, dtype=DTYPE), torch.arange(1, 4, dtype=DTYPE), 1.0, 2.0)
    poly = four.polynomial()
    solutions, _ = solver.enumerate_trees(poly.m, poly.h)
    assert len(solutions) == 4
    almost = Tree(four.axes, four.d.new_tensor([1, 1.00001, 3]), -7.0, 1.0).polynomial()
    solutions, diag = solver.enumerate_trees(almost.m, almost.h)
    assert len(solutions) == 2 and diag["rejected_roots"] == 0
    assert min(float(Tree(*c).polynomial().error(almost).sum()) for c in solutions) < 1e-12
    grid, weights = quadrature(3, 20)
    probes = torch.tensor([[0.3, -0.7, 0.9], [-1.4, 0.3, 0.55]], dtype=DTYPE)
    phase = grid @ probes.T
    measured = (weights * four.evaluate(grid)) @ (phase.cos() + phase.sin())
    torch.testing.assert_close(poly.evaluate(probes, True), measured, rtol=1e-11, atol=1e-11)
    seed = 999
    for family in FAMILIES:
        t = teacher(seed, family)
        p = len(t.d)
        # Five-point standard Gaussian quadrature integrates all squared errors here.
        grid, weights = quadrature(p, 5)
        target = t.evaluate(grid)
        truth = t.polynomial()
        x, noise, w = streams(seed, p, 2048)
        y = t.evaluate(x) + NOISE * truth.powers().sum().sqrt() * noise
        bank = accumulate(x, y, w)
        supplied_pair(seed, family, bank, w)
        shards = [
            accumulate(x[i:j], y[i:j], w) for i, j in ((0, 227), (227, 1301), (1301, len(x)))
        ]
        merged = tuple(map(sum, zip(*shards, strict=True)))
        torch.testing.assert_close(merged, bank, rtol=1e-10, atol=1e-9)
        result = fit(bank, w)
        replay = fit(merged, w)
        original = score(result, t, w)
        other = score(replay, t, w)
        assert original["chosen"] == other["chosen"]
        torch.testing.assert_close(original["metrics"], other["metrics"], rtol=1e-7, atol=1e-8)
        weighted = accumulate(grid, target * weights, w)
        for fitted, expected in [
            (weighted[1], truth.m),
            (weighted[2], truth.h),
            (harmonic(sym(weighted[5])) / 6, truth.cubic),
            (weights @ target.square(), truth.powers().sum()),
        ]:
            torch.testing.assert_close(fitted, expected, rtol=1e-10, atol=1e-10)
        for f in (result[0], result[1], *result[3]):
            torch.testing.assert_close(
                f.error(truth).sum(),
                weights @ (target - f.evaluate(grid)).square(),
                rtol=1e-9,
                atol=1e-9,
            )
        for tree, f in zip(result[2], result[3], strict=True):
            torch.testing.assert_close(tree.evaluate(grid), f.evaluate(grid), rtol=1e-9, atol=1e-9)
        if p == 3 and not family.startswith("reflection"):
            exact, _ = solver.enumerate_trees(truth.m, truth.h)
            assert len(exact) in (2, 4)
            assert min(float(Tree(*c).polynomial().error(truth).sum()) for c in exact) < 1e-12
            if family == "dense":
                assert len(exact) == 2
                torch.testing.assert_close(
                    sorted(float(Tree(*c).polynomial().powers().sum()) for c in exact),
                    [142.261733, 219.0],
                    rtol=1e-7,
                    atol=1e-7,
                )
        if family.startswith("reflection"):
            exact, diag = solver.enumerate_trees(truth.m, truth.h)
            assert not exact and diag["status"] == "noncyclic"
            empty = fit((1, truth.m, truth.h, truth.powers().sum(), bank[4], bank[5]), w)
            fallback = score(empty, t, w)
            assert all(i is None for i in fallback["chosen"].values())
            assert fallback["metrics"]["probe1"] == fallback["metrics"]["degree2"]
        if family == "hidden":
            basis = torch.linalg.eigh(
                truth.h @ truth.h + torch.outer(truth.m, truth.m)
            ).eigenvectors[:, 1:]
            reduced = basis.T @ truth.h @ basis
            exact, _ = solver.enumerate_trees(basis.T @ truth.m, reduced)
            assert len(exact) == 4
            torch.testing.assert_close(truth.powers(), x.new_tensor([30, 717, 3280, 9216]))
        print(f"{family}: quadrature, shards, selection and population checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    if args.check:
        check()
        return
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("specify a new .json file")
    identity = gate_code_identity()
    config = dict(
        off_protocol=True,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        families=FAMILIES,
        seeds=list(SEEDS),
        sizes=SIZES,
        probes=PROBES,
        noise_relative_sd=NOISE,
        torch=torch.__version__,
        platform=platform.platform(),
        threads=4,
        device="cpu",
        dtype=str(DTYPE),
        source_hashes={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(solver.__file__))
        },
    )
    rows = []
    args.out.touch(exist_ok=False)
    for seed in SEEDS:
        for p in (3, 4):
            x, noise, w = streams(seed, p, max(SIZES))
            for family in FAMILIES:
                if (family == "hidden") != (p == 4):
                    continue
                t = teacher(seed, family)
                y = t.evaluate(x) + NOISE * t.polynomial().powers().sum().sqrt() * noise
                for n in SIZES:
                    start = time.perf_counter()
                    bank = accumulate(x[:n], y[:n], w)
                    result = fit(bank, w)
                    elapsed = time.perf_counter() - start
                    rows.append(
                        dict(
                            code_identity=identity,
                            seed=seed,
                            family=family,
                            n=n,
                            dataset_metadata=hashes(x[:n], y[:n], w),
                            fit_seconds=elapsed,
                            supplied=supplied_pair(seed, family, bank, w),
                            **score(result, t, w),
                        )
                    )
        write_atomic(args.out, dict(config=config, rows=rows))
        print(f"seed {seed} complete, {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
