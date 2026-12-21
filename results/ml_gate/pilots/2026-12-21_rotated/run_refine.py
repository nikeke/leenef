"""Off-protocol paired test of joint moment corrections for rotated trees."""

import argparse
import hashlib
import platform
import subprocess
import time
from pathlib import Path

import pilot as p
import refine as r
import torch

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic

SEEDS = range(910, 930)


def hashes():
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in map(
            Path, (__file__, r.__file__, r.probe_cov.__file__, p.__file__, p.solver.__file__)
        )
    }


def estimates(bank, w):
    # Original list comes from the first two moments only. Direct and best are
    # evaluation controls and are never passed to the refinement.
    base, direct, trees, functions, _, roots = p.fit(bank, w)
    n, m, h, _, probes, _ = bank
    fitted = {}
    diag = {}
    for k in r.K:
        start = time.perf_counter()
        predictions, info, axes = r.refine(trees, base, m / n, h / n, probes[:k] / n, w[:k])
        info["seconds"] = time.perf_counter() - start
        diag[str(k)] = info
        fitted[str(k)] = (predictions, axes)
    return base, direct, trees, functions, roots, fitted, diag


def score(bundle, teacher):
    base, direct, trees, functions, roots, fitted, diag = bundle
    truth = teacher.polynomial()
    power = truth.powers()

    def metrics(f):
        error = f.error(truth)
        return dict(r2=1 - float(error.sum() / power.sum()), mse=error.tolist())

    oracle = min(functions, key=lambda f: float(f.error(truth).sum()), default=base)
    scores = {
        name: metrics(f) for name, f in {"degree2": base, "direct": direct, "best": oracle}.items()
    }
    for k, (pred, axes) in fitted.items():
        scores[k] = {name: metrics(f) for name, f in pred.items()}
        if axes is not None and len(teacher.d) == 3:
            selected = trees[diag[k]["selected"]]
            scores[k]["select"]["axis_cos"] = p.match_axes(selected, teacher)
            scores[k]["tree"]["axis_cos"] = p.match_axes(
                p.Tree(axes, selected.d, selected.a, selected.r), teacher
            )
    return dict(
        metrics=scores, power=power.tolist(), roots=roots, list_size=len(trees), diagnostics=diag
    )


def check_math():
    close = torch.testing.assert_close
    theta = r.IDENTITY.new_tensor([1.0, -2.0, 3.0, -4.0, 1.5])
    coeff = r.coefficients(theta)

    # The eight analytic columns must match independent centered differences.
    def shifted(sign):
        step = torch.eye(8, dtype=p.DTYPE) * (sign * 1e-5)
        rot = torch.matrix_exp(torch.einsum("ni,ijk->njk", step[:, 5:], r.SKEW))
        return r.encode(r.coefficients(theta + step[:, :5]), rot)

    close(r.jacobian(theta), (shifted(1) - shifted(-1)).T / 2e-5, atol=1e-8, rtol=1e-8)
    # Cross-check the plug-in covariance including one unmodeled direction.
    grid, weights = p.quadrature(4, 14)
    z = grid[:, :3]
    w = theta.new_tensor([[0.35, 0.1, -0.2, 0.3], [-0.25, 0.5, 0.3, -0.4], [0.3, 0.1, 0.2, 0.0]])
    phase = grid @ w.T
    quadratic = torch.einsum("ni,nj,bij->nb", z, z, r.B)
    cubic = torch.einsum("ni,nj,nk,bijk->nb", z, z, z, r.C)
    basis = torch.cat((z, quadratic, cubic), 1)
    features = torch.cat((z, quadratic, phase.cos() + phase.sin()), 1)
    close((basis.T * weights) @ basis, torch.eye(15, dtype=p.DTYPE), atol=1e-11, rtol=1e-11)
    close((features.T * weights) @ basis, r.design(w, w[:, :3]), atol=1e-10, rtol=1e-10)
    f = torch.cat((z, quadratic[:, :3], z.prod(1, keepdim=True)), 1) @ coeff
    avg = features.T @ (weights * f)
    cov = (
        features.T * (weights * (f.square() + p.NOISE**2 * (coeff @ coeff)))
    ) @ features - torch.outer(avg, avg)
    close(
        r.probe_cov.covariance(coeff, r.B, w[:, :3], w[:, 3:], p.NOISE), cov, atol=1e-8, rtol=1e-9
    )
    print("Gaussian basis, probe map, covariance and Jacobian passed")


def check():
    check_math()
    close = torch.testing.assert_close
    for family in p.FAMILIES:
        teacher = p.teacher(997, family)
        truth = teacher.polynomial()
        x, noise, w = p.streams(997, len(teacher.d), 2048)
        y = teacher.evaluate(x) + p.NOISE * truth.powers().sum().sqrt() * noise
        bank = p.accumulate(x, y, w)
        bundle = estimates(bank, w)
        split = [
            p.accumulate(x[a:b], y[a:b], w) for a, b in ((0, 611), (611, 1609), (1609, len(x)))
        ]
        replay = estimates(tuple(map(sum, zip(*split, strict=True))), w)
        replay_scores = score(replay, teacher)["metrics"]
        close(score(bundle, teacher)["metrics"], replay_scores, rtol=1e-6, atol=1e-7)
        # Alter the energy and third moment sums reserved for controls.
        n, m, h, energy, probes, third = bank
        altered = estimates((n, m, h, energy * 5, probes, third * 7), w)
        original = p.score(p.fit(bank, w), teacher, w)
        fallback, info, axes = r.refine([], bundle[0], m / n, h / n, probes / n, w)
        assert info["selected"] is None and axes is None
        assert set(fallback) == set(r.ARMS) and all(f is bundle[0] for f in fallback.values())
        grid, weights = p.quadrature(len(teacher.d), 5)
        target = teacher.evaluate(grid)
        for key, (pred, axes) in bundle[5].items():
            info = bundle[-1][key]
            assert axes is not None and info["loss_after"] <= info["loss_before"]
            close(axes @ axes.T, r.IDENTITY)
            if int(key) in p.PROBES:
                assert info["selected"] == original["chosen"]["probe" + key]
            else:
                discrepancy = [
                    (f.evaluate(w[:7], True) - probes[:7] / n).norm().item() for f in bundle[3]
                ]
                assert info["selected"] == discrepancy.index(min(discrepancy))
            for name, f in pred.items():
                close(
                    f.evaluate(grid),
                    altered[5][key][0][name].evaluate(grid),
                    atol=1e-11,
                    rtol=1e-11,
                )
                close(
                    f.error(truth).sum(),
                    weights @ (target - f.evaluate(grid)).square(),
                    rtol=1e-8,
                    atol=1e-8,
                )
            if int(key) >= 7:
                close(
                    pred["free"].evaluate(grid),
                    pred["anchored"].evaluate(grid),
                    rtol=1e-6,
                    atol=1e-6,
                )
            if int(key) <= 7:
                close(
                    pred["free"].evaluate(grid), pred["plain"].evaluate(grid), rtol=1e-6, atol=1e-6
                )
        # Exact population moments give zero correction. Free with four probes
        # need not recover the teacher, because its null space has dimension three.
        if len(teacher.d) == 3:
            for k in r.K:
                pred, _, _ = r.refine(
                    [teacher], bundle[0], truth.m, truth.h, truth.evaluate(w[:k], True), w[:k]
                )
                for name, f in pred.items():
                    if k >= 7 or name not in ("plain", "free"):
                        close(f.evaluate(grid), target, rtol=1e-7, atol=1e-7)
        print(f"{family}: shard fits, control parity and prediction checks passed")


def run(path):
    identity = gate_code_identity()
    config = dict(
        off_protocol=True,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(SEEDS),
        sizes=p.SIZES,
        families=p.FAMILIES,
        probes=r.K,
        noise_relative_sd=p.NOISE,
        torch=torch.__version__,
        platform=platform.platform(),
        threads=4,
        device="cpu",
        dtype=str(p.DTYPE),
        source_hashes=hashes(),
    )
    rows = []
    path.touch(exist_ok=False)
    for seed in SEEDS:
        for dim in (3, 4):
            x, noise, w = p.streams(seed, dim, max(p.SIZES))
            for family in p.FAMILIES:
                if (family == "hidden") != (dim == 4):
                    continue
                teacher = p.teacher(seed, family)
                y = (
                    teacher.evaluate(x)
                    + p.NOISE * teacher.polynomial().powers().sum().sqrt() * noise
                )
                for n in p.SIZES:
                    start = time.perf_counter()
                    bundle = estimates(p.accumulate(x[:n], y[:n], w), w)
                    elapsed = time.perf_counter() - start
                    rows.append(
                        dict(
                            code_identity=identity,
                            seed=seed,
                            family=family,
                            n=n,
                            dataset_metadata=p.hashes(x[:n], y[:n], w),
                            fit_seconds=elapsed,
                            **score(bundle, teacher),
                        )
                    )
        write_atomic(path, dict(config=config, rows=rows))
        print(f"seed {seed} complete, {len(rows)} rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    if args.check:
        check()
    elif args.out.suffix != ".json" or args.out.exists():
        parser.error("specify a new .json path")
    else:
        run(args.out)
