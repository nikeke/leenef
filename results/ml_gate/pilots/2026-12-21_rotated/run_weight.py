"""Paired exploratory test of covariance weighting without tree discovery."""

import argparse
import hashlib
import math
import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pilot as p
import poly_weight as pw
import refine as r
import torch

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import subrng

SEEDS = range(930, 950)
PRIMARY = p.FAMILIES[:-1]
CONTROLS = ("weak", "harmonic", "hidden")
WIDTHS = (4, 7, 10, 16, 32)
ARMS = ("plain", "gram", "tree", "poly", "gram_poly")


def hashes():
    paths = (
        __file__,
        pw.__file__,
        pw.harmonic_cov.__file__,
        r.__file__,
        r.probe_cov.__file__,
        p.__file__,
        p.solver.__file__,
    )
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in map(Path, paths)}


def training(seed, family, x, noise):
    if family == "harmonic":
        # Independent isotropic draws in each Gaussian-orthonormal degree block.
        rng = subrng(seed, "rot_harmonic")
        # Draw in ambient tensor coordinates, independent of the solver's arbitrary
        # eigenbasis for the seven-dimensional cubic space.
        m = torch.randn(3, dtype=p.DTYPE, generator=rng)
        matrix = torch.randn(3, 3, dtype=p.DTYPE, generator=rng)
        h = (matrix + matrix.T) / 2 - r.IDENTITY * matrix.trace() / 3
        cubic = p.harmonic(p.sym(torch.randn(3, 3, 3, dtype=p.DTYPE, generator=rng)))
        truth = p.Polynomial(
            m * (math.sqrt(14) / m.norm()),
            h * (math.sqrt(2 * 61) / h.norm()),
            cubic * (math.sqrt(144 / 6) / cubic.norm()),
        )
        clean = truth.evaluate(x)
    else:
        if family == "weak":
            original = p.teacher(seed, "generic")
            t = replace(original, a=original.a * 0.1, r=original.r * 0.1)
        else:
            t = p.teacher(seed, family)
        truth = t.polynomial()
        clean = t.evaluate(x)
    return clean + p.NOISE * truth.powers().sum().sqrt() * noise, truth


def tree_reference(problem, trees, w, probes, base):
    # Same unrestricted solve as the previous Free arm. Express the selected
    # tree in the common frame, so only the working covariance differs.
    if not trees:
        return base, {"index": None}
    scores = torch.stack(
        [(t.polynomial().evaluate(w, True) - probes).square().sum() for t in trees]
    )
    index = int(scores.argmin())
    t = trees[index]
    theta = torch.cat((t.d, torch.stack((t.a * t.d[0] * t.d[1], t.r * t.d[2]))))
    initial = r.encode(r.coefficients(theta), t.axes @ problem.axes.T)
    result, diag = problem.reweight(initial)
    return r.polynomial(result, problem.axes), dict(index=index, **diag)


def estimates(bank, w):
    n, m, h, _, probes, _ = bank
    m, h, probes = m / n, h / n, probes / n
    # Fit all tree-free arms before calling the original controls.
    fits, diagnostics, problems = {}, {}, {}
    for k in WIDTHS:
        key = str(k)
        start = time.perf_counter()
        problem = pw.Problem.from_means(m, h, w[:k], probes[:k])
        final, plain, first, second = problem.fit()
        elapsed = time.perf_counter() - start
        gram, g = problem.solve(problem.moments.gram())
        gram_poly, gp = problem.reweight(gram)
        fits[key] = dict(
            plain=plain,
            poly=final,
            gram=r.polynomial(gram, problem.axes),
            gram_poly=r.polynomial(gram_poly, problem.axes),
        )
        diagnostics[key] = dict(
            plain=first, poly=second, gram=g, gram_poly=gp, poly_seconds=elapsed
        )
        problems[key] = problem

    base, direct, trees, _, _, roots = p.fit(bank, w)
    for k in WIDTHS:
        key = str(k)
        fits[key]["tree"], diagnostics[key]["tree"] = tree_reference(
            problems[key], trees, w[:k], probes[:k], base
        )
    return fits, direct, dict(list_size=len(trees), roots=roots, diagnostics=diagnostics)


def score(bundle, truth):
    fits, direct, details = bundle
    power = truth.powers()

    def metrics(f):
        error = f.error(truth)
        return dict(r2=1 - float(error.sum() / power.sum()), mse=error.tolist())

    return dict(
        **details,
        power=power.tolist(),
        direct=metrics(direct),
        metrics={k: {name: metrics(f) for name, f in arms.items()} for k, arms in fits.items()},
    )


def run(path):
    identity = gate_code_identity()
    config = dict(
        off_protocol=True,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(SEEDS),
        sizes=p.SIZES,
        primary=PRIMARY,
        controls=CONTROLS,
        probes=WIDTHS,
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
            for family in (*PRIMARY, *CONTROLS):
                if (family == "hidden") != (dim == 4):
                    continue
                y, truth = training(seed, family, x, noise)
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
                            **score(bundle, truth),
                        )
                    )
        write_atomic(path, dict(config=config, rows=rows))
        print(f"seed {seed} complete, {len(rows)} rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("specify a new .json path")
    run(args.out)
