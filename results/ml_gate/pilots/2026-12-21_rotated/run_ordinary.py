"""Paired pilot of predictions from unlabeled moment maps and ordinary neurons."""

import argparse
import hashlib
import platform
import subprocess
import time
from pathlib import Path

import ordinary_features as neurons
import reference_bank as rb
import run_space as old
import torch

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic

s, p = rb.s, old.p
SEEDS = range(1160, 1224)
N, TEST, CAL = 4000, 32000, 32000
REFS = (4000, 64000)
ALIGNED = ("abs", "wave", "bump", "mixed")
BETWEEN = ("bend_between", "wave_between", "peak_between")
CONTROLS = ("square", "dense", "rotated")
PROBE_ARMS = s.ARMS[:-2]
ARMS = (*PROBE_ARMS, "ref_ridge", "ridge", "light")


def hashes():
    paths = (__file__, rb.__file__, neurons.__file__)
    return old.hashes() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in map(Path, paths)
    }


def inputs(seed, name, n):
    return torch.randn(n, 3, dtype=p.DTYPE, generator=p.subrng(seed, "ordinary_" + name))


def metadata(**tensors):
    return dict(
        raw_hashes={k: p.digest(v) for k, v in tensors.items()},
        processed_hashes={k: p.digest(v.float()) for k, v in tensors.items()},
    )


def relative(a, b):
    return float((a - b).norm() / b.norm())


def evaluate(fits, truth, test=None):
    matrix = torch.stack(list(fits.values()), 1)
    prediction = matrix if test is None else test @ matrix
    # The polynomial evaluation is exact in orthonormal coordinates.
    total = truth.square().sum() if test is None else (truth - truth.mean()).square().sum()
    scores = 1 - (prediction - truth[:, None]).square().sum(0) / total
    return dict(zip(fits, scores.tolist(), strict=True))


def fitted(bank, b):
    start = time.perf_counter()
    fits, diag = bank.fit(b, N)
    return fits, dict(selection=diag, design=bank.diagnostics, seconds=time.perf_counter() - start)


def references(g, raw, blocks, standardize):
    return {m: rb.Empirical(rb.Reference(g[:m], raw[:m], standardize), blocks) for m in REFS}


def empirical(bank, b, raw, y, truth, test=None):
    fits, details = fitted(bank, b)
    ref = bank.moments
    fits.update(rb.decoders(ref, ref.transform(raw), y))
    evaluation = None if test is None else ref.transform(test)
    return dict(**details, r2=evaluate(fits, truth, evaluation))


def polynomial(seed, x, noise, w, g, z, h):
    exact = s.Bank(w)
    phi = old.hc.features(x, exact.alpha)
    nodes, project = old.grid(3, exact.alpha)
    banks = references(h, old.hc.features(z, exact.alpha), exact.blocks, False)
    for family in old.VARIED:
        y, truth = old.training(seed, family, x, phi, noise, exact.alpha, nodes, project)
        b = g.T @ y / N
        fits, diag = fitted(exact, b)
        initial = fits["full_g"]
        c = initial / initial.norm()
        v = exact.moments.covariance(c, p.NOISE)
        records = {}
        for m, bank in banks.items():
            records[str(m)] = dict(
                **empirical(bank, b, phi, y, truth),
                map_error=relative(bank.a, exact.a),
                gram_error=relative(bank.gram, exact.gram),
                covariance_error=relative(bank.moments.covariance(c, p.NOISE), v),
            )
        yield dict(
            panel="polynomial",
            family=family,
            dataset_metadata=metadata(x=x, w=w, y=y, reference=z, truth=truth),
            exact=dict(**diag, r2=evaluate(fits, truth)),
            fits=records,
        )


def ordinary(seed, x, noise, w, g, z, h):
    pop = neurons.Population(seed)
    raw = pop.features(x)
    banks = references(h, pop.features(z), rb.groups(neurons.SIZES), True)
    cal = inputs(seed, "calibration", CAL)
    rms = pop.targets(cal).square().mean(0).sqrt()
    noisy = pop.targets(x) + p.NOISE * noise[:, None] * rms
    test = inputs(seed, "test", TEST)
    truth = pop.targets(test)
    test_raw = pop.features(test)
    for j, family in enumerate(neurons.FAMILIES):
        y = noisy[:, j].contiguous()
        b = g.T @ y / N
        records = {
            str(m): empirical(bank, b, raw, y, truth[:, j], test_raw) for m, bank in banks.items()
        }
        yield dict(
            panel="ordinary",
            family=family,
            noise_sd=float(p.NOISE * rms[j]),
            dataset_metadata=metadata(
                x=x,
                w=w,
                y=y,
                reference=z,
                calibration=cal,
                test=test,
                truth=truth[:, j],
                **pop.parameters(),
            ),
            fits=records,
        )


def batch(seed, identity):
    x, noise, w = p.streams(seed, 3, N)
    z = inputs(seed, "reference", max(REFS))
    g, h = rb.probes(x, w), rb.probes(z, w)
    for panel in (polynomial, ordinary):
        for row in panel(seed, x, noise, w, g, z, h):
            yield dict(code_identity=identity, seed=seed, n=N, **row)


def run(path):
    identity = gate_code_identity()
    config = dict(
        off_protocol=True,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(SEEDS),
        train=N,
        reference=REFS,
        test=TEST,
        calibration=CAL,
        polynomial=old.VARIED,
        aligned=ALIGNED,
        between=BETWEEN,
        controls=CONTROLS,
        groups=neurons.GROUPS,
        sizes=neurons.SIZES,
        arms=ARMS,
        probes=32,
        noise_relative_sd=p.NOISE,
        ridge=rb.RIDGE,
        light=rb.LIGHT,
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
        rows.extend(batch(seed, identity))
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
