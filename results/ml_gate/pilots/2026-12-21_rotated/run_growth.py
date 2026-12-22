"""Paired fixed-width turnover on targets with and without missing features."""

import argparse
import hashlib
import multiprocessing
import platform
import subprocess
import time
from pathlib import Path

import growth as g
import run_ordinary as u
import torch

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic

SEEDS = range(1288, 1352)
WORKERS = 4
THREADS = 2
ARMS = ("initial", *g.METHODS)
FAMILIES = u.neurons.FAMILIES


def hashes():
    return u.hashes() | {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in map(Path, (__file__, g.__file__, g.growth_prune.__file__))
    }


def fit(x, noisy, base, seed):
    bias = noisy.mean(0)
    y = (noisy - bias).T.contiguous()
    start = g.Bank.start(base, x, y)
    models = {"initial": start}
    diagnostics = {}
    for method in g.METHODS:
        bank = start
        trajectory = []
        for i in range(g.ROUNDS):
            random = g.draw(seed, i, len(x))
            proposals, fallback = g.proposals(method, bank.units, base, x, bank.residual, random)
            bank, admitted = g.step(bank, proposals, x, y)
            trajectory.append(torch.stack((bank.objective, admitted, fallback), 1))
        diagnostics[method] = torch.stack(trajectory, 1)
        models[method] = bank
    return bias, models, diagnostics


def assess(test, pop, bundle):
    """Only this evaluation step sees the clean targets and the missing features."""
    bias, models, history = bundle
    truth = pop.targets(test).T
    total = (truth - truth.mean(1, keepdim=True)).square().sum(1)
    # Post hoc nearest activity by squared correlation for each missing term.
    t = pop.parameters()
    z = test @ t["between_encoders"].mT
    omitted = torch.stack(
        [
            act(gain * values)
            for act, gain, values in zip(g.ACTS[1:], t["between_gains"], z, strict=True)
        ]
    )
    patterns = torch.nn.functional.normalize(omitted - omitted.mean(1, keepdim=True), dim=1)
    index = [FAMILIES.index(f) for f in u.BETWEEN]
    records = [{} for _ in FAMILIES]
    for method, model in models.items():
        values = g.activities(model.units, test)
        pred = (((values - model.center) / model.scale).mT @ model.readout).squeeze(2) + bias[
            :, None
        ]
        r2 = 1 - (pred - truth).square().sum(1) / total
        subset = values[index]
        normalized = torch.nn.functional.normalize(subset - subset.mean(2, keepdim=True), dim=2)
        corr = (normalized @ patterns).square().amax(1)
        correlations = dict(zip(u.BETWEEN, corr.tolist(), strict=True))
        for j, f in enumerate(FAMILIES):
            diag = dict(
                r2=float(r2[j]),
                train_objective=float(model.objective[j]),
                final_hash=u.p.digest(
                    torch.cat(
                        (model.units[j], model.center[j], model.scale[j], model.readout[j]), 1
                    )
                ),
            )
            if f in correlations:
                diag["nearest_r2"] = correlations[f]
            if method in history:
                stats = history[method][j]
                diag.update(
                    accepted=stats[:, 1].long().tolist(),
                    fallback=int(stats[:, 2].sum()),
                    loss=stats[:, 0].tolist(),
                )
            records[j][method] = diag
    return records, truth


def batch(seed, identity):
    x, noise, _ = u.p.streams(seed, 3, u.N)
    pop = u.neurons.Population(seed)
    base = g.initial(pop.parameters())
    calibration = u.inputs(seed, "calibration", u.CAL)
    rms = pop.targets(calibration).square().mean(0).sqrt()
    noisy = pop.targets(x) + u.p.NOISE * noise[:, None] * rms
    clock = time.perf_counter()
    bundle = fit(x, noisy, base, seed)
    seconds = time.perf_counter() - clock
    test = u.inputs(seed, "test", u.TEST)
    results, truth = assess(test, pop, bundle)
    for j, family in enumerate(FAMILIES):
        yield dict(
            code_identity=identity,
            seed=seed,
            n=u.N,
            family=family,
            noise_sd=float(u.p.NOISE * rms[j]),
            batch_fit_seconds=seconds,
            dataset_metadata=u.metadata(
                x=x,
                y=noisy[:, j],
                calibration=calibration,
                test=test,
                truth=truth[j],
                **pop.parameters(),
            ),
            fits=results[j],
        )


def worker(args):
    return list(batch(*args))


def configure():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)


def run(path):
    identity = gate_code_identity()
    config = dict(
        off_protocol=True,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(SEEDS),
        train=u.N,
        test=u.TEST,
        calibration=u.CAL,
        aligned=u.ALIGNED,
        between=u.BETWEEN,
        controls=u.CONTROLS,
        arms=ARMS,
        rounds=g.ROUNDS,
        width=g.WIDTH,
        proposals=g.WIDTH,
        alpha=g.ALPHA,
        rho=g.RHO,
        noise_relative_sd=u.p.NOISE,
        torch=torch.__version__,
        platform=platform.platform(),
        threads=THREADS,
        workers=WORKERS,
        device="cpu",
        dtype=str(u.p.DTYPE),
        source_hashes=hashes(),
    )
    rows = []
    path.touch(exist_ok=False)
    with multiprocessing.get_context("spawn").Pool(WORKERS, initializer=configure) as pool:
        jobs = [(seed, identity) for seed in SEEDS]
        for chunk in pool.imap_unordered(worker, jobs):
            rows.extend(chunk)
            rows.sort(key=lambda row: row["seed"])
            write_atomic(path, dict(config=config, rows=rows))
            print(f"seed {chunk[0]['seed']} complete, {len(rows)} rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("specify a new .json path")
    run(args.out)
