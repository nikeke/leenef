"""Test when to start or stop supervised fixed-width turnover."""

import argparse
import hashlib
import multiprocessing
import platform
import subprocess
import time
from pathlib import Path

import run_growth as r
import scipy
import torch
import turnover_f
from scipy.stats import f

g, u = r.g, r.u
SEEDS = range(1352, 1416)
PREFIX = 3200
QUANTILE = 0.99
STRENGTHS = (0.025, 0.075, 0.2)
BLENDS = {str(a): tuple(f"{family}_{a}" for family in u.BETWEEN) for a in STRENGTHS}
FAMILIES = (*r.FAMILIES, *(name for group in BLENDS.values() for name in group))
FIXED = {"initial": 0, "four": 4, "eight": 8, "twelve": g.ROUNDS}
ARMS = (*FIXED, "start", "stop", "split", "validate")


def hashes():
    return r.hashes() | {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in map(Path, (__file__, turnover_f.__file__))
    }


def augment(targets, scales):
    aligned = targets[:, 1:4] / scales[1:4]
    missing = targets[:, 6:9] / scales[6:9]
    return torch.cat([targets, *(aligned + a * missing for a in STRENGTHS)], dim=1)


def labels(noisy):
    bias = noisy.mean(0)
    return bias, (noisy - bias).T.contiguous()


def path(x, y, base, seed, validation=None):
    """y is centered on x's rows. Save units and optional out-of-sample predictions."""
    bank = g.Bank.start(base, x, y)
    units = [bank.units]
    stats = []
    predictions = [] if validation is None else [bank.predict(validation)]
    for i in range(g.ROUNDS):
        children, _ = g.proposals(
            "gain", bank.units, base, x, bank.residual, g.draw(seed, i, len(x))
        )
        if validation is None:
            proposed = g.standardize(g.activities(children, x))[0]
            stats.append(torch.stack(turnover_f.partial_f(bank.values, proposed, y), 1))
        bank, _ = g.step(bank, children, x, y)
        units.append(bank.units)
        if validation is not None:
            predictions.append(bank.predict(validation))
    return torch.stack(units, 1), torch.stack(stats or predictions, 1)


def screen(stats):
    stat, extra, remaining = stats.unbind(2)
    threshold = torch.from_numpy(f.ppf(QUANTILE, extra.numpy(), remaining.numpy()))
    if not (stat.isfinite() & threshold.isfinite()).all():
        raise ArithmeticError("invalid partial F diagnostic")
    good = stat > threshold
    return {"start": good[:, 0].long() * g.ROUNDS, "stop": good.cumprod(1).sum(1)}


def validation_margins(loss):
    """Excess MSE over the empirical best minus two paired standard errors."""
    index = loss.mean(2).argmin(1)
    best = loss[torch.arange(len(loss)), index]
    delta = loss - best[:, None]
    se = delta.std(2) / loss.size(2) ** 0.5
    return delta.mean(2) - 2 * se


def validate(margins):
    return (margins <= 0).long().argmax(1)


def fit(x, noisy, base, seed):
    bias, y = labels(noisy)
    full, stats = path(x, y, base, seed)
    choices = {arm: torch.full((len(y),), i) for arm, i in FIXED.items()}
    choices.update(screen(stats))

    offset, train = labels(noisy[:PREFIX])
    split, pred = path(x[:PREFIX], train, base, seed, x[PREFIX:])
    loss = (pred + offset[:, None, None] - noisy[PREFIX:].T[:, None]).square()
    margins = validation_margins(loss)
    choices.update(split=choices["twelve"], validate=validate(margins))

    rows = torch.arange(len(y))
    units = {
        arm: (split if arm in ("split", "validate") else full)[rows, i]
        for arm, i in choices.items()
    }
    return units, choices, bias, y, stats, margins, loss.mean(2)


def refit(units, x, y):
    return g.Bank.fit(units, *g.standardize(g.activities(units, x)), y)


def assess(bundle, x, test, truth):
    units, choices, bias, y, stats, margins, validation = bundle
    total = (truth - truth.mean(0)).square().sum(0)
    records = [
        dict(partial_f=seq, validation_mse=mse, validation_margins=gap, fits={})
        for seq, mse, gap in zip(
            stats.tolist(), validation.tolist(), margins.tolist(), strict=True
        )
    ]
    for arm, chosen in units.items():
        model = refit(chosen, x, y)
        pred = torch.cat([model.predict(chunk) for chunk in test.split(4000)], 1).T + bias
        scores = 1 - (pred - truth).square().sum(0) / total
        if not scores.isfinite().all():
            raise ArithmeticError("invalid predictions")
        for j, record in enumerate(records):
            record["fits"][arm] = dict(
                generation=int(choices[arm][j]),
                r2=float(scores[j]),
                unit_hash=u.p.digest(chosen[j]),
            )
    return records


def batch(seed, identity):
    x, noise, _ = u.p.streams(seed, 3, u.N)
    pop = u.neurons.Population(seed)
    calibration = u.inputs(seed, "calibration", u.CAL)
    cal = pop.targets(calibration)
    scales = cal.square().mean(0).sqrt()
    rms = augment(cal, scales).square().mean(0).sqrt()
    noisy = augment(pop.targets(x), scales) + u.p.NOISE * noise[:, None] * rms
    base = g.initial(pop.parameters())
    clock = time.perf_counter()
    bundle = fit(x, noisy, base, seed)
    seconds = time.perf_counter() - clock
    test = u.inputs(seed, "test", u.TEST)
    truth = augment(pop.targets(test), scales)
    results = assess(bundle, x, test, truth)
    for j, family in enumerate(FAMILIES):
        yield dict(
            code_identity=identity,
            seed=seed,
            n=u.N,
            family=family,
            noise_sd=float(u.p.NOISE * rms[j]),
            batch_path_seconds=seconds,
            dataset_metadata=u.metadata(
                x=x,
                y=noisy[:, j],
                calibration=calibration,
                scales=scales,
                test=test,
                truth=truth[:, j],
                **pop.parameters(),
            ),
            **results[j],
        )


def worker(args):
    return list(batch(*args))


def config():
    return dict(
        off_protocol=True,
        seeds=list(SEEDS),
        train=u.N,
        prefix=PREFIX,
        test=u.TEST,
        calibration=u.CAL,
        aligned=list(u.ALIGNED),
        between=list(u.BETWEEN),
        controls=list(u.CONTROLS),
        blends={a: list(names) for a, names in BLENDS.items()},
        arms=list(ARMS),
        method="gain",
        quantile=QUANTILE,
        rounds=g.ROUNDS,
        width=g.WIDTH,
        proposals=g.WIDTH,
        alpha=list(g.ALPHA),
        rho=g.RHO,
        noise_relative_sd=u.p.NOISE,
        threads=r.THREADS,
        workers=r.WORKERS,
        device="cpu",
        dtype=str(u.p.DTYPE),
        source_hashes=hashes(),
    )


def run(out):
    identity = r.gate_code_identity()
    settings = dict(
        **config(),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        torch=torch.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
    )
    rows = []
    out.touch(exist_ok=False)
    with multiprocessing.get_context("spawn").Pool(r.WORKERS, initializer=r.configure) as pool:
        jobs = [(seed, identity) for seed in SEEDS]
        for chunk in pool.imap_unordered(worker, jobs):
            rows.extend(chunk)
            rows.sort(key=lambda row: row["seed"])
            r.write_atomic(out, dict(config=settings, rows=rows))
            print(f"seed {chunk[0]['seed']} complete, {len(rows)} rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    r.configure()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("specify a new .json path")
    run(args.out)
