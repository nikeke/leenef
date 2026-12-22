"""Matched flat and two-layer turnover at 34 total neurons."""

import argparse
import hashlib
import multiprocessing
import platform
import subprocess
import time
from pathlib import Path

import compose as c
import scipy
import torch

g, s = c.g, c.s
r, u = s.r, s.u
SEEDS = range(1416, 1480)
LINKS = ("sin", "fold", "cos", "pair")
SHARED = tuple("shared_" + key for key in LINKS)
ROTATED = tuple("rotated_" + key for key in LINKS)
FAMILIES = (*r.FAMILIES, *SHARED, *ROTATED)


def hashes():
    return s.hashes() | {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in map(Path, (__file__, c.__file__, c.compose_prune.__file__))
    }


class Teachers:
    """Apply the same hidden maps in the supplied basis and after rotating the inputs."""

    def __init__(self, pop, calibration):
        self.pop = pop
        p = pop.parameters()
        self.rotation = p["rotation"]
        self.means = torch.repeat_interleave(p["feature_means"], torch.tensor(g.of.SIZES))[::2]
        dense = p["aligned_decoders"][::2, 5]
        left = g.TYPES[::2] < 2
        self.weight = torch.stack((dense, dense * left, dense * ~left), 1)
        self.scale = self.latents(calibration).square().mean(0).sqrt()
        raw = self.outer(calibration)
        self.mean = raw.mean(0)

    def latents(self, x):
        return (self.pop.features(x)[:, ::2] - self.means) @ self.weight

    def outer(self, x):
        h, left, right = (self.latents(x) / self.scale).unbind(1)
        return torch.stack(
            ((1.5 * h).sin(), (h + 0.5).abs(), (1.5 * h).cos(), left + right + left * right), 1
        )

    def targets(self, x):
        return torch.cat(
            (
                self.pop.targets(x),
                self.outer(x) - self.mean,
                self.outer(x @ self.rotation) - self.mean,
            ),
            1,
        )


def assess(bundle, test, truth):
    models, stats, passed = bundle
    records = [
        dict(partial_f=f, passed=keep, fits={})
        for f, keep in zip(stats.tolist(), passed.tolist(), strict=True)
    ]
    total = (truth - truth.mean(0)).square().sum(0)
    for arm, model in models.items():
        bank = model.bank
        pred = torch.cat([model.predict(chunk) for chunk in test.split(4000)], 1).T
        scores = 1 - (pred - truth).square().sum(0) / total
        if not scores.isfinite().all():
            raise ArithmeticError("nonfinite test score")
        counts = model.count()
        for j, row in enumerate(records):
            fields = [bank.units[j], bank.center[j], bank.scale[j], bank.readout[j], model.bias[j]]
            if model.signal is not None:
                z = model.signal
                fields.extend((z.center, z.scale, z.weights[j]))
            row["fits"][arm] = dict(
                r2=float(scores[j]),
                deep=int(counts[j]),
                train_objective=float(bank.objective[j]),
                model_hash=u.p.digest(torch.cat([t.flatten() for t in fields])),
            )
    return records


def batch(seed, identity):
    x, noise, _ = u.p.streams(seed, 3, u.N)
    pop = u.neurons.Population(seed)
    calibration = u.inputs(seed, "calibration", u.CAL)
    teacher = Teachers(pop, calibration)
    rms = teacher.targets(calibration).square().mean(0).sqrt()
    noisy = teacher.targets(x) + u.p.NOISE * noise[:, None] * rms
    base = g.initial(pop.parameters())
    clock = time.perf_counter()
    bundle = c.fit(x, noisy, base, seed)
    seconds = time.perf_counter() - clock
    test = u.inputs(seed, "test", u.TEST)
    truth = teacher.targets(test)
    results = assess(bundle, test, truth)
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
                truth=truth[:, j],
                hidden_weights=teacher.weight,
                hidden_scales=teacher.scale,
                link_means=teacher.mean,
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
        prefix=c.PREFIX,
        test=u.TEST,
        calibration=u.CAL,
        families=list(FAMILIES),
        arms=list(c.ARMS),
        method="gain",
        quantile=s.QUANTILE,
        rounds=g.ROUNDS,
        width=g.WIDTH,
        protected=c.CORE,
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
