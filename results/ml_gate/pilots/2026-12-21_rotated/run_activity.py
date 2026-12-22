"""Compare activity and generic label measurements on the same fixed neurons."""

import argparse
import hashlib
import platform
import subprocess
from pathlib import Path

import run_ordinary as u
import torch

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic

rb, p = u.rb, u.p
SEEDS = range(1224, 1288)
PRIMARY = max(u.REFS)


class Panel:
    """Build the three estimators once per seed and reference size."""

    def __init__(self, raw, reference_raw, g, h, diagnostic):
        blocks = rb.groups(u.neurons.SIZES)
        self.reference = rb.Reference(h, reference_raw, True)
        self.train = self.reference.transform(raw)
        self.g = g
        self.banks = {
            "generic": rb.Empirical(self.reference, blocks),
            "matched": rb.Empirical(rb.Reference(h[:, :34], self.reference.phi, False), blocks),
            "activity": rb.Empirical(
                rb.Reference(self.reference.phi, self.reference.phi, False), blocks
            ),
        }
        self.inverse = None
        if diagnostic:
            self.inverse, diag = u.s.r.inverse_map(self.train)
            if diag["rank"] != self.train.size(1):
                raise ValueError("training activity matrix lacks full column rank")

    def fit(self, y):
        means = self.g.T @ y / u.N
        activity = self.train.T @ y / u.N
        measurements = dict(generic=means, matched=means[:34], activity=activity)
        all_fits, diagnostics = {}, {}
        for name, b in measurements.items():
            bank = self.banks[name]
            fits, details = u.fitted(bank, b)
            all_fits.update({f"{name}/{arm}": c for arm, c in fits.items()})
            diagnostics[name] = details

        all_fits.update(rb.decoders(self.reference, self.train, y))
        return all_fits, diagnostics

    def score(self, y, clean, truth, test_raw):
        fits, details = self.fit(y)
        if self.inverse is not None:
            # Oracle diagnostic. Remove only the clean empirical projection residual.
            residual = clean - self.train @ (self.inverse @ clean)
            if (self.train.T @ residual).norm() > 1e-10 * self.train.norm() * clean.norm():
                raise ValueError("projection changed activity moments")
            b = self.g.T @ (y - residual) / u.N
            diagnostic, info = u.fitted(self.banks["generic"], b)
            fits.update({f"projected/{arm}": c for arm, c in diagnostic.items()})
            details["projected"] = dict(
                **info, residual_fraction=float(residual.square().sum() / clean.square().sum())
            )
        return dict(banks=details, r2=u.evaluate(fits, truth, self.reference.transform(test_raw)))


def batch(seed, identity):
    x, noise, w = p.streams(seed, 3, u.N)
    z = u.inputs(seed, "reference", PRIMARY)
    pop = u.neurons.Population(seed)
    raw, reference_raw = pop.features(x), pop.features(z)
    g, h = rb.probes(x, w), rb.probes(z, w)
    panels = {str(m): Panel(raw, reference_raw[:m], g, h[:m], m == PRIMARY) for m in u.REFS}
    calibration = u.inputs(seed, "calibration", u.CAL)
    rms = pop.targets(calibration).square().mean(0).sqrt()
    clean = pop.targets(x)
    noisy = clean + p.NOISE * noise[:, None] * rms
    test = u.inputs(seed, "test", u.TEST)
    truth = pop.targets(test)
    test_raw = pop.features(test)
    for j, family in enumerate(u.neurons.FAMILIES):
        y = noisy[:, j].contiguous()
        fits = {
            m: panel.score(y, clean[:, j], truth[:, j], test_raw) for m, panel in panels.items()
        }
        yield dict(
            code_identity=identity,
            seed=seed,
            n=u.N,
            family=family,
            noise_sd=float(p.NOISE * rms[j]),
            dataset_metadata=u.metadata(
                x=x,
                w=w,
                y=y,
                clean=clean[:, j],
                reference=z,
                calibration=calibration,
                test=test,
                truth=truth[:, j],
                **pop.parameters(),
            ),
            fits=fits,
        )


def hashes():
    return u.hashes() | {
        Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }


def run(path):
    identity = gate_code_identity()
    config = dict(
        off_protocol=True,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(SEEDS),
        train=u.N,
        reference=u.REFS,
        test=u.TEST,
        calibration=u.CAL,
        aligned=u.ALIGNED,
        between=u.BETWEEN,
        controls=u.CONTROLS,
        groups=u.neurons.GROUPS,
        sizes=u.neurons.SIZES,
        measurements=dict(generic=41, matched=34, activity=34),
        projection_reference=PRIMARY,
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
