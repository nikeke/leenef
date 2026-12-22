"""Explore data-dependent polynomial spaces with the same 32 additive probes."""

import argparse
import hashlib
import math
import platform
import subprocess
import time
from pathlib import Path

import run_weight as old
import space as s
import torch

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic

p, hc = s.p, s.hc
SEEDS = range(950, 970)
SIZES = (4000, 64000)
OLD = old.PRIMARY
VARIED = {
    "linear": (1,),
    "quadratic": (2,),
    "trace3": (3,),
    "cubic": (3,),
    "mixed23": (2, 3),
    "gap14": (1, 4),
    "quartic": (4,),
    "all": (1, 2, 3, 4),
}
CONTROLS = old.CONTROLS
FAMILIES = (*OLD, *VARIED, *CONTROLS)


def hashes():
    files = (__file__, s.__file__, hc.__file__, old.__file__)
    return old.hashes() | {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in map(Path, files)
    }


def grid(dim, alpha):
    x, weights = p.quadrature(dim, 5)
    return x, hc.features(x, alpha).T * weights


def training(seed, family, x, phi, noise, alpha, nodes, project):
    if family not in VARIED:
        y, _ = old.training(seed, family, x, noise)
        # Even the four-leaf control is polynomial through degree four.
        values, _ = old.training(seed, family, nodes, nodes.new_zeros(len(nodes)))
        return y, project @ values
    # Couple the random direction of each degree across families.
    rng = old.subrng(seed, "space_coefficients")
    z = torch.randn(len(alpha), dtype=p.DTYPE, generator=rng)
    if family == "trace3":
        # Independent construction in input space: a cubic in the trace subspace.
        v = z[:3] / z[:3].norm()
        dim = nodes.shape[1]
        values = (nodes @ v) * (nodes.square().sum(1) - dim - 2)
        c = project @ values
        c /= c.norm()
    else:
        degrees = VARIED[family]
        active = torch.tensor(degrees)[:, None] == alpha.sum(1)
        parts = active * z
        c = (parts / parts.norm(dim=1, keepdim=True)).sum(0) / math.sqrt(len(degrees))
    return phi @ c + p.NOISE * noise, c


def score(bank, fits, diag, truth):
    """Teacher-dependent diagnostics run only after every prediction is fixed."""
    power = truth @ truth
    block_power = (bank.blocks @ truth).square().sum(1) / power
    active = block_power > 1e-14
    mask = int(active.long() @ (2 ** torch.arange(len(active))))
    projector = bank.blocks[active].sum(0)
    observed = bank.a @ projector
    inv, info = s.r.inverse_map(observed)
    unseen = (truth - inv @ (observed @ truth)).square().sum() / power
    metrics = {}
    for arm, c in fits.items():
        errors = (bank.blocks @ (truth - c)).square().sum(1) / power
        metrics[arm] = dict(r2=1 - float(errors.sum()), errors=errors.tolist())
    return dict(
        selection=diag,
        true_mask=mask,
        power=float(power),
        fractions=block_power.tolist(),
        support_rank=info["rank"],
        support_size=int(bank.sizes[active].sum()),
        unseen=float(unseen),
        metrics=metrics,
    )


def rows_for(seed, identity):
    for dim in (3, 4):
        x, noise, w = p.streams(seed, dim, max(SIZES))
        start = time.perf_counter()
        bank = s.Bank(w)
        setup = time.perf_counter() - start
        nodes, project = grid(dim, bank.alpha)
        g = bank.measurements(x)
        phi = hc.features(x, bank.alpha)
        for family in FAMILIES:
            if (dim == 4) != (family == "hidden"):
                continue
            y, truth = training(seed, family, x, phi, noise, bank.alpha, nodes, project)
            for n in SIZES:
                start = time.perf_counter()
                b = y[:n] @ g[:n] / n
                fits, diag = bank.fit(b, n)
                elapsed = time.perf_counter() - start
                # Neither these baselines nor the evaluation use the selection routine.
                fits["poly"] = project @ bank.previous(b).evaluate(nodes)
                fits["direct"] = y[:n] @ phi[:n] / n
                yield dict(
                    code_identity=identity,
                    seed=seed,
                    family=family,
                    n=n,
                    dataset_metadata=p.hashes(x[:n], y[:n], w),
                    setup_seconds=setup,
                    fit_seconds=elapsed,
                    design=bank.diagnostics,
                    **score(bank, fits, diag, truth),
                )


def run(path):
    identity = gate_code_identity()
    config = dict(
        off_protocol=True,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(SEEDS),
        sizes=SIZES,
        original=OLD,
        varied=VARIED,
        controls=CONTROLS,
        blocks=s.NAMES,
        arms=s.ARMS,
        probes=32,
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
        rows.extend(rows_for(seed, identity))
        archive = dict(config=config, rows=rows)
        write_atomic(path, archive)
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
