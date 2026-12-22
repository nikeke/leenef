"""Independent fixed-size replication of the component selection contrast."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path
from statistics import mean, median, stdev

import run_space as u
import space_summary as summary
import torch
from scipy.stats import t

SEEDS = range(1000, 1160)
N = 4000


def hashes():
    return u.hashes() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in map(Path, (__file__, summary.__file__))
    }


def batch(seed, identity):
    x, noise, w = u.p.streams(seed, 3, max(u.SIZES))
    x, noise = x[:N], noise[:N]
    start = time.perf_counter()
    bank = u.s.Bank(w)
    setup = time.perf_counter() - start
    nodes, project = u.grid(3, bank.alpha)
    g = bank.measurements(x)
    phi = u.hc.features(x, bank.alpha)
    for family in u.VARIED:
        y, truth = u.training(seed, family, x, phi, noise, bank.alpha, nodes, project)
        start = time.perf_counter()
        b = y @ g / N
        fits, diag = bank.fit(b, N)
        elapsed = time.perf_counter() - start
        fits["poly"] = project @ bank.previous(b).evaluate(nodes)
        fits["direct"] = y @ phi / N
        yield dict(
            code_identity=identity,
            seed=seed,
            family=family,
            n=N,
            dataset_metadata=u.p.hashes(x, y, w),
            setup_seconds=setup,
            fit_seconds=elapsed,
            design=bank.diagnostics,
            **u.score(bank, fits, diag, truth),
        )


def run(path):
    identity = u.gate_code_identity()
    config = dict(
        off_protocol=True,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seeds=list(SEEDS),
        sizes=[N],
        varied=u.VARIED,
        blocks=u.s.NAMES,
        arms=u.s.ARMS,
        probes=32,
        noise_relative_sd=u.p.NOISE,
        torch=torch.__version__,
        platform=platform.platform(),
        threads=4,
        device="cpu",
        dtype=str(u.p.DTYPE),
        source_hashes=hashes(),
    )
    rows = []
    path.touch(exist_ok=False)
    for seed in SEEDS:
        rows.extend(batch(seed, identity))
        u.write_atomic(path, dict(config=config, rows=rows))
        print(f"seed {seed} complete, {len(rows)} rows", flush=True)


def contrast(rows, ref):
    delta = [
        mean(summary.value(r, "pick_v") - summary.value(r, ref) for r in rows if r["seed"] == seed)
        for seed in SEEDS
    ]
    avg = mean(delta)
    half = t.ppf(0.95, len(delta) - 1) * stdev(delta) / math.sqrt(len(delta))
    omit = [(sum(delta) - d) / (len(delta) - 1) for d in delta]
    wins = sum(d > 0 for d in delta)
    print(
        f"Pick V minus {ref} {avg:+.7f} [{avg - half:+.7f}, {avg + half:+.7f}] median {median(delta):+.7f} positive {wins} zero {delta.count(0)} omit {min(omit):+.7f} to {max(omit):+.7f}"
    )
    return avg - half


def summarize(path):
    archive = json.loads(path.read_text())
    if archive["config"]["source_hashes"] != hashes():
        raise ValueError("source hashes differ")
    identity = u.gate_code_identity()
    rows = [r for r in archive["rows"] if r["code_identity"] == identity]
    keys = {(r["seed"], r["family"], r["n"]) for r in rows}
    expected = {(seed, f, N) for seed in SEEDS for f in u.VARIED}
    if not rows or not keys <= expected or len(keys) != len(rows):
        raise ValueError("empty, duplicate or unexpected cells")
    print(f"{len(keys)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    print(N, *u.s.ARMS)
    summary.describe("varied", rows)
    for family in u.VARIED:
        subset = [r for r in rows if r["family"] == family]
        if subset:
            summary.describe(family, subset)
    if keys == expected:
        lower = [contrast(rows, arm) for arm in ("freeze", "pick_g", "full_v")]
        print("improved selection", min(lower[:2]) > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--summary", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    if args.summary:
        summarize(args.summary)
    elif args.out.suffix != ".json" or args.out.exists():
        parser.error("specify a new .json path")
    else:
        run(args.out)
