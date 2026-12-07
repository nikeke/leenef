"""Exploratory probe 18 (unreviewed): transfer of offline-selected banks.

Usage: probe18_transfer.py FAMILY

Folds over the non-evaluation streams (seeds 100-102; ECG records 100, 112,
208): banks are selected on two streams and used, frozen and with a cold
decoder, on the third.  Only the first fold (test stream 100) completed: the
decoder-prior arms that followed it failed on a scripting error (fixed
here) and were moved to probe 20.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import ct3lib as L  # noqa: E402

torch.set_num_threads(2)
family = sys.argv[1]
N = 100_000
idents = (100, 112, 208) if family == "ecg" else (100, 101, 102)
window, a200, a800, awide = L.CT2[family]
a400 = 1e-4 if family == "ecg" else 1e-6
out = Path(__file__).parent / "results" / f"probe18_{family}.json"
results: dict = {}
streams = {i: L.load(family, i, N) for i in idents}


def go(label, ident, **kw):
    r = L.run(*streams[ident], window=window, **kw)
    bank, stats = r.pop("bank"), r.pop("stats")
    results[f"{ident}/{label}"] = r
    out.write_text(json.dumps(results, indent=1))
    print(
        f"{family} {ident} {label:18s} all={r['bps']:.4f} first5k={r['first5k']:.4f} "
        f"after20k={r['after20k']:.4f} last25k={r['last25k']:.4f} {r['seconds']:.0f}s",
        flush=True,
    )
    return bank, stats


def prior_of(bank, train, alpha):
    total = None
    for i in train:
        s = L.run(*streams[i], window=window, width=len(bank[1]), alpha=alpha, init=bank)["stats"]
        if total is None:
            total = s
        else:
            total = {k: total[k] + s[k] for k in s}
    return total


for test in idents:
    train = [i for i in idents if i != test]
    seed = streams[test][3]
    pooled = [streams[i] for i in train]
    kw = dict(window=window, alpha=a200, rounds=100)
    b200 = L.pretrain(pooled, seed, width=200, **kw)
    b200f = L.pretrain(pooled, seed, width=200, proposer="fresh", **kw)
    b400 = L.pretrain(pooled, seed, width=400, **{**kw, "alpha": a400})
    print(f"{family} fold {test}: banks ready", flush=True)
    late = set(range(5000, N, 1000))
    go("T200-mutate", test, width=200, alpha=a200, events=L.ct2_events(N), proposer="mutate")
    go("pre200", test, width=200, alpha=a200, init=b200)
    go("pre200-fresh", test, width=200, alpha=a200, init=b200f)
    go("pre400", test, width=400, alpha=a400, init=b400)
    go("pre200+late", test, width=200, alpha=a200, init=b200, events=late, proposer="mutate")
    p200 = prior_of(b200, train, a200)
    for rows in (1000, 10000):
        go(
            f"pre200+prior{rows}",
            test,
            width=200,
            alpha=a200,
            init=b200,
            prior=p200,
            prior_rows=rows,
            warmup=100,
        )
    p400 = prior_of(b400, train, a400)
    go(
        "pre400+prior10000",
        test,
        width=400,
        alpha=a400,
        init=b400,
        prior=p400,
        prior_rows=10000,
        warmup=100,
    )
    if test == idents[-1]:
        for rho in (0.1, 0.6):
            go(
                f"T200-mutate-r{rho}",
                test,
                width=200,
                alpha=a200,
                events=L.ct2_events(N),
                proposer="mutate",
                rho=rho,
            )
