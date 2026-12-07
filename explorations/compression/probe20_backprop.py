"""Exploratory probe 20 (unreviewed): selected against backprop-trained hidden layers.

Usage: probe20_backprop.py FAMILY

Fold: train on the first two non-evaluation streams, test on the third
(seed 102; ECG record 208).  The hidden layer of a one-hidden-layer abs
network of equal width, trained by Adam with exact readout re-solves, is
used as a frozen bank in the same scorer as the offline-selected bank.
Also: decoder statistics from the training streams as a prior.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import ct3lib as L  # noqa: E402

torch.set_num_threads(2)
family = sys.argv[1]
N = 100_000
idents = (100, 112, 208) if family == "ecg" else (100, 101, 102)
window, a200, a800, awide = L.CT2[family]
out = Path(__file__).parent / "results" / f"probe20_{family}.json"
results: dict = {}
streams = {i: L.load(family, i, N) for i in idents}
test = idents[-1]
pooled = [streams[i] for i in idents[:-1]]
seed = streams[test][3]


def score(label, **kw):
    r = L.run(*streams[test], window=window, width=200, alpha=a200, **kw)
    r.pop("bank"), r.pop("stats")
    results[label] = r
    out.write_text(json.dumps(results, indent=1))
    print(
        f"{family} {test} {label:18s} all={r['bps']:.4f} first5k={r['first5k']:.4f} "
        f"after20k={r['after20k']:.4f} last25k={r['last25k']:.4f} {r['seconds']:.0f}s",
        flush=True,
    )


t0 = time.perf_counter()
b200 = L.pretrain(pooled, seed, window=window, width=200, alpha=a200, rounds=100)
torch.save(b200, out.with_suffix(".bank.pt"))
print(f"{family}: selected bank in {time.perf_counter() - t0:.0f}s", flush=True)
score("fixed-200")
score("pre200", init=b200)
score("pre200+late", init=b200, events=set(range(5000, N, 1000)), proposer="mutate")
prior = None
for i in idents[:-1]:
    s = L.run(*streams[i], window=window, width=200, alpha=a200, init=b200)["stats"]
    prior = s if prior is None else {k: prior[k] + s[k] for k in s}
for rows in (1000, 10000, 100000):
    score(f"pre200+prior{rows}", init=b200, prior=prior, prior_rows=rows, warmup=100)
for label, kw in (
    ("bp200-e40", dict(epochs=40, lr=1e-3)),
    ("bp200-e40-lr3", dict(epochs=40, lr=3e-3)),
    ("bp200-e120", dict(epochs=120, lr=1e-3)),
):
    t0 = time.perf_counter()
    *bank, losses = L.backprop_bank(pooled, seed, window=window, width=200, alpha=a200, **kw)
    fit = time.perf_counter() - t0
    r = L.run(*streams[test], window=window, width=200, alpha=a200, init=tuple(bank))
    r.pop("bank"), r.pop("stats")
    results[label] = {**r, "train_seconds": fit, "loss_first": losses[0], "loss_last": losses[-1]}
    out.write_text(json.dumps(results, indent=1))
    print(
        f"{family} {test} {label:14s} all={r['bps']:.4f} after20k={r['after20k']:.4f} "
        f"last25k={r['last25k']:.4f} train={fit:.0f}s loss {losses[0]:.2e}->{losses[-1]:.2e}",
        flush=True,
    )
