"""Exploratory probe (NOT confirmatory): validation-free ridge strength.

Everything below the validation columns uses only the sufficient statistics
(G = A^T A, R = A^T Y, diag(Y^T Y), N).  With G = V diag(L) V^T and
Rt = V^T R, for a fixed ridge strength lam:

  df(lam)   = sum_i L_i / (L_i + lam)
  rss_c     = yty_c - sum_i Rt_ic^2 (L_i + 2 lam) / (L_i + lam)^2
  GCV       = N * sum_c rss_c / (N - df)^2
  -log ev_c = N/2 log(S_c / N) - n/2 log lam + 1/2 sum_i log(L_i + lam),
              S_c = yty_c - sum_i Rt_ic^2 / (L_i + lam)   (noise profiled out)

Validation accuracy is reported only to judge the two criteria; the test
split is never touched.
"""

import argparse
import json

import torch

from benchmarks.neuron_selection.common import (
    ALPHAS,
    IMAGE_SHAPES,
    accumulate,
    keyed_rng,
    make_layer,
    make_split,
    stats,
)
from benchmarks.sl_clean.datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--datasets", default="MNIST,FashionMNIST,CIFAR10")
p.add_argument("--strategies", default="hypersphere,receptive_field")
p.add_argument("--widths", default="1000,5000")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=8)
p.add_argument("--out", required=True)
args = p.parse_args()
torch.set_num_threads(args.threads)
CH = 4096
rows = []

with torch.no_grad():
    for dataset in args.datasets.split(","):
        bundle = load_dataset(dataset, preprocessing="div255_flat")
        split = make_split(bundle, args.seed)
        n_fit = len(split.x_fit)
        yty = split.y_targets.double().square().sum(dim=0)
        for strategy in args.strategies.split(","):
            for width in [int(w) for w in args.widths.split(",")]:
                layer = make_layer(
                    split, width, strategy, IMAGE_SHAPES[dataset], keyed_rng(args.seed, "pool")
                )
                accumulate(layer, split, CH)
                normal, cross = (t.double() for t in stats(layer))
                # Spectral decomposition for scanning the ridge path; not a ridge solve.
                eigenvalues, vectors = torch.linalg.eigh(normal)
                eigenvalues.clamp_min_(0)
                rotated = vectors.T @ cross
                val_rot = torch.cat(
                    [layer.encode(b).double() @ vectors for b in split.x_val.split(CH)]
                )
                scale = float(normal.trace() / width)
                grid = scale * torch.logspace(-9, 1, 81, dtype=torch.float64)
                gcv, evidence, val_acc, dof = [], [], [], []
                for lam in grid:
                    shrink = 1 / (eigenvalues + lam)
                    df = (eigenvalues * shrink).sum()
                    sq = rotated.square()
                    rss = yty - (sq * ((eigenvalues + 2 * lam) * shrink.square())[:, None]).sum(0)
                    fit = yty - (sq * shrink[:, None]).sum(0)
                    gcv.append(float(n_fit * rss.sum() / (n_fit - df) ** 2))
                    evidence.append(
                        float(
                            (n_fit / 2 * (fit / n_fit).log()).sum()
                            + len(yty)
                            * (-width / 2 * lam.log() + 0.5 * (eigenvalues + lam).log().sum())
                        )
                    )
                    pred = val_rot @ (shrink[:, None] * rotated)
                    val_acc.append(float((pred.argmax(1) == split.y_val).double().mean()))
                    dof.append(float(df))
                pick = {
                    "val": max(range(len(grid)), key=lambda i: val_acc[i]),
                    "gcv": min(range(len(grid)), key=lambda i: gcv[i]),
                    "evidence": min(range(len(grid)), key=lambda i: evidence[i]),
                }
                coarse = {
                    a: val_acc[
                        min(range(len(grid)), key=lambda i: abs(float(grid[i]) - a * scale))
                    ]
                    for a in ALPHAS
                }
                row = {
                    "dataset": dataset,
                    "strategy": strategy,
                    "width": width,
                    "seed": args.seed,
                    "trace_scale": scale,
                    **{f"{k}_alpha_rel": float(grid[i]) / scale for k, i in pick.items()},
                    **{f"{k}_val_acc": val_acc[i] for k, i in pick.items()},
                    **{f"{k}_dof": dof[i] for k, i in pick.items()},
                    "coarse_grid_val_acc": coarse,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
                json.dump(rows, open(args.out, "w"))
