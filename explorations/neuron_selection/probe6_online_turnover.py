"""Exploratory probe (NOT confirmatory): neuron turnover in an online predictor.

Next-sample prediction of a chaotic scalar series from a delay embedding,
scored prequentially: every block is predicted with decoders fitted on
earlier samples only, then absorbed.  Reported as 0.5*log2(MSE) in bits per
sample on standardized data (a fine-quantization codelength proxy; lower is
better, 0 = predicting the mean).

Arms at final width k (all see exactly the same past):
  fixed     random bank, centers from the burn-in
  resample  replace the whole bank every T blocks (recent centers)
  random    every T blocks: +k random candidates (recent centers), OBS -> k
  phd       same, candidates drawn from residual pHd directions
Wider fixed banks are the "just go wider" control.  History is replayed
exactly, as a lossless decoder could (it has all past samples).
"""

import argparse
import json
import math

import torch

from leenef import NEFLayer
from leenef.encoders import make_encoders
from leenef.selection import (
    phd_bases,
    prune_from_stats,
    residual_moments,
    sample_directions_from_bases,
)

M, BURN, BLOCK = 8, 500, 100


def mackey_glass(n, taus, dt=0.1, stride=60):
    """Sampled every stride*dt; ``taus`` are spread evenly over the series."""
    hist = int(max(taus) / dt)
    x = [1.2] * (hist + 1)
    out, total = [], (n + 200) * stride
    for i in range(total):
        tau = taus[min(len(taus) - 1, i * len(taus) // total)]
        lag = x[-1 - int(tau / dt)]
        x.append(x[-1] + dt * (0.2 * lag / (1 + lag**10) - 0.1 * x[-1]))
        if i % stride == 0:
            out.append(x[-1])
    return torch.tensor(out[200:], dtype=torch.float64)


def lorenz(n, dt=0.01, stride=10):
    def f(s):
        x, y, z = s
        return (10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z)

    s, out = (1.0, 1.0, 1.0), []
    for i in range((n + 200) * stride):
        k1 = f(s)
        k2 = f(tuple(a + dt / 2 * b for a, b in zip(s, k1)))
        k3 = f(tuple(a + dt / 2 * b for a, b in zip(s, k2)))
        k4 = f(tuple(a + dt * b for a, b in zip(s, k3)))
        s = tuple(a + dt / 6 * (p + 2 * q + 2 * r + w) for a, p, q, r, w in zip(s, k1, k2, k3, k4))
        if i % stride == 0:
            out.append(s[0])
    return torch.tensor(out[200:], dtype=torch.float64)


def embed(series, noise_rng):
    series = series + 1e-3 * series.std() * torch.randn(len(series), generator=noise_rng).double()
    mean, std = series[: BURN + M].mean(), series[: BURN + M].std()  # causal scaling
    z = ((series - mean) / std).float()
    x = torch.stack([z[i : len(z) - M + i] for i in range(M)], dim=1)
    return x, z[M:, None]


@torch.no_grad()
def run(x, y, arm, k, seed, window, period, alpha):
    rng = torch.Generator().manual_seed(1000 * seed + 17)
    layer = NEFLayer(
        M, k, 1, activation="abs", gain=(0.5, 2.0), centers=x[:BURN],
        encoder_strategy="hypersphere", rng=rng,
    )  # fmt: skip

    def refit(stop):
        start = 0 if window is None else max(0, stop - window)
        layer._ata = layer._aty = None
        layer.partial_fit(x[start:stop], y[start:stop])
        layer.solve_accumulated(alpha=alpha)
        return x[start:stop], y[start:stop]

    refit(BURN)
    errors = []
    for block, start in enumerate(range(BURN, len(x) - BLOCK + 1, BLOCK)):
        stop = start + BLOCK
        errors.append((layer(x[start:stop]) - y[start:stop]).square().flatten())
        if arm == "fixed" or (block + 1) % period:
            if window is None:
                layer.partial_fit(x[start:stop], y[start:stop])
                layer.solve_accumulated(alpha=alpha)
            else:
                refit(stop)
            continue
        xh, yh = refit(stop)
        recent = xh[-10 * BLOCK :]
        if arm == "resample":
            layer = NEFLayer(
                M, k, 1, activation="abs", gain=(0.5, 2.0), centers=recent,
                encoder_strategy="hypersphere", rng=rng,
            )  # fmt: skip
            refit(stop)
            continue
        if arm == "phd":
            moments = residual_moments(xh, yh - layer(xh), mean=xh.mean(dim=0))
            directions = sample_directions_from_bases(k, phd_bases(moments, M // 2), rng=rng)
        else:
            directions = make_encoders(k, M, strategy="hypersphere", rng=rng)
        layer.grow(directions, centers=recent, rng=rng)
        layer.partial_fit(xh, yh)
        keep = prune_from_stats(
            layer._ata, layer._aty, k, alpha=alpha, method="downdate", drop_fraction=0.1
        )
        layer.prune(keep)
        layer.solve_accumulated(alpha=alpha)
    errors = torch.cat(errors).double()
    half = len(errors) // 2
    return [0.5 * math.log2(float(e.mean())) for e in (errors, errors[half:])]


p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=12000)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--k", type=int, default=200)
p.add_argument("--out", required=True)
args = p.parse_args()
torch.set_num_threads(4)
SERIES = {
    "mackey_glass": (lambda: mackey_glass(args.n, (17,)), None),
    "lorenz": (lambda: lorenz(args.n), None),
    "mackey_glass_switch": (lambda: mackey_glass(args.n, (17, 30, 22)), 3000),
}
ARMS = [("fixed", args.k), ("fixed", 2 * args.k), ("fixed", 4 * args.k)] + [
    (arm, args.k) for arm in ("resample", "random", "phd")
]
rows = []
for name, (make, window) in SERIES.items():
    x, y = embed(make(), torch.Generator().manual_seed(7))
    for alpha in (1e-3, 1e-4):  # 1e-6 is unstable with float32 statistics
        for arm, k in ARMS:
            bits = [
                run(x, y, arm, k, seed, window, 10, (alpha, "trace")) for seed in range(args.seeds)
            ]
            row = {
                "series": name, "window": window, "alpha": alpha, "arm": arm, "k": k,
                "bits_all": sum(b[0] for b in bits) / len(bits),
                "bits_second_half": sum(b[1] for b in bits) / len(bits),
                "per_seed_all": [b[0] for b in bits],
            }  # fmt: skip
            rows.append(row)
            print(json.dumps(row), flush=True)
            json.dump(rows, open(args.out, "w"))
