"""Exploratory probe 14: a conditional variance from the same features.

Unreviewed.  The CT-1 scorer codes every symbol with one lagged EWMA of
squared errors.  Here a second decoder column, fitted by the same ridge
to log(out-of-sample squared error), predicts the variance from the
current window; a lagged EWMA of the normalized squared error keeps it
calibrated.  Everything is causal (targets are errors of predictions made
before the symbol was absorbed).  Fixed banks and linear AR only.

Usage: probe14_hetero.py SOURCE WIDTH|ar ALPHA [WINDOW]
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import probe9_bounded as p9  # noqa: E402
from probe7_frontier import BLOCK, WARMUP, _mixed_bits, _rng  # noqa: E402

from leenef import NEFLayer  # noqa: E402
from leenef.solvers import solve_from_normal_equations  # noqa: E402

torch.set_num_threads(3)
source, kind, alpha = sys.argv[1], sys.argv[2], float(sys.argv[3])
sym, grid, kw = p9.load(source)
window = int(sys.argv[4]) if len(sys.argv) > 4 else kw["window"]
recon = grid.reconstruct(sym)
x, y = recon[:-1].unfold(0, window, 1), recon[window:]
if kind == "ar":
    def encode(w):
        return torch.cat((w.new_ones((len(w), 1)), w), dim=1)
else:
    layer = NEFLayer(window, max(1600, int(kind)), 1, gain=(0.5, 2.0),
                     rng=_rng(kw["seed"], "initial_bank"), centers=x[:WARMUP]).double()
    layer.prune(torch.arange(int(kind)))
    encode = layer.encode
floor = grid.delta**2 / 12
pol = (alpha, "trace")
out = {}
with torch.no_grad():
    for mode in ("ewma", "hetero"):
        t0 = time.perf_counter()
        bits = torch.full((len(sym),), grid.n_bits, dtype=torch.float64)
        f0 = encode(x[:WARMUP])
        gram, cross = f0.T @ f0, f0.T @ y[:WARMUP, None]
        gram2, cross2 = torch.zeros_like(gram), torch.zeros_like(cross)
        state = kw["var0"]
        for start in range(WARMUP, len(x), BLOCK):
            stop = min(start + BLOCK, len(x))
            f = encode(x[start:stop])
            pred = (f @ solve_from_normal_equations(gram, cross, alpha=pol)).flatten()
            if mode == "hetero" and start > WARMUP:
                logv = (f @ solve_from_normal_equations(gram2, cross2, alpha=pol)).flatten()
                shape = logv.clamp(math.log(floor) - 3, math.log(kw["var0"]) + 6).exp()
            else:
                shape = torch.ones_like(pred)
            e2 = (y[start:stop] - pred).square()
            scales = []
            for err, sh in zip(e2.tolist(), shape.tolist(), strict=True):
                scales.append(max(state * sh, floor))
                state = 0.99 * state + 0.01 * err / sh
            sl = slice(window + start, window + stop)
            bits[sl] = _mixed_bits(grid, sym[sl], pred, pred.new_tensor(scales))
            gram.addmm_(f.T, f)
            cross.addmm_(f.T, y[start:stop, None])
            gram2.addmm_(f.T, f)
            cross2.addmm_(f.T, (e2 + floor).log()[:, None])
        out[mode] = bits
        print(f"{source} {kind} window={window} alpha={alpha:g} {mode:6s} all={bits.mean():.3f} "
              f"after20k={bits[20000:].mean():.3f} {time.perf_counter() - t0:.0f}s", flush=True)
