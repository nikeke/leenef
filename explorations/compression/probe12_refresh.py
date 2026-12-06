"""Exploratory probe 12: is the fixed bank handicapped by early centers?

Unreviewed.  CT-1 fixed banks take their centers from the first 500
windows; turnover candidates take theirs from recent data.  Control: a
fixed bank whose units are all replaced once, after 4000 scored targets,
by fresh units centered on the whole history so far (no selection).

Usage: probe12_refresh.py SOURCE WIDTH
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import probe9_bounded as p9  # noqa: E402
from probe7_frontier import BLOCK, WARMUP, _mixed_bits, _rng  # noqa: E402

from leenef import NEFLayer, make_encoders  # noqa: E402
from leenef.solvers import solve_from_normal_equations  # noqa: E402

torch.set_num_threads(3)
source, width = sys.argv[1], int(sys.argv[2])
sym, grid, kw = p9.load(source)
window, alpha, seed, state = kw["window"], kw["alpha"], kw["seed"], kw["var0"]
recon = grid.reconstruct(sym)
x, y = recon[:-1].unfold(0, window, 1), recon[window:]
bits = torch.full((len(sym),), grid.n_bits, dtype=torch.float64)
layer = NEFLayer(window, max(1600, width), 1, gain=(0.5, 2.0), rng=_rng(seed, "initial_bank"),
                 centers=x[:WARMUP]).double()
layer.prune(torch.arange(width))


def moments(stop):
    f = layer.encode(x[:stop])
    return f.T @ f, f.T @ y[:stop, None]


t0 = time.perf_counter()
gram, cross = moments(WARMUP)
floor = grid.delta**2 / 12
with torch.no_grad():
    for start in range(WARMUP, len(x), BLOCK):
        stop = min(start + BLOCK, len(x))
        coeff = solve_from_normal_equations(gram, cross, alpha=(alpha, "trace"))
        f = layer.encode(x[start:stop])
        pred = (f @ coeff).flatten()
        scales = []
        for e2 in (y[start:stop] - pred).square().tolist():
            scales.append(max(state, floor))
            state = 0.99 * state + 0.01 * e2
        sl = slice(window + start, window + stop)
        bits[sl] = _mixed_bits(grid, sym[sl], pred, pred.new_tensor(scales))
        if stop == len(x):
            break
        if stop - WARMUP == 4000:
            layer.grow(make_encoders(width, window, rng=_rng(seed, "refresh_dirs")),
                       centers=x[:stop], rng=_rng(seed, "refresh_centers"))
            layer.prune(torch.arange(width, 2 * width))
            gram, cross = moments(stop)
        else:
            gram.addmm_(f.T, f)
            cross.addmm_(f.T, y[start:stop, None])
print(f"{source} refresh-{width}: all={bits.mean():.3f} first20k={bits[:20000].mean():.3f} "
      f"last20k={bits[-20000:].mean():.3f} {time.perf_counter() - t0:.1f}s", flush=True)
