"""Exploratory probe 7 (after CT-1): how far does neuron turnover go?

Unreviewed, single fresh seed, ideal codelengths only.  Questions:

1. Asymptote: on a 5x longer stream, does a turnover bank keep improving,
   and which fixed width does it end up matching?
2. Does selection stack with width (turnover at 100/400/800)?
3. Does a larger candidate pool or a faster cadence help?
4. Does front-loading turnovers (cheap while history is short) remove the
   start-up transient that cost CT-1 its practical gate?

Usage (from the compression worktree, PYTHONPATH=src:.):
    python -u explorations/compression/probe7_frontier.py SOURCE OUT.json [N]
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

from benchmarks.compression import turnover_panel as panel
from benchmarks.compression.quantization import UniformQuantizer
from benchmarks.compression.turnover import BlockConfig, _mixed_bits, _rng, score_blocks
from leenef import NEFLayer, make_encoders
from leenef.selection import prune_from_stats
from leenef.solvers import solve_from_normal_equations

SEED = 200  # fresh: CT-1 used 100-102 (calibration) and 0-9 (evaluation)
WARMUP, BLOCK = 500, 100


@torch.no_grad()
def score(
    symbols, grid, *, window, width, alpha, var0, seed, cand=0, period=1000, early=0,
    replay_rows=0, freeze=0, hetero=False, var_alpha=None,
):
    """CT-1 blockwise scorer with a free candidate count and schedule.

    cand=0 is a fixed bank.  ``early`` adds turnovers every 200 scored
    targets until that many targets have been scored.  ``replay_rows``
    bounds each replay to the most recent rows; the retained bank then
    continues from those windowed statistics (older history is dropped).
    ``freeze`` stops turnover after that many scored targets.  ``hetero``
    adds a second decoder column fitted to log out-of-sample squared
    errors (probe 14) with ridge ``var_alpha``; selection still uses the
    mean target only.
    """
    recon = grid.reconstruct(symbols)
    x = recon[:-1].unfold(0, window, 1)
    y = recon[window:]
    bits = torch.full((len(symbols),), grid.n_bits, dtype=torch.float64)
    layer = NEFLayer(
        window,
        max(1600, width),
        1,
        gain=(0.5, 2.0),
        rng=_rng(seed, "initial_bank"),
        centers=x[:WARMUP],
    ).double()
    layer.prune(torch.arange(width))

    loge2 = x.new_zeros(len(x))  # log out-of-sample squared error per absorbed row

    def moments(start, stop):
        gram = x.new_zeros((layer.n_neurons, layer.n_neurons))
        cross = x.new_zeros((layer.n_neurons, 1))
        for lo in range(start, stop, 8192):
            f = layer.encode(x[lo : min(lo + 8192, stop)])
            gram.addmm_(f.T, f)
            cross.addmm_(f.T, y[lo : min(lo + 8192, stop), None])
        return gram, cross

    def moments2(start, stop):
        start = max(start, WARMUP)
        gram = x.new_zeros((layer.n_neurons, layer.n_neurons))
        cross = x.new_zeros((layer.n_neurons, 1))
        for lo in range(start, stop, 8192):
            f = layer.encode(x[lo : min(lo + 8192, stop)])
            gram.addmm_(f.T, f)
            cross.addmm_(f.T, loge2[lo : min(lo + 8192, stop), None])
        return gram, cross

    pol = (alpha, "trace")
    gram, cross = moments(0, WARMUP)
    gram2, cross2 = torch.zeros_like(gram), torch.zeros_like(cross)
    pol2 = (var_alpha if var_alpha is not None else alpha, "trace")
    state, floor = var0, grid.delta**2 / 12
    turn = replay = 0
    for start in range(WARMUP, len(x), BLOCK):
        stop = min(start + BLOCK, len(x))
        coeff = solve_from_normal_equations(gram, cross, alpha=pol)
        f = layer.encode(x[start:stop])
        pred = (f @ coeff).flatten()
        target = y[start:stop]
        scales = []
        err2 = (target - pred).square()
        if hetero and start > WARMUP:
            logv = (f @ solve_from_normal_equations(gram2, cross2, alpha=pol2)).flatten()
            shape = logv.clamp(math.log(floor) - 3, math.log(var0) + 6).exp().tolist()
        else:
            shape = [1.0] * len(pred)
        for e2, sh in zip(err2.tolist(), shape, strict=True):
            scales.append(max(state * sh, floor))
            state = 0.99 * state + 0.01 * e2 / sh
        loge2[start:stop] = (err2 + floor).log()
        sl = slice(window + start, window + stop)
        bits[sl] = _mixed_bits(grid, symbols[sl], pred, pred.new_tensor(scales))
        if stop == len(x):
            break
        scored = stop - WARMUP
        event = cand and (scored % period == 0 or (scored <= early and scored % 200 == 0))
        if freeze and scored > freeze:
            event = False
        if event:
            turn += 1
            layer.grow(
                make_encoders(cand, window, rng=_rng(seed, f"directions:{turn}")),
                centers=x[max(0, stop - 1000) : stop],
                rng=_rng(seed, f"centers_gains:{turn}"),
            )
            first = max(0, stop - replay_rows) if replay_rows else 0
            gram, cross = moments(first, stop)
            replay += stop - first
            keep = prune_from_stats(
                gram, cross, width, alpha=pol, method="downdate", drop_fraction=0.1
            )
            layer.prune(keep)
            gram, cross = gram[keep[:, None], keep], cross[keep]
            if hetero:
                gram2, cross2 = moments2(first, stop)
        else:
            gram.addmm_(f.T, f)
            cross.addmm_(f.T, target[:, None])
            if hetero:
                gram2.addmm_(f.T, f)
                cross2.addmm_(f.T, loge2[start:stop, None])
    return bits, turn, replay


def main():
    source, out = sys.argv[1], Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
    torch.set_num_threads(3)
    cal = json.loads(
        (Path(__file__).parents[2] / "results/compression/ct1/calibrations.json").read_text()
    )
    info = cal["grids"][source]
    choice = cal["choices"][f"{source}/low"]["width_control"].split(":")
    window, alpha = int(choice[1]), float(choice[2])
    grid = UniformQuantizer(**info["grid"])
    panel.N = n
    raw = panel._noisy(panel._clean(source, SEED), source, SEED, "low", info["sd"])
    stream = panel._stream(raw, grid)
    sym = stream.symbols
    model_seed = panel.sub_seed(SEED, "model")
    var0 = info["sd"] ** 2
    print(f"{source}: n={n} window={window} alpha={alpha} clipped={stream.metadata['saturated']}")

    # The generalized scorer must reproduce the reviewed CT-1 scorer exactly.
    for method, cand in (("fixed", 0), ("turnover", 200)):
        ref = score_blocks(sym[:6000], grid, BlockConfig(window, 200, alpha, var0, model_seed, method))
        mine, _, _ = score(
            sym[:6000], grid, window=window, width=200, alpha=alpha, var0=var0,
            seed=model_seed, cand=cand,
        )
        assert torch.equal(ref.scores.bits, mine), method
    print("generalized scorer reproduces CT-1 scorer bit-for-bit", flush=True)

    arms = [  # (label, width, cand, period, early)
        ("fixed-200", 200, 0, 1000, 0),
        ("fixed-800", 800, 0, 1000, 0),
        ("turn-200", 200, 200, 1000, 0),
        ("turn-100", 100, 100, 1000, 0),
        ("turn-200-early", 200, 200, 1000, 4000),
        ("turn-200-c800", 200, 800, 1000, 0),
        ("turn-200-p200", 200, 200, 200, 0),
        ("turn-400", 400, 400, 1000, 0),
        ("fixed-1600", 1600, 0, 1000, 0),
        ("turn-800", 800, 800, 1000, 0),
        ("fixed-3200", 3200, 0, 1000, 0),
    ]
    results = json.loads(out.read_text()) if out.exists() else {}
    for label, width, cand, period, early in arms:
        if label in results:
            continue
        t0 = time.perf_counter()
        bits, turns, replay = score(
            sym, grid, window=window, width=width, alpha=alpha, var0=var0,
            seed=model_seed, cand=cand, period=period, early=early,
        )
        secs = time.perf_counter() - t0
        seg = [float(p.mean()) for p in bits.split(5000)]
        results[label] = {
            "bps": float(bits.mean()),
            "first20k_bps": float(bits[:20000].mean()),
            "last20k_bps": float(bits[-20000:].mean()),
            "segments_5000_bps": seg,
            "seconds": secs,
            "turnovers": turns,
            "replay_rows": replay,
        }
        out.write_text(json.dumps({**results}, indent=1))
        print(
            f"{label:15s} all={bits.mean():.3f} first20k={bits[:20000].mean():.3f} "
            f"last20k={bits[-20000:].mean():.3f} {secs:7.1f}s turns={turns}  "
            + " ".join(f"{s:.2f}" for s in seg[:: max(1, len(seg) // 10)]),
            flush=True,
        )


if __name__ == "__main__":
    main()
