"""Exploratory probe 9: bounded replay, frozen banks (unreviewed, single seed).

After probe 7: full-history replay makes turnover quadratic in stream
length.  Fixed banks saturate within a few thousand symbols, so a short
replay window may be enough.  Also: once selected, does a frozen bank
keep its rate at the cost of a fixed bank of the same width?

Usage: python -u explorations/compression/probe9_bounded.py SOURCE OUT.json
SOURCE: mackey_glass | lorenz | rossler | henon | ecg<record>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from probe7_frontier import SEED, score  # noqa: E402
from probe8_ecg import ROOT, read_212  # noqa: E402

from benchmarks.compression import turnover_panel as panel  # noqa: E402
from benchmarks.compression.quantization import UniformQuantizer  # noqa: E402

N = 100_000


def load(source):
    if source.startswith("ecg"):
        adc = read_212(ROOT / f"data/physionet_mitdb/{source[3:]}.dat")[:N]
        grid = UniformQuantizer(-1024 / 50.0, 1023 / 50.0, 11)
        tuned = json.loads((Path(__file__).parent / f"results/probe8_{source}.json").read_text())
        kw = dict(window=tuned["fixed-200"]["window"], alpha=tuned["fixed-200"]["alpha"])
        return torch.from_numpy(adc.astype(np.int64)), grid, dict(var0=1.0, seed=7, **kw)
    cal = json.loads((ROOT / "results/compression/ct1/calibrations.json").read_text())
    info = cal["grids"][source]
    choice = cal["choices"][f"{source}/low"]["width_control"].split(":")
    grid = UniformQuantizer(**info["grid"])
    panel.N = N
    raw = panel._noisy(panel._clean(source, SEED), source, SEED, "low", info["sd"])
    return (
        panel._stream(raw, grid).symbols,
        grid,
        dict(window=int(choice[1]), alpha=float(choice[2]), var0=info["sd"] ** 2,
             seed=panel.sub_seed(SEED, "model")),
    )


ARMS = {  # label: (width, cand, period, early, replay_rows, freeze)
    "t200-r2k": (200, 200, 1000, 4000, 2000, 0),
    "t200-r5k": (200, 200, 1000, 4000, 5000, 0),
    "t200-r10k": (200, 200, 1000, 4000, 10000, 0),
    "t200-r5k-p200": (200, 200, 200, 0, 5000, 0),
    "t200-r5k-c800": (200, 800, 1000, 4000, 5000, 0),
    "t100-r5k-p200": (100, 100, 200, 0, 5000, 0),
    "t400-r10k": (400, 400, 1000, 4000, 10000, 0),
    "t200-full-freeze20k": (200, 200, 1000, 4000, 0, 20000),
    "t200-full-freeze50k": (200, 200, 1000, 4000, 0, 50000),
    "t200-r5k-p200-freeze30k": (200, 200, 200, 0, 5000, 30000),
}


def main():
    source, out = sys.argv[1], Path(sys.argv[2])
    torch.set_num_threads(3)
    sym, grid, kw = load(source)
    results = json.loads(out.read_text()) if out.exists() else {}
    for label, (width, cand, period, early, rows, freeze) in ARMS.items():
        if label in results:
            continue
        t0 = time.perf_counter()
        bits, turns, replay = score(
            sym, grid, width=width, cand=cand, period=period, early=early,
            replay_rows=rows, freeze=freeze, **kw,
        )
        secs = time.perf_counter() - t0
        seg = [float(p.mean()) for p in bits.split(5000)]
        results[label] = {
            "bps": float(bits.mean()), "first20k_bps": float(bits[:20000].mean()),
            "last20k_bps": float(bits[-20000:].mean()), "segments_5000_bps": seg,
            "seconds": secs, "turnovers": turns, "replay_rows": replay,
        }
        out.write_text(json.dumps(results, indent=1))
        print(
            f"{source} {label:24s} all={bits.mean():.3f} first20k={bits[:20000].mean():.3f} "
            f"last20k={bits[-20000:].mean():.3f} {secs:6.1f}s turns={turns} "
            + " ".join(f"{s:.2f}" for s in seg[::2]),
            flush=True,
        )


if __name__ == "__main__":
    main()
