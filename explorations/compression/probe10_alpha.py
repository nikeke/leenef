"""Exploratory probe 10: was the CT-1 ridge grid truncated at 1e-5?

Unreviewed, seed 200, first 20000 symbols.  Usage: probe10_alpha.py SOURCE
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import probe9_bounded as p9  # noqa: E402
from probe7_frontier import score  # noqa: E402

p9.N = 20_000
torch.set_num_threads(3)
source = sys.argv[1]
sym, grid, kw = p9.load(source)
kw.pop("alpha")
for width, cand in ((200, 0), (800, 0), (1600, 0), (200, 200)):
    for alpha in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        t0 = time.perf_counter()
        try:
            bits, *_ = score(sym, grid, width=width, cand=cand, early=4000, alpha=alpha, **kw)
            msg = f"{bits.mean():.3f} second-half {bits[10000:].mean():.3f}"
        except Exception as exc:  # numerical failure is a finding here
            msg = f"FAILED {type(exc).__name__}: {exc}"
        print(f"{source} width={width} cand={cand} alpha={alpha:g}: {msg} "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
