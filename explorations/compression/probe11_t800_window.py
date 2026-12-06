"""Exploratory probe 11: turnover-800 with a 20000-row replay window (unreviewed).

Usage: probe11_t800_window.py SOURCE   (compare with turn-800 in probe 7/8)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import probe9_bounded as p9  # noqa: E402
from probe7_frontier import score  # noqa: E402

torch.set_num_threads(3)
source = sys.argv[1]
sym, grid, kw = p9.load(source)
t0 = time.perf_counter()
bits, turns, _ = score(
    sym, grid, width=800, cand=800, early=4000, replay_rows=20000, **kw
)
print(
    f"{source} t800-r20k all={bits.mean():.3f} first20k={bits[:20000].mean():.3f} "
    f"last20k={bits[-20000:].mean():.3f} {time.perf_counter() - t0:.1f}s turns={turns}",
    flush=True,
)
