"""Exploratory probe 15: conditional-variance head with turnover (unreviewed).

Usage: probe15_hetero_turnover.py SOURCE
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
if not source.startswith("ecg"):
    kw["alpha"] = 1e-8 if source == "henon" else 1e-7
arms = [  # label, width, cand, freeze, hetero, var_alpha
    ("fixed-800 hetero", 800, 0, 0, True, None),
    ("fixed-800 hetero va=1e-3", 800, 0, 0, True, 1e-3),
    ("fixed-800 hetero va=1e-2", 800, 0, 0, True, 1e-2),
    ("T200 ewma", 200, 200, 0, False, None),
    ("T200 hetero", 200, 200, 0, True, None),
    ("T200 hetero va=1e-3", 200, 200, 0, True, 1e-3),
    ("T200-freeze20k hetero va=1e-3", 200, 200, 20000, True, 1e-3),
    ("T400 hetero va=1e-3", 400, 400, 0, True, 1e-3),
]
for label, width, cand, freeze, hetero, va in arms:
    t0 = time.perf_counter()
    bits, *_ = score(sym, grid, width=width, cand=cand, early=4000, freeze=freeze,
                     hetero=hetero, var_alpha=va, **kw)
    print(f"{source} {label:30s} all={bits.mean():.3f} after20k={bits[20000:].mean():.3f} "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
