"""Exploratory probe 13: do the 100000-symbol readings survive a tuned ridge?

Unreviewed, seed 200.  Probes 7-9 used the truncated CT-1 ridge (1e-5).
Usage: probe13_tuned_ridge.py SOURCE ALPHA OUT.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import probe9_bounded as p9  # noqa: E402
from probe7_frontier import score  # noqa: E402

torch.set_num_threads(3)
source, alpha, out = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
sym, grid, kw = p9.load(source)
kw["alpha"] = alpha
arms = {  # label: (width, cand, early, freeze)
    "fixed-800": (800, 0, 0, 0),
    "turn-200-early": (200, 200, 4000, 0),
    "t200-full-freeze20k": (200, 200, 4000, 20000),
    "fixed-1600": (1600, 0, 0, 0),
    "turn-800-early": (800, 800, 4000, 0),
    "fixed-3200": (3200, 0, 0, 0),
}
results = json.loads(out.read_text()) if out.exists() else {}
for label, (width, cand, early, freeze) in arms.items():
    if label in results:
        continue
    t0 = time.perf_counter()
    bits, turns, _ = score(sym, grid, width=width, cand=cand, early=early, freeze=freeze, **kw)
    seg = [float(p.mean()) for p in bits.split(5000)]
    results[label] = {"bps": float(bits.mean()), "after20k_bps": float(bits[20000:].mean()),
                      "segments_5000_bps": seg, "seconds": time.perf_counter() - t0}
    out.write_text(json.dumps(results, indent=1))
    print(f"{source} alpha={alpha:g} {label:20s} all={bits.mean():.3f} "
          f"after20k={bits[20000:].mean():.3f} {results[label]['seconds']:.0f}s", flush=True)
