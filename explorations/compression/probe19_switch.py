"""Exploratory probe 19 (unreviewed): a pretrained bank under a regime switch.

Mackey-Glass with delay 17 -> 30 -> 22 at thirds of 150000 symbols (the
CT-1 drift generator), seed 102, and its stationary control.  The bank is
selected offline on stationary delay-17 streams (seeds 100, 101).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import ct3lib as L  # noqa: E402

from benchmarks.compression.quantization import UniformQuantizer  # noqa: E402
from benchmarks.compression.turnover import sub_seed  # noqa: E402
from benchmarks.compression.turnover_panel import _clean, _noisy, _stream  # noqa: E402

torch.set_num_threads(3)
N = 150_000
_, a200, a800, _ = L.CT2["mackey_glass"]
window = 32  # covers all three delays; at CT-2's window of 20 the later regimes are
# limited by the missing delayed term (fixed-800: 3.0, 7.3, 6.7 bits per third)
info = json.loads((L.ROOT / "results/compression/ct1/calibrations.json").read_bytes())
info = info["grids"]["mackey_glass"]
grid = UniformQuantizer(**info["grid"])
out = Path(__file__).parent / "results" / "probe19_switch.json"
results: dict = {}
train = [L.load("mackey_glass", i, 100_000) for i in (100, 101)]
t0 = time.perf_counter()
bank = L.pretrain(train, sub_seed(102, "model"), window=window, width=200, alpha=a200, rounds=100)
print(f"pretrained in {time.perf_counter() - t0:.0f}s", flush=True)
late = set(range(1000, N, 1000))
for regime in ("switch", "stationary"):
    raw = _noisy(
        _clean("mackey_glass", 102, drift=regime, n=N), "mackey_glass", 102, "low", info["sd"]
    )
    sym = _stream(raw, grid).symbols
    clipped = int(((sym == 0) | (sym == 4095)).sum())
    s = (sym, grid, info["sd"] ** 2, sub_seed(102, "model"))
    arms = {
        "fixed-800": dict(width=800, alpha=a800),
        "T200-mutate": dict(width=200, alpha=a200, events=L.ct2_events(N), proposer="mutate"),
        "T200-mutate-w10k": dict(
            width=200, alpha=a200, events=L.ct2_events(N), proposer="mutate", replay_window=10000
        ),
        "pre200": dict(width=200, alpha=a200, init=bank),
        "pre200+late": dict(width=200, alpha=a200, init=bank, events=late, proposer="mutate"),
        "pre200+late-w10k": dict(
            width=200, alpha=a200, init=bank, events=late, proposer="mutate", replay_window=10000
        ),
    }
    for label, kw in arms.items():
        r = L.run(*s, window=window, **kw)
        r.pop("bank"), r.pop("stats")
        seg = r["segments"]
        thirds = [sum(seg[i : i + 10]) / 10 for i in (0, 10, 20)]
        tails = [sum(seg[i + 5 : i + 10]) / 5 for i in (0, 10, 20)]
        results[f"{regime}/{label}"] = {**r, "clipped": clipped}
        out.write_text(json.dumps(results, indent=1))
        print(
            f"{regime:10s} {label:18s} thirds="
            + " ".join(f"{v:.3f}" for v in thirds)
            + " tails="
            + " ".join(f"{v:.3f}" for v in tails)
            + f" {r['seconds']:.0f}s clipped={clipped}",
            flush=True,
        )
