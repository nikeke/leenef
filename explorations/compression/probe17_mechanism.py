"""Exploratory probe 17 (unreviewed): what turnover needs, on non-evaluation streams.

Usage: probe17_mechanism.py FAMILY

Streams: calibration seeds 100-102 (ECG: records 100, 112, 208) at 100000
symbols; the first is the donor of the transferred bank.  Arms at 200 units
with CT-2's window and ridge: event schedules, proposal distributions,
one-shot pruning from the 3200 bank, and transfer of a donor bank.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import ct3lib as L  # noqa: E402

torch.set_num_threads(2)
family = sys.argv[1]
N = 100_000
idents = (100, 112, 208) if family == "ecg" else (100, 101, 102)
window, a200, a800, awide = L.CT2[family]
out = Path(__file__).parent / "results" / f"probe17_{family}.json"
results: dict = {}


def go(label, ident, stream, **kw):
    r = L.run(*stream, window=window, **kw)
    bank = r.pop("bank")
    r.pop("stats")
    results[f"{ident}/{label}"] = r
    out.write_text(json.dumps(results, indent=1))
    print(
        f"{family} {ident} {label:16s} all={r['bps']:.4f} after20k={r['after20k']:.4f} "
        f"last25k={r['last25k']:.4f} {r['seconds']:.0f}s ev={r['events']}",
        flush=True,
    )
    return bank


t200 = dict(width=200, alpha=a200)
donor = go("T200", idents[0], L.load(family, idents[0], N), events=L.ct2_events(N), **t200)
for ident in idents[1:]:
    s = L.load(family, ident, N)
    go("fixed-200", ident, s, **t200)
    go("fixed-800", ident, s, width=800, alpha=a800)
    go("T200", ident, s, events=L.ct2_events(N), **t200)
    go("T200-freeze", ident, s, events={e for e in L.ct2_events(N) if e <= 20000}, **t200)
    go("T200-dbl", ident, s, events=L.doubling_events(N), **t200)
    go("xfer-frozen", ident, s, init=donor, **t200)
    go("xfer-dbl", ident, s, init=donor, events=L.doubling_events(N), **t200)
    for kind in ("mutate", "mix", "agop", "agop-half", "agop-mix"):
        go(f"T200-{kind}", ident, s, events=L.ct2_events(N), proposer=kind, **t200)
    go("prune3200@4k", ident, s, start_width=3200, prune_at=4000, alpha_wide=awide, **t200)
    go("prune3200@20k", ident, s, start_width=3200, prune_at=20000, alpha_wide=awide, **t200)
