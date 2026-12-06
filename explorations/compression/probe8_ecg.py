"""Exploratory probe 8: does the CT-1 picture survive on a real signal?

Unreviewed.  MIT-BIH Arrhythmia Database (PhysioNet, ODC-By), signal 0 of a
record: native 11-bit ADC integers at 360 Hz, scored losslessly with the
CT-1 blockwise scorer.  Window and ridge are chosen on the first 20000
samples of the same record (exploratory; not a held-out protocol).

Usage: python -u explorations/compression/probe8_ecg.py RECORD OUT.json [N]
"""

from __future__ import annotations

import bz2
import json
import lzma
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from probe7_frontier import score  # noqa: E402

from benchmarks.compression.baselines import AdaptiveCategorical  # noqa: E402
from benchmarks.compression.quantization import UniformQuantizer  # noqa: E402
from benchmarks.compression.turnover import BlockConfig, score_blocks  # noqa: E402

ROOT = Path(__file__).parents[2]


def read_212(path: Path) -> np.ndarray:
    b = np.fromfile(path, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    s0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s0[s0 >= 2048] -= 4096
    return s0


def main():
    record, out = sys.argv[1], Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
    torch.set_num_threads(3)
    adc = read_212(ROOT / f"data/physionet_mitdb/{record}.dat")[:n]
    assert adc.min() >= 0 and adc.max() <= 2047, (adc.min(), adc.max())
    sym = torch.from_numpy(adc.astype(np.int64))
    scale = 50.0  # nominal ADC units per model unit; abs features are scale-equivariant
    grid = UniformQuantizer(-1024 / scale, 1023 / scale, 11)
    assert abs(grid.delta - 1 / scale) < 1e-12
    results = json.loads(out.read_text()) if out.exists() else {}

    def save(label, bits, secs, **extra):
        seg = [float(p.mean()) for p in bits.split(5000)]
        results[label] = {
            "bps": float(bits.mean()),
            "last20k_bps": float(bits[-20000:].mean()),
            "segments_5000_bps": seg,
            "seconds": secs,
            **extra,
        }
        out.write_text(json.dumps(results, indent=1))
        print(
            f"{label:18s} all={bits.mean():.3f} last20k={bits[-20000:].mean():.3f} {secs:7.1f}s  "
            + " ".join(f"{s:.2f}" for s in seg[:: max(1, len(seg) // 10)]),
            flush=True,
        )

    raw16 = adc.astype("<i2")
    diff16 = np.diff(adc, prepend=adc[:1]).astype("<i2")
    for name, data in (("raw", raw16), ("diff", diff16)):
        for cname, fn in (
            ("xz9e", lambda d: lzma.compress(d, preset=9 | lzma.PRESET_EXTREME)),
            ("bz2", lambda d: bz2.compress(d, 9)),
        ):
            print(f"{cname}-{name}: {8 * len(fn(data.tobytes())) / n:.3f} bits/sample", flush=True)
    if "order0" not in results:
        t0 = time.perf_counter()
        bits = AdaptiveCategorical(grid, pseudocount=0.5).score_symbols(sym)
        save("order0", bits, time.perf_counter() - t0)

    head = sym[:20000]
    tune = {}
    for window in (8, 20, 32):
        for alpha in (1e-3, 1e-4, 1e-5, 1e-6):
            for method in ("ar", "fixed"):
                r = score_blocks(head, grid, BlockConfig(window, 200, alpha, 1.0, 7, method))
                tune[(method, window, alpha)] = float(r.scores.bits.mean())
    for method in ("ar", "fixed"):
        best = min((v, k) for k, v in tune.items() if k[0] == method)
        print(f"tune {method}: best {best}", flush=True)
    _, (_, ar_w, ar_a) = min((v, k) for k, v in tune.items() if k[0] == "ar")
    _, (_, window, alpha) = min((v, k) for k, v in tune.items() if k[0] == "fixed")

    if "ar" not in results:
        t0 = time.perf_counter()
        r = score_blocks(sym, grid, BlockConfig(ar_w, 200, ar_a, 1.0, 7, "ar"))
        save("ar", r.scores.bits, time.perf_counter() - t0, window=ar_w, alpha=ar_a)
    arms = [
        ("fixed-200", 200, 0, 0),
        ("fixed-800", 800, 0, 0),
        ("turn-200", 200, 200, 0),
        ("turn-200-early", 200, 200, 4000),
        ("turn-400", 400, 400, 0),
        ("fixed-1600", 1600, 0, 0),
        ("turn-800", 800, 800, 0),
    ]
    for label, width, cand, early in arms:
        if label in results:
            continue
        t0 = time.perf_counter()
        bits, turns, _ = score(
            sym, grid, window=window, width=width, alpha=alpha, var0=1.0, seed=7,
            cand=cand, early=early,
        )
        save(label, bits, time.perf_counter() - t0, window=window, alpha=alpha, turnovers=turns)


if __name__ == "__main__":
    main()
