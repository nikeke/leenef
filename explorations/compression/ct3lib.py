"""Exploratory scorer for the post-CT-2 probes (unreviewed).

A generalization of ``benchmarks.compression.turnover.score_blocks`` with an
explicit event schedule, alternative proposal distributions, one-shot
pruning from a wide bank and bank transfer.  With ``proposer="fresh"`` and
``ct2_events`` it follows the CT-2 scorer (same RNG streams); statistics of
the variance column are taken from the same replay pass, so results agree
with CT-2 up to floating-point rounding only.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from benchmarks.compression import ecg
from benchmarks.compression.quantization import UniformQuantizer
from benchmarks.compression.turnover import _mixed_bits, _rng, sub_seed
from benchmarks.compression.turnover_panel import _clean, _noisy, _stream
from leenef import NEFLayer, make_encoders
from leenef.selection import prune_from_stats
from leenef.solvers import solve_from_normal_equations

ROOT = Path(__file__).resolve().parents[2]
CT2 = {  # family: (window, T200 ridge, fixed-800 ridge, widest-bank ridge)
    "mackey_glass": (20, 1e-8, 1e-7, 1e-6),
    "lorenz": (8, 1e-7, 1e-7, 1e-6),
    "rossler": (20, 1e-7, 1e-7, 1e-5),
    "henon": (4, 1e-7, 1e-7, 1e-6),
    "ecg": (8, 1e-4, 1e-4, 1e-3),
}


def load(family: str, ident: int, n: int = 100_000):
    """Return (symbols, grid, initial variance, model seed)."""
    if family == "ecg":
        adc = ecg.read_record(ROOT / "data/physionet_mitdb", ident).adc[:n]
        return adc, ecg.GRID, 1.0, sub_seed(ident, "model")
    info = json.loads((ROOT / "results/compression/ct1/calibrations.json").read_bytes())
    info = info["grids"][family]
    grid = UniformQuantizer(**info["grid"])
    stream = _stream(_noisy(_clean(family, ident, n=n), family, ident, "low", info["sd"]), grid)
    return stream.symbols, grid, info["sd"] ** 2, sub_seed(ident, "model")


def ct2_events(n: int) -> set[int]:
    return set(range(200, 4001, 200)) | set(range(5000, n, 1000))


def doubling_events(n: int, first: int = 8000) -> set[int]:
    events = set(range(200, 4001, 200))
    while first < n:
        events.add(first)
        first *= 2
    return events


def propose(layer, kind, m, rd, rc, recent, *, coeff=None, rho=0.3):
    """Append ``m`` candidate units to ``layer``; ``recent`` supplies centers."""
    window = layer.d_in
    if kind == "fresh":
        layer.grow(make_encoders(m, window, rng=rd), centers=recent, rng=rc)
        return

    def offsets(enc):
        idx = torch.randint(len(recent), (len(enc),), generator=rc)
        return (recent[idx] * enc).sum(1)

    def fresh(k):
        enc = make_encoders(k, window, rng=rd).double()
        gain = 0.5 + 1.5 * torch.rand(k, generator=rc, dtype=torch.float64)
        return enc, -gain * offsets(enc), gain

    def shaped(k, power):
        pre = layer._gain * (recent @ layer.encoders.T) + layer.bias
        grad = (pre.sign() * (coeff.flatten() * layer._gain)) @ layer.encoders
        vals, vecs = torch.linalg.eigh(grad.T @ grad / len(recent))
        root = vecs * vals.clamp_min(0).pow(power / 2)
        enc = torch.randn(k, window, generator=rd, dtype=torch.float64) @ root.T
        enc = enc / enc.norm(dim=1, keepdim=True)
        gain = 0.5 + 1.5 * torch.rand(k, generator=rc, dtype=torch.float64)
        return enc, -gain * offsets(enc), gain

    def mutate(k):
        parent = torch.randint(layer.n_neurons, (k,), generator=rd)
        enc = layer.encoders[parent] + rho * make_encoders(k, window, rng=rd).double()
        enc = enc / enc.norm(dim=1, keepdim=True)
        gain = layer._gain[parent].clone()
        old = -layer.bias[parent] / gain
        return enc, -gain * (old + rho * (offsets(enc) - old)), gain

    if kind == "mutate":
        parts = [mutate(m)]
    elif kind == "mix":
        parts = [fresh(m // 2), mutate(m - m // 2)]
    elif kind == "agop":
        parts = [shaped(m, 1.0)]
    elif kind == "agop-half":
        parts = [shaped(m, 0.5)]
    elif kind == "agop-mix":
        parts = [fresh(m // 2), shaped(m - m // 2, 1.0)]
    else:
        raise ValueError(kind)
    enc, bias, gain = (torch.cat(t) for t in zip(*parts, strict=True))
    layer.grow(enc, bias=bias, gain=gain)


@torch.no_grad()
def pretrain(
    streams,
    seed,
    *,
    window,
    width,
    alpha,
    rounds,
    proposer="mutate",
    n_cand=None,
    rho=0.3,
    chunk=32768,
):
    """Offline selection on pooled training streams; returns the bank."""
    xs, ys = [], []
    for symbols, grid, _, _ in streams:
        rec = grid.reconstruct(symbols)
        xs.append(rec[:-1].unfold(0, window, 1))
        ys.append(rec[window:])
    x, y = torch.cat(xs), torch.cat(ys)
    pick = _rng(seed, "pretrain:rows")
    layer = NEFLayer(
        window,
        width,
        1,
        gain=(0.5, 2.0),
        rng=_rng(seed, "pretrain:bank"),
        centers=x[torch.randint(len(x), (1000,), generator=pick)],
    ).double()
    m = width if n_cand is None else n_cand
    for turn in range(1, rounds + 1):
        recent = x[torch.randint(len(x), (1000,), generator=pick)]
        propose(
            layer,
            proposer,
            m,
            _rng(seed, f"pretrain:directions:{turn}"),
            _rng(seed, f"pretrain:centers_gains:{turn}"),
            recent,
            rho=rho,
        )
        n = layer.n_neurons
        g, c = x.new_zeros(n, n), x.new_zeros(n, 1)
        for lo in range(0, len(x), chunk):
            feats = layer.encode(x[lo : lo + chunk])
            g.addmm_(feats.T, feats)
            c.addmm_(feats.T, y[lo : lo + chunk, None])
        keep = prune_from_stats(
            g, c, width, alpha=(alpha, "trace"), method="downdate", drop_fraction=0.1
        )
        layer.prune(keep)
    return layer.encoders.detach().clone(), layer.bias.detach().clone(), layer._gain.clone()


@torch.no_grad()
def run(
    symbols,
    grid,
    v0,
    seed,
    *,
    window,
    width,
    alpha,
    events=(),
    proposer="fresh",
    n_cand=None,
    start_width=None,
    prune_at=None,
    alpha_wide=None,
    init=None,
    replay_window=None,
    prior=None,
    prior_rows=0,
    rho=0.3,
    valpha=1e-3,
    warmup=500,
    block=100,
    chunk=32768,
):
    started = time.perf_counter()
    events = set(events)
    rec = grid.reconstruct(symbols)
    x = rec[:-1].unfold(0, window, 1)
    y = rec[window:]
    bits = torch.full((len(symbols),), grid.n_bits, dtype=torch.float64)
    layer = NEFLayer(
        window, 3200, 1, gain=(0.5, 2.0), rng=_rng(seed, "initial_bank"), centers=x[:warmup]
    ).double()
    layer.prune(torch.arange(start_width or width))
    if init is not None:
        enc, bias, gain = (t.clone() for t in init)
        layer._resize_neurons(enc, bias, gain, enc.new_zeros((len(bias), 1)))
    wide = start_width is not None
    log_err = y.new_empty(len(y))
    floor = grid.delta**2 / 12
    lo_clip, hi_clip = math.log(floor) - 3, math.log(v0) + 6
    state = v0
    n_events = replay_rows = 0

    def replay(first, stop):
        feats = layer.encode(x[first : min(first + chunk, stop)])
        n = feats.shape[1]
        g, c, cv = feats.new_zeros(n, n), feats.new_zeros(n, 1), feats.new_zeros(n, 1)
        for lo in range(first, stop, chunk):
            hi = min(lo + chunk, stop)
            if lo > first:
                feats = layer.encode(x[lo:hi])
            g.addmm_(feats.T, feats)
            c.addmm_(feats.T, y[lo:hi, None])
            vlo = max(lo, warmup)
            if vlo < hi:
                cv.addmm_(feats[vlo - lo :].T, log_err[vlo:hi, None])
        gv = g.clone()
        if first < warmup:
            head = layer.encode(x[first:warmup])
            gv.addmm_(head.T, head, alpha=-1.0)
        return g, c, gv, cv

    gram, cross, _, _ = replay(0, warmup)
    gv = cv = None
    if prior is not None:
        scale = prior_rows / prior["rows"]
        gram.add_(prior["gram"], alpha=scale)
        cross.add_(prior["cross"], alpha=scale)
        gv, cv = prior["gv"] * scale, prior["cv"] * scale
    for start in range(warmup, len(x), block):
        stop = min(start + block, len(x))
        ridge = alpha_wide if wide else alpha
        coeff = solve_from_normal_equations(gram, cross, alpha=(ridge, "trace"))
        feats = layer.encode(x[start:stop])
        predict = (feats @ coeff).flatten()
        target = y[start:stop]
        errors = (target - predict).square()
        scales = []
        if gv is not None:
            log_coeff = solve_from_normal_equations(gv, cv, alpha=(valpha, "trace"))
            shapes = (feats @ log_coeff).flatten().clamp(lo_clip, hi_clip).exp()
        else:
            shapes = torch.ones_like(errors)
        for e2, shape in zip(errors.tolist(), shapes.tolist(), strict=True):
            scales.append(max(state * shape, floor))
            state = 0.99 * state + 0.01 * (e2 / shape)
        var = errors.new_tensor(scales)
        tok = slice(window + start, window + stop)
        bits[tok] = _mixed_bits(grid, symbols[tok], predict, var)
        if stop == len(x):
            break
        log_err[start:stop] = (errors + floor).log()
        scored = stop - warmup
        if scored in events and not wide:
            n_events += 1
            propose(
                layer,
                proposer,
                width if n_cand is None else n_cand,
                _rng(seed, f"directions:{n_events}"),
                _rng(seed, f"centers_gains:{n_events}"),
                x[max(0, stop - 1000) : stop],
                coeff=coeff,
                rho=rho,
            )
            first = 0 if replay_window is None else max(0, stop - replay_window)
            gram, cross, gv, cv = replay(first, stop)
            replay_rows += stop - first
            keep = prune_from_stats(
                gram, cross, width, alpha=(alpha, "trace"), method="downdate", drop_fraction=0.1
            )
            layer.prune(keep)
            sl = (keep[:, None], keep)
            gram, cross, gv, cv = gram[sl], cross[keep], gv[sl], cv[keep]
            continue
        gram.addmm_(feats.T, feats)
        cross.addmm_(feats.T, target[:, None])
        if gv is None:
            gv, cv = feats.T @ feats, feats.T @ log_err[start:stop, None]
        else:
            gv.addmm_(feats.T, feats)
            cv.addmm_(feats.T, log_err[start:stop, None])
        if wide and scored == prune_at:
            keep = prune_from_stats(
                gram,
                cross,
                width,
                alpha=(alpha_wide, "trace"),
                method="downdate",
                drop_fraction=0.1,
            )
            layer.prune(keep)
            sl = (keep[:, None], keep)
            gram, cross, gv, cv = gram[sl], cross[keep], gv[sl], cv[keep]
            wide = False

    prefix = window + warmup
    return {
        "bps": float(bits.mean()),
        "after20k": float(bits[prefix + 20000 :].mean()) if len(bits) > prefix + 20000 else None,
        "last25k": float(bits[-25000:].mean()),
        "first5k": float(bits[:5000].mean()),
        "segments": [float(s.mean()) for s in bits.split(5000)],
        "seconds": time.perf_counter() - started,
        "events": n_events,
        "replay_rows": replay_rows,
        "bank": (
            layer.encoders.detach().clone(),
            layer.bias.detach().clone(),
            layer._gain.clone(),
        ),
        "stats": {"gram": gram, "cross": cross, "gv": gv, "cv": cv, "rows": len(x)},
    }


def backprop_bank(
    streams, seed, *, window, width, alpha, epochs=40, batch=512, lr=1e-3, resolve=200
):
    """Hidden layer of a one-hidden-layer abs network trained by Adam on pooled streams.

    Starts from a random NEF bank with a ridge readout; the readout is
    re-solved exactly every ``resolve`` steps (hybrid training).  Returns
    the hidden layer in bank form (encoders, bias, gain).
    """
    xs, ys = [], []
    for symbols, grid, _, _ in streams:
        rec = grid.reconstruct(symbols)
        xs.append(rec[:-1].unfold(0, window, 1))
        ys.append(rec[window:])
    x, y = torch.cat(xs), torch.cat(ys)
    rng = _rng(seed, "backprop")
    layer = NEFLayer(
        window,
        width,
        1,
        gain=(0.5, 2.0),
        rng=_rng(seed, "backprop:bank"),
        centers=x[torch.randint(len(x), (1000,), generator=rng)],
    ).double()
    weight = (layer._gain[:, None] * layer.encoders).detach().clone().requires_grad_(True)
    bias = layer.bias.detach().clone().requires_grad_(True)
    scale = float(y.var())

    def readout():
        with torch.no_grad():
            idx = torch.randint(len(x), (20000,), generator=rng)
            feats = (x[idx] @ weight.T + bias).abs()
            return solve_from_normal_equations(
                feats.T @ feats, feats.T @ y[idx, None], alpha=(alpha, "trace")
            )

    dec = readout().requires_grad_(True)
    opt = torch.optim.Adam([weight, bias, dec], lr=lr)
    steps = epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    step = 0
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=rng)
        for lo in range(0, len(x) - batch + 1, batch):
            idx = perm[lo : lo + batch]
            pred = ((x[idx] @ weight.T + bias).abs() @ dec).flatten()
            loss = (pred - y[idx]).square().mean() / scale
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % resolve == 0:
                with torch.no_grad():
                    dec.copy_(readout())
                losses.append(float(loss))
    gain = weight.detach().norm(dim=1)
    return (weight.detach() / gain[:, None]), bias.detach().clone(), gain, losses
