"""OFF-PROTOCOL pilot of the G3 draft rule (Idea E).  Seed 777 only; not gate evidence.

Run from the repository root:
    PYTHONPATH=$PWD/src:$PWD python -u results/ml_gate/pilots/2026-12-12_e_feedback/pilot.py
"""

import json
import sys
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.ml_gate.coupled import (
    ALPHAS,
    covariance,
    encoders,
    fit_layer,
    initial_block_metric,
    loo_prediction,
    pearson,
    r2,
    shared_features,
)
from benchmarks.ml_gate.tasks import DTYPE, TASK_TABLE, make_data
from leenef.solvers import inverse_from_normal_equations

SEED, N, N2, STEPS = 777, 4000, 1000, 5
MU_GRID = (1e-2, 1e-1, 1.0, 1e1, 1e2)
torch.set_num_threads(6)
OUT = Path(__file__).with_name("pilot.json")


def load(task):
    base = "t2b_sin" if task == "t2c_even" else task
    data = make_data(TASK_TABLE[base], N, SEED)
    sp = [data.train, data.val, data.test]
    x, h = [s.x for s in sp], [s.h for s in sp]
    y = [s.y for s in sp]
    if task == "t2c_even":  # pilot-only even link on the standardized h
        clean = [(1.5 * v).cos() for v in h]
        mean, std = clean[2].mean(), clean[2].std()
        rng = torch.Generator().manual_seed(SEED + 1)
        y = [(c - mean) / std for c in clean]
        for i in (0, 1):
            y[i] = y[i] + 0.1 * torch.randn(y[i].shape, dtype=DTYPE, generator=rng)
    return x, y, h


class Pop1:
    def __init__(self, x, n1):
        v, g, c = shared_features(SEED, 0, n1, x[0].shape[1])
        self.vgc = (v, g, c)
        self.x = x

    def fit(self, target_tr, target_val):
        v, g, c = self.vgc
        lf = fit_layer(self.x[0], target_tr, self.x[1], target_val, v, g, c, ALPHAS, loo=True)
        self.lf = lf
        fit = lf.output
        self.A = [fit.preact(u).abs_() for u in self.x]
        self.gram, self.alpha, self.D = lf.gram, fit.alpha, fit.D
        self.P = inverse_from_normal_equations(self.gram, alpha=(fit.alpha, "trace"))
        z = [loo_prediction(self.A[0], fit.D, self.P, target_tr), lf.validation, self.A[2] @ fit.D]
        return z


def fit_pop2(x, z, y):
    d = x[0].shape[1]
    u = [torch.cat((a, b), dim=1) for a, b in zip(x, z, strict=True)]
    v, g, c = shared_features(SEED, 1, N2, d + z[0].shape[1])
    M = initial_block_metric(
        v, torch.eye(d, dtype=DTYPE), covariance(x[0]), covariance(z[0]), 1.0
    )
    lf = fit_layer(u[0], y[0], u[1], y[1], encoders(v, M), g, c, ALPHAS, loo=True)
    fit = lf.output
    return {
        "lf": lf,
        "u": u,
        "mse": (lf.validation - y[1]).square().mean().item(),
        "val": r2(lf.validation, y[1]),
        "test": r2(fit.predict(u[2]), y[2]),
        "alpha": fit.alpha,
    }


def feedback_signals(p2, y, d, loo=True):
    fit, u = p2["lf"].output, p2["u"][0]
    pre = fit.preact(u)
    A2 = pre.abs()
    resid = y[0] - A2 @ fit.D
    if loo:
        P2 = inverse_from_normal_equations(p2["lf"].gram, alpha=(fit.alpha, "trace"))
        lev = ((A2 @ P2) * A2).sum(dim=1, keepdim=True)
        resid = resid / (1 - lev).clamp_min(1e-6)
    J = (pre.sign() * fit.W[:, d]) @ fit.D  # N x 1
    return resid, J


def record(tag, step, p2, z, h, extra=None):
    row = {
        "arm": tag,
        "step": step,
        "val_r2": round(p2["val"], 4),
        "test_r2": round(p2["test"], 4),
        "alpha2": p2["alpha"],
        "corr_z_h_test": round(pearson(z[2], h[2]), 4),
        **(extra or {}),
    }
    print(json.dumps(row), flush=True)
    return row


def run_e(tag, x, y, h, n1, mode):
    """mode: gn (exact step, LOO), in (exact step, in-sample), tp (function-space)."""
    rows = []
    d = x[0].shape[1]
    p1 = Pop1(x, n1)
    z = p1.fit(y[0], y[1])
    target = y[0].clone()
    cur = fit_pop2(x, z, y)
    rows.append(record(tag, 0, cur, z, h, {"alpha1": p1.alpha, "accepted": True}))
    A_tr, A_val, A_te = p1.A
    for step in range(1, STEPS + 1):
        r, J = feedback_signals(cur, y, d, loo=mode != "in")
        cands = []
        if mode == "tp":
            cross0 = A_tr.T
            for c in MU_GRID:
                t_new = target + J * r / (J.square() + c * J.square().mean())
                D = p1.P @ (cross0 @ t_new)
                z_new = [loo_prediction(A_tr, D, p1.P, t_new), A_val @ D, A_te @ D]
                cands.append((c, z_new, t_new, fit_pop2(x, z_new, y)))
        else:
            B = J * A_tr
            G, cvec = B.T @ B, B.T @ r
            for a in ALPHAS:
                PB = inverse_from_normal_equations(G, alpha=(a, "trace"))
                dD = PB @ cvec
                if mode == "gn":
                    q = ((A_tr @ PB) * A_tr).sum(dim=1, keepdim=True)
                    dz = (A_tr @ dD - J * q * r) / (1 - J.square() * q).clamp_min(1e-6)
                else:
                    dz = A_tr @ dD
                z_new = [z[0] + dz, z[1] + A_val @ dD, z[2] + A_te @ dD]
                cands.append((a, z_new, None, fit_pop2(x, z_new, y)))
        best = min(cands, key=lambda t: t[3]["mse"])
        accepted = best[3]["mse"] < cur["mse"]
        extra = {
            "step_param": best[0],
            "accepted": accepted,
            "cand_val_r2": [round(t[3]["val"], 4) for t in cands],
            "mean_J2": round(J.square().mean().item(), 5),
            "resid_var": round(r.var().item(), 5),
        }
        rows.append(record(tag, step, best[3], best[1], h, extra))
        if not accepted:
            break
        cur, z = best[3], best[1]
        if mode == "tp":
            target = best[2]
    return rows


def run_task(task):
    x, y, h = load(task)
    rows = []
    for n in (1000, 4000, 8000):
        v, g, c = shared_features(SEED, 0, n, x[0].shape[1])
        lf = fit_layer(x[0], y[0], x[1], y[1], v, g, c, ALPHAS)
        row = {
            "arm": f"S-{n}",
            "val_r2": round(r2(lf.validation, y[1]), 4),
            "test_r2": round(r2(lf.output.predict(x[2]), y[2]), 4),
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    rows.append(record("B-oracle", 0, fit_pop2(x, h, y), h, h))
    for n1 in (1000, 4000):
        zh = Pop1(x, n1).fit(h[0], h[1])
        rows.append(record(f"R-oracle-{n1}", 0, fit_pop2(x, zh, y), zh, h))
    for tag, n1, mode in (
        ("E-1000", 1000, "gn"),
        ("E-4000", 4000, "gn"),
        ("E-in-4000", 4000, "in"),
        ("E-tp-4000", 4000, "tp"),
    ):
        start = perf_counter()
        rows += run_e(tag, x, y, h, n1, mode)
        print(f"# {task} {tag}: {perf_counter() - start:.1f}s", flush=True)
    return rows


if __name__ == "__main__":
    tasks = sys.argv[1:] or ["t2b_sin", "t2a_cubic", "t2c_even"]
    result = json.loads(OUT.read_text()) if OUT.exists() else {}
    for task in tasks:
        print(f"## {task} (seed {SEED}, N={N}, off-protocol)", flush=True)
        result[task] = run_task(task)
        OUT.write_text(json.dumps(result, indent=1))
