"""OFF-PROTOCOL real-data pilot: two-population stacking and function-space feedback (E-tp).

Seed 777 only; NOT gate evidence.  The test set is never touched: the 10000 validation
rows of the G2 split are halved into val-A (every selection and acceptance decision) and
val-B (reporting only).

Run from the repository root:
    PYTHONPATH=$PWD/src:$PWD python -u results/ml_gate/pilots/2026-12-12_e_real/pilot.py \
        [--datasets ...] [--families ...] [--n1 2000] [--n2 2000] [--singles 2000 4000 8000]
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.ml_gate.coupled import ALPHAS
from benchmarks.ml_gate.real_data import Cell, load_data
from benchmarks.ml_gate.tasks import DTYPE, subrng
from leenef.encoders import receptive_field
from leenef.solvers import inverse_from_normal_equations

SEED, STEPS, MU_GRID = 777, 3, (0.1, 1.0, 10.0)
SHAPES = {"mnist": (28, 28), "fashion_mnist": (28, 28), "cifar10": (32, 32)}
HERE = Path(__file__).parent


def directions(family, n, d, dataset, tag):
    rng = subrng(SEED, "directions", tag, n, d)
    if family == "rf":
        return receptive_field(n, d, patch_size=5, image_shape=SHAPES[dataset], rng=rng).to(DTYPE)
    return torch.nn.functional.normalize(torch.randn((n, d), dtype=DTYPE, generator=rng), eps=0)


def gains_centers(n, n_fit, tag):
    g = torch.rand(n, dtype=DTYPE, generator=subrng(SEED, "gains", tag, n)) * 1.5 + 0.5
    c = torch.rand(n, dtype=DTYPE, generator=subrng(SEED, "centers", tag, n))
    return g, (c * n_fit).long()


def acc(pred, y):
    return (pred.argmax(1) == y.argmax(1)).double().mean().item()


class Population:
    """Fixed abs population on x, optionally with a block for a represented variable z."""

    def __init__(self, family, n, xs, dataset, tag, k=0):
        d = xs[0].shape[1]
        v = directions(family, n, d, dataset, tag)
        self.proj = [x @ v.T for x in xs]  # cached x-part projections: fit, val-A, val-B
        self.g, self.idx = gains_centers(n, len(xs[0]), tag)
        self.cols = torch.arange(n)
        self.nx = v.square().sum(1)
        self.qx = self.proj[0].var(dim=0, correction=0)
        if k:
            rng = subrng(SEED, "z_directions", tag, n, k)
            self.vz = torch.nn.functional.normalize(
                torch.randn((n, k), dtype=DTYPE, generator=rng), eps=0
            )

    def _scale(self, z_fit):
        """Block scale s with equal realized pre-activation energy of the x and z blocks."""
        qz = (z_fit @ self.vz.T).var(dim=0, correction=0)

        def ratio(log_s):
            s = math.exp(log_s)
            norm = self.nx + s
            return ((s * qz / norm).mean() / (self.qx / norm).mean()).item()

        lo, hi = -40.0, 40.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ratio(mid) < 1.0 else (lo, mid)
        return math.exp((lo + hi) / 2)

    def activities(self, zs=None):
        """Return activities and pre-activation signs for the three splits (+ z weights)."""
        if zs is None:
            scale, wz = self.g, None
            pres = [p * scale for p in self.proj]
        else:
            s = self._scale(zs[0])
            scale = self.g / (self.nx + s).sqrt()
            wz = self.vz * (scale * math.sqrt(s))[:, None]
            pres = [p * scale + z @ wz.T for p, z in zip(self.proj, zs, strict=True)]
        hinge = pres[0][self.idx, self.cols]
        pres = [p - hinge for p in pres]
        return [p.abs() for p in pres], pres[0].sign(), wz


def ridge(A, T, val_A, val_y):
    """Trace-policy ridge with alpha by val-A MSE.  Returns decoders, inverse, alpha."""
    gram, cross = A.T @ A, A.T @ T
    best = None
    for a in ALPHAS:
        P = inverse_from_normal_equations(gram, alpha=(a, "trace"))
        D = P @ cross
        mse = (val_A @ D - val_y).square().mean().item()
        if best is None or mse < best[0]:
            best = (mse, D, P, a)
    return best


def leverage(A, P):
    return ((A @ P) * A).sum(dim=1, keepdim=True)


def loo(A, D, P, T):
    lev = leverage(A, P)
    return (A @ D - lev * T) / (1 - lev).clamp_min(1e-6)


def report(arm, step, mse_a, pred_a, pred_b, ys, extra=None):
    row = {
        "arm": arm,
        "step": step,
        "valA_mse": round(mse_a, 6),
        "valA_acc": round(100 * acc(pred_a, ys[1]), 2),
        "valB_acc": round(100 * acc(pred_b, ys[2]), 2),
        "valB_mse": round((pred_b - ys[2]).square().mean().item(), 6),
        **(extra or {}),
    }
    print(json.dumps(row), flush=True)
    return row


def single(family, n, xs, ys, dataset):
    start = perf_counter()
    pop = Population(family, n, xs, dataset, "single")
    A, _, _ = pop.activities()
    mse, D, _, alpha = ridge(A[0], ys[0], A[1], ys[1])
    extra = {"alpha": alpha, "seconds": round(perf_counter() - start, 1)}
    return report(f"S-{n}", 0, mse, A[1] @ D, A[2] @ D, ys, extra)


def stack(family, n1, n2, xs, ys, dataset):
    rows, start = [], perf_counter()
    arm = f"E-tp-{n1}+{n2}"
    k = ys[0].shape[1]
    p1 = Population(family, n1, xs, dataset, "pop1")
    A1, _, _ = p1.activities()
    mse1, Dz, P1, alpha1 = ridge(A1[0], ys[0], A1[1], ys[1])
    rows.append(report(f"pop1-{n1}", 0, mse1, A1[1] @ Dz, A1[2] @ Dz, ys, {"alpha": alpha1}))
    lev1 = leverage(A1[0], P1)
    p2 = Population(family, n2, xs, dataset, "pop2", k=k)

    def forward(target):
        D = P1 @ (A1[0].T @ target)
        z_fit = (A1[0] @ D - lev1 * target) / (1 - lev1).clamp_min(1e-6)
        zs = [z_fit, A1[1] @ D, A1[2] @ D]
        A2, sign, wz = p2.activities(zs)
        mse, D2, P2, alpha2 = ridge(A2[0], ys[0], A2[1], ys[1])
        return {"mse": mse, "A2": A2, "sign": sign, "wz": wz, "D2": D2, "P2": P2, "alpha2": alpha2}

    def emit(state, step, extra):
        A2, D2 = state["A2"], state["D2"]
        extra = {"alpha2": state["alpha2"], "seconds": round(perf_counter() - start, 1), **extra}
        return report(arm, step, state["mse"], A2[1] @ D2, A2[2] @ D2, ys, extra)

    target = ys[0].clone()
    cur = forward(target)
    rows.append(emit(cur, 0, {"accepted": True}))
    for step in range(1, STEPS + 1):
        A2, D2 = cur["A2"][0], cur["D2"]
        resid = (ys[0] - A2 @ D2) / (1 - leverage(A2, cur["P2"])).clamp_min(1e-6)
        m = D2.shape[1]
        kernel = (D2[:, :, None] * cur["wz"][:, None, :]).reshape(len(D2), m * k)
        J = (cur["sign"] @ kernel).reshape(-1, m, k)  # per-row d yhat / d z
        JJt = J @ J.transpose(1, 2)
        scale = JJt.diagonal(dim1=1, dim2=2).sum(1).mean().item() / m
        cands = []
        for c in MU_GRID:
            # Per-row damped pseudo-inverse of the sensitivity; unrelated to the ridge policy.
            damped = JJt + c * scale * torch.eye(m, dtype=DTYPE)
            delta = (J.transpose(1, 2) @ torch.linalg.solve(damped, resid[:, :, None]))[:, :, 0]
            cands.append((c, target + delta, forward(target + delta)))
        best = min(cands, key=lambda t: t[2]["mse"])
        accepted = best[2]["mse"] < cur["mse"]
        extra = {
            "mu": best[0],
            "accepted": accepted,
            "cand_valA_mse": [round(t[2]["mse"], 6) for t in cands],
            "mean_J2": round(scale, 6),
        }
        rows.append(emit(best[2], step, extra))
        if not accepted:
            break
        target, cur = best[1], best[2]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["fashion_mnist", "cifar10", "mnist"])
    ap.add_argument("--families", nargs="+", default=["hypersphere", "rf"])
    ap.add_argument("--n1", type=int, default=2000)
    ap.add_argument("--n2", type=int, default=2000)
    ap.add_argument("--singles", type=int, nargs="*", default=[2000, 4000, 8000])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="pilot.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = HERE / args.out
    result = json.loads(out.read_text()) if out.exists() else {}
    for dataset in args.datasets:
        data = load_data(Cell(dataset, SEED, ()))
        xs = [data.fit.x, data.val.x[:5000], data.val.x[5000:]]
        ys = [data.fit.y, data.val.y[:5000], data.val.y[5000:]]
        for family in args.families:
            key = f"{dataset}/{family}"
            print(f"## {key} (seed {SEED}, off-protocol, validation only)", flush=True)
            rows = [single(family, n, xs, ys, dataset) for n in args.singles]
            rows += stack(family, args.n1, args.n2, xs, ys, dataset)
            result.setdefault(key, []).extend(rows)
            out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
