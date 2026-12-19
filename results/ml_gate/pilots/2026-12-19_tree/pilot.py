"""Exploratory Idea F depth diagnostic (5d317f0); run from the repository root."""

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from benchmarks.ml_gate.coupled import ALPHAS, fit_layer, r2, shared_features
from benchmarks.ml_gate.tasks import DTYPE, subrng
from leenef.solvers import solve_regularized_normal_equations

TREE_ALPHA = (1e-5, "trace")
TRAIN_SIZES = (1000, 4000, 16000, 64000)


def affine(x):
    return torch.cat((torch.ones_like(x[..., :1]), x), dim=-1)


def noiseless(leaf):
    states = [leaf]
    while states[-1].shape[1] > 2:
        left, right = states[-1][:, ::2], states[-1][:, 1::2]
        states.append((left + right + left * right) / math.sqrt(3))
    return (*states, states[-1].prod(dim=1, keepdim=True))


def sha256(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def make_data(seed, leaves, n_train, n_val, n_test):
    direction = torch.randn((leaves, 3), dtype=DTYPE, generator=subrng(seed, "task", leaves))
    direction = 0.6 * torch.nn.functional.normalize(direction, dim=1)
    loading = torch.cat(
        (torch.full_like(direction[:, :1], 0.8), direction, torch.zeros_like(direction[:, :1])),
        dim=1,
    )
    splits = []
    for name, size in (("train", n_train), ("val", n_val), ("test", n_test)):
        x = torch.randn((size, leaves, 5), dtype=DTYPE, generator=subrng(seed, name, leaves))
        states = noiseless((x * loading).sum(dim=-1))
        y = states[-1][:, 0]
        if name != "test":
            noise = torch.randn(size, dtype=DTYPE, generator=subrng(seed, name + "_noise", leaves))
            y = y + 0.1 * noise
        splits.append((x, y))
    return *splits, states, sha256(loading)


@dataclass(frozen=True)
class Moments:
    count: int
    gram: Tensor
    h: tuple[Tensor, ...]
    t: tuple[Tensor, ...]

    def __add__(self, other):
        def merge(left, right):
            return tuple(a + b for a, b in zip(left, right, strict=True))

        return Moments(
            self.count + other.count,
            self.gram + other.gram,
            merge(self.h, other.h),
            merge(self.t, other.t),
        )

    @property
    def size(self):
        return 1 + sum(x.numel() for x in (self.gram, *self.h, *self.t))


def moments(x, y, *, context_coord=0, fixed_leaves=None):
    n, leaves, _ = x.shape
    u = [x[..., 0]]
    while u[-1].shape[1] > 2:
        u.append((u[-1][:, ::2] + u[-1][:, 1::2]) / math.sqrt(2))
    a = [affine(x).transpose(0, 1)]
    a.extend(affine(v[..., None]).transpose(0, 1) for v in u[1:])
    opposite = x[..., context_coord].reshape(n, 2, -1).sum(dim=2).flip(dims=(1,))
    opposite = opposite / math.sqrt(leaves // 2)
    weighted = [
        (opposite.repeat_interleave(v.shape[1] // 2, dim=1) * y[:, None]).T.unsqueeze(-1)
        for v in u
    ]
    h = []
    for i, (probe, target) in enumerate(zip(a, weighted, strict=True)):
        if i == 0 and fixed_leaves is not None:
            gram, leaf_h = fixed_leaves
            h.append(leaf_h)
        else:
            h.append(torch.cat((probe.sum(dim=1).unsqueeze(-1), probe.mT @ target), dim=-1))
            if i == 0:
                gram = probe.mT @ probe
    t = tuple(
        probe[::2].mT @ (probe[1::2] * target)
        for probe, target in zip(a, [*weighted[1:], y[None, :, None]], strict=True)
    )
    return Moments(n, gram, tuple(h), t)


def fit_tree(m, *, fixed_leaf_decoders=None):
    h = tuple(v / m.count for v in m.h)
    leaf = fixed_leaf_decoders
    if leaf is None:
        leaf = solve_regularized_normal_equations(
            m.gram / m.count, h[0][..., 1:], alpha=TREE_ALPHA
        ).squeeze(-1)
    maps = []
    for children, t in zip(h, m.t, strict=True):
        hl, hr = children[::2], children[1::2]
        left = solve_regularized_normal_equations(
            hl.mT @ hl, hl.mT @ (t / m.count), alpha=TREE_ALPHA
        )
        maps.append(
            solve_regularized_normal_equations(hr.mT @ hr, hr.mT @ left.mT, alpha=TREE_ALPHA).mT
        )
    return leaf, *maps


def predict_tree(fit, x):
    leaf, *maps = fit
    states = [torch.einsum("nbp,bp->nb", affine(x), leaf)]
    for w in maps:
        a = affine(states[-1][..., None])
        states.append(torch.einsum("nbi,bij,nbj->nb", a[:, ::2], w, a[:, 1::2]))
    return states


def shard_check(joint, fit, pred, x, y, xt):
    n = len(x)
    sizes = (n // 5, n // 3, n - n // 5 - n // 3)
    m0, m1, m2 = (moments(a, b) for a, b in zip(x.split(sizes), y.split(sizes), strict=True))
    merged = m0 + m1 + m2
    assert merged.count == joint.count == n
    merged_fit = fit_tree(merged)

    def errors(a, b):
        out = []
        for lhs, rhs in zip(a, b, strict=True):
            assert lhs.dtype == rhs.dtype == torch.float64
            torch.testing.assert_close(lhs, rhs, atol=1e-8, rtol=1e-9)
            out.append((lhs - rhs).abs().max().item())
        return out

    return {
        "sizes": sizes,
        "gram_max_abs_error": errors((joint.gram,), (merged.gram,))[0],
        "h_max_abs_error_by_height": errors(joint.h, merged.h),
        "t_max_abs_error_by_height_from_one": errors(joint.t, merged.t),
        "fit_max_abs_error_by_height": errors(fit, merged_fit),
        "prediction_max_abs_error_by_height": errors(pred, predict_tree(merged_fit, xt)),
    }


def tree_scores(pred, truth, storage):
    recovery = []
    for z, h in zip(pred, truth, strict=True):
        zc, hc = z - z.mean(dim=0), h - h.mean(dim=0)
        norm = zc.norm(dim=0) * hc.norm(dim=0)
        corr = (zc * hc).sum(dim=0).abs() / norm
        recovery.append(corr.mean().item() if bool((norm > 0).all()) else None)
    return {
        "test_r2": r2(pred[-1], truth[-1]),
        "mean_abs_pearson_by_height": recovery,
        "dense_moment_scalars": storage,
    }


def products(z):
    a = affine(z[..., None])
    while a.shape[1] > 1:
        a = (a[:, ::2, :, None] * a[:, 1::2, None, :]).flatten(2)
    return a[:, 0]


def interactions(x, subset=None):
    left, right = x.flatten(1).chunk(2, dim=1)
    if subset is None:
        return (left[:, :, None] * right[:, None, :]).flatten(1)
    return left[:, subset // right.shape[1]] * right[:, subset % right.shape[1]]


def dense_size(width):
    return width * width + width + 1


def control_score(pred, y, width, alpha):
    return {
        "test_r2": r2(pred, y),
        "width": width,
        "alpha": alpha,
        "dense_moment_scalars": dense_size(width),
    }


def fit_controls(train, val, test, leaf, storage, seed):
    x, y = train
    xv, yv = val
    xt, yt = test
    width = (math.isqrt(4 * storage - 3) - 1) // 2
    full = (5 * x.shape[1] // 2) ** 2
    subset = torch.randperm(full, generator=subrng(seed, "matched_products", x.shape[1]))[:width]

    def leaves(v):
        return torch.einsum("nbp,bp->nb", affine(v), leaf)

    z = leaves(x)
    mean, std = z.mean(dim=0), z.std(dim=0, correction=0)

    def ridge(a, av, features):
        gram, cross = a.T @ a, a.T @ y[:, None]
        ds = torch.cat(
            [solve_regularized_normal_equations(gram, cross, alpha=(p, "trace")) for p in ALPHAS],
            dim=1,
        )
        best = ((av @ ds - yv[:, None]).square().mean(dim=0)).argmin().item()
        return control_score(features(xt) @ ds[:, best], yt, a.shape[1], ALPHAS[best])

    def raw_abs(w):
        args = [u.flatten(1) for u in (x, xv, xt)]
        e, g, c = shared_features(seed, 0, w, args[0].shape[1])
        fit = fit_layer(args[0], y[:, None], args[1], yv[:, None], e, g, c, ALPHAS).output
        return control_score(fit.predict(args[2])[:, 0], yt, w, fit.alpha)

    def multi_affine(v):
        return products((leaves(v) - mean) / std)

    def matched(v):
        return interactions(v, subset)

    return {
        "leaf_multi_affine": ridge(products((z - mean) / std), multi_affine(xv), multi_affine),
        "raw_products": ridge(interactions(x), interactions(xv), interactions),
        "raw_abs": raw_abs(full),
        "matched_raw_products": ridge(matched(x), matched(xv), matched),
        "matched_raw_abs": raw_abs(width),
    }


def cell(seed, train, val, test, truth, loading_sha256):
    x, y = train
    xt, _ = test
    leaves = x.shape[1]
    main = moments(x, y)
    fit = fit_tree(main)
    pred = predict_tree(fit, xt)
    shards = shard_check(main, fit, pred, x, y, xt)

    order = torch.arange(leaves).reshape(2, -1).T.flatten()
    crossed = moments(x[:, order], y, fixed_leaves=(main.gram[order], main.h[0][order]))
    crossed_fit = fit_tree(crossed, fixed_leaf_decoders=fit[0][order])
    crossed_pred = predict_tree(crossed_fit, xt[:, order])
    torch.testing.assert_close(crossed_pred[0], pred[0][:, order], atol=0, rtol=0)
    crossed_truth = (*noiseless(truth[0][:, order])[:-1], truth[-1])
    nuisance = moments(x, y, context_coord=4)
    tensors = {
        f"{field}_{split}": value
        for split, pair in zip(("train", "val", "test"), (train, val, test), strict=True)
        for field, value in zip(("x", "y"), pair, strict=True)
    }

    return {
        "seed": seed,
        "leaves": leaves,
        "n_train": len(x),
        "n_val": len(val[0]),
        "n_test": len(xt),
        "dataset_metadata": {
            "loading_sha256": loading_sha256,
            "hash_format": "contiguous synthetic tensors: raw as used (float64), processed float32",
            "raw_hashes": {k: sha256(v) for k, v in tensors.items()},
            "processed_hashes": {k: sha256(v.float()) for k, v in tensors.items()},
        },
        "main": tree_scores(pred, truth, main.size),
        "crossed": tree_scores(crossed_pred, crossed_truth, crossed.size),
        "nuisance": tree_scores(predict_tree(fit_tree(nuisance), xt), truth, nuisance.size),
        "shards": shards,
        "controls": fit_controls(train, val, test, fit[0], main.size, seed),
    }


def population_check(leaves):
    # All latent sign combinations crossed with symmetric nuisance cubature.
    # The moments use at most linear powers of each latent (quadratic with y)
    # and at most three nuisance factors; these moments equal the Gaussian ones.
    bits = torch.arange(1 << leaves)[:, None].bitwise_right_shift(torch.arange(leaves)) & 1
    sign = bits.to(DTYPE).mul_(2).sub_(1)
    eye = torch.eye(4 * leaves, dtype=DTYPE)
    nuisance = torch.cat((eye, -eye)).reshape(-1, leaves, 4) * math.sqrt(4 * leaves)
    h, t = torch.broadcast_tensors(sign[:, None], nuisance[None, :, :, 0])
    rest = nuisance[None, :, :, 1:].expand(len(sign), -1, -1, -1)
    x = torch.cat(((0.8 * h + 0.6 * t)[..., None], (0.6 * h - 0.8 * t)[..., None], rest), dim=-1)
    x = x.flatten(0, 1)
    truth = noiseless(h.flatten(0, 1))
    y = truth[-1][:, 0]
    m = moments(x, y)
    fit = fit_tree(m)
    pred = predict_tree(fit, x)
    height = len(fit) - 2
    rho = 0.8 * (2 / 3) ** (height / 2)
    k = rho * 3 ** (-height / 2)
    for i, w in enumerate(fit[1:]):
        root = i == height
        expected = w.new_tensor([[0, 0], [0, 1 / k**2]] if root else [[0, 1], [1, 1 / k]])
        torch.testing.assert_close(w, expected.expand_as(w), atol=1e-8, rtol=2e-3)
        torch.testing.assert_close(pred[i], k * truth[i], atol=2e-3, rtol=2e-3)
        k *= math.sqrt(3)
    score = r2(pred[-1], truth[-1])
    assert score > 0.9999, score
    nuisance_h = moments(x, y, context_coord=4).h
    for a in nuisance_h:
        torch.testing.assert_close(
            a[..., 1] / len(x), torch.zeros_like(a[..., 1]), atol=1e-14, rtol=0
        )
    a = products(sign)
    torch.testing.assert_close(a.T @ a / len(sign), torch.eye(len(sign), dtype=DTYPE))
    return score


def source_identity():
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], text=True).strip()

    if git("status", "--porcelain"):
        raise SystemExit("Run the pilot from a clean checkout.")
    return git("rev-parse", "HEAD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="validate in memory without writing JSON"
    )
    check = parser.parse_args().check
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    path = Path(__file__).resolve()
    metadata = {
        "code_identity": source_identity(),
        "script_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "dtype": str(DTYPE),
        "threads": torch.get_num_threads(),
        "tree_alpha": TREE_ALPHA,
        "control_alphas": ALPHAS,
        "crossed_recovery_reference": "same crossed leaf groups below root; task target at root",
    }
    payload = {"metadata": metadata, "rows": []}
    train_sizes = (1000,) if check else TRAIN_SIZES
    for leaves in (4, 8):
        if check:
            print(f"leaves={leaves} exact-population R²={population_check(leaves):.8f}")
        for seed in (777,) if check else (777, 778, 779):
            train, val, test, truth, loading = make_data(
                seed, leaves, max(train_sizes), 256 if check else 4000, 1024 if check else 32000
            )
            for n in train_sizes:
                row = cell(seed, (train[0][:n], train[1][:n]), val, test, truth, loading)
                row.update(
                    code_identity=metadata["code_identity"],
                    script_sha256=metadata["script_sha256"],
                )
                arms = {k: row[k] for k in ("main", "crossed", "nuisance")} | row["controls"]
                assert all(math.isfinite(v["test_r2"]) for v in arms.values())
                payload["rows"].append(row)
                if not check:
                    path.with_name("results.json").write_text(
                        json.dumps(payload, indent=2, allow_nan=False) + "\n"
                    )
                scores = " ".join(f"{k}={v['test_r2']:.4f}" for k, v in arms.items())
                print(f"leaves={leaves} seed={seed} N={n} {scores}", flush=True)


if __name__ == "__main__":
    main()
