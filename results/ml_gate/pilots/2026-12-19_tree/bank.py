"""Idea F linear-bank pilot; run by file path from the repository root."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import pilot as old
import torch
from torch import Tensor

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, subrng


@dataclass(frozen=True)
class Bank:
    count: int
    y2: Tensor
    m: Tensor
    t: tuple[Tensor, ...]

    def __add__(self, other):
        return Bank(
            self.count + other.count,
            self.y2 + other.y2,
            self.m + other.m,
            tuple(a + b for a, b in zip(self.t, other.t, strict=True)),
        )

    @property
    def size(self):
        return 2 + self.m.numel() + sum(t.numel() for t in self.t)


def halves(x):
    return x.reshape(len(x), 2, -1)


def child_products(x, nodes):
    children = x.reshape(len(x), nodes, 2, -1)
    return (children[:, :, 0, :, None] * children[:, :, 1, None, :]).flatten(2).transpose(0, 1)


def accumulate(x, y):
    a, b = halves(x).unbind(dim=1)
    opposite = (halves(x).flip(dims=(1,)) * y[:, None, None]).transpose(0, 1)
    t = []
    nodes = x.shape[1] // 2
    while nodes >= 2:
        width = x.shape[1] * x.shape[2] // (2 * nodes)
        pairs = child_products(x, nodes).unflatten(0, (2, nodes // 2))
        cross = pairs.mT @ opposite[:, None]
        t.append(cross.flatten(0, 1).unflatten(1, (width, width)))
        nodes //= 2
    return Bank(len(x), y @ y, a.T @ (y[:, None] * b), tuple(t))


def require_norm(norm, name):
    if not bool((torch.isfinite(norm) & (norm > 0)).all()):
        raise ValueError(f"nonpositive or nonfinite {name}")
    return norm


def unit(x, name):
    return x / require_norm(x.norm(dim=-1, keepdim=True), name)


def fit_bank(bank, *, fixed=False):
    matrix = bank.m / bank.count
    width = bank.t[0].shape[1]
    ratio = None
    if fixed:
        u = torch.zeros_like(matrix[0])
        u[::width] = 1 / math.sqrt(u.numel() // width)
        v = u
    else:
        us, s, vs = torch.linalg.svd(matrix, full_matrices=False)
        ratio = (s[1] / require_norm(s[0], "leading singular value")).item()
        u, v = us[:, 0], vs[0]
        sign = u[u.abs().argmax()].sign()
        u, v = sign * u, sign * v

    m = torch.stack((matrix @ v, matrix.T @ u))
    b = unit(m.reshape(-1, width), "leaf moment norm")
    fit = [torch.cat((torch.zeros_like(b[:, :1]), b), dim=1)]
    for t in bank.t:
        left, right = b[::2], b[1::2]
        ml, mr = m.reshape_as(b)[::2], m.reshape_as(b)[1::2]
        nl = require_norm(left.square().sum(dim=1), "left propagated squared norm")
        nr = require_norm(right.square().sum(dim=1), "right propagated squared norm")
        probe = torch.stack((v, u)).repeat_interleave(len(t) // 2, dim=0)
        lr = torch.einsum("bijk,bi,bj,bk->b", t, left, right, probe) / (bank.count * nl * nr)
        w = unit(torch.stack(((left * ml).sum(1) / nl, (right * mr).sum(1) / nr, lr), 1), "q norm")
        b = torch.cat((w[:, :1] * left, w[:, 1:2] * right), dim=1)
        fit.append(
            torch.stack((torch.zeros_like(lr), w[:, 1], w[:, 0], w[:, 2]), 1).reshape(-1, 2, 2)
        )

    gain = (b[0] @ matrix @ b[1]) / require_norm(b.square().sum(dim=1), "root child norm").prod()
    require_norm(gain.abs(), "absolute root gain")
    fit.append(gain * matrix.new_tensor([[[0, 0], [0, 1]]]))
    return fit, gain.item(), ratio


def flat_predict(bank, x):
    a, b = halves(x).unbind(dim=1)
    out = ((a @ bank.m) * b).sum(dim=1)
    opposite = halves(x).flip(dims=(1,)).transpose(0, 1)
    for t in bank.t:
        partial = child_products(x, len(t)) @ t.flatten(1, 2)
        out += (partial.unflatten(0, (2, len(t) // 2)) * opposite[:, None]).sum(dim=(0, 1, 3))
    return out / bank.count


def propagated_rms(fit):
    leaf, *maps = fit
    mean = leaf[:, 0]
    second = mean.square() + leaf[:, 1:].square().sum(dim=1)
    for w in maps:
        a = old.affine(mean[:, None])
        g = torch.stack((a[:, 0], mean, mean, second), dim=1).reshape(-1, 2, 2)
        mean = torch.einsum("bi,bij,bj->b", a[::2], w, a[1::2])
        second = (w * (g[::2] @ w @ g[1::2])).sum(dim=(1, 2))
    return require_norm(second.squeeze(), "propagated root second moment").sqrt().item()


def scores(pred, truth, storage, output_rms, label_rms, *, gain=None):
    corr = []
    for z, h in zip(pred, truth, strict=True):
        zc, hc = z - z.mean(dim=0), h - h.mean(dim=0)
        norm = zc.norm(dim=0) * hc.norm(dim=0)
        values = (zc * hc).sum(dim=0) / norm
        corr.append([v.item() if d > 0 else None for v, d in zip(values, norm, strict=True)])
    factor = label_rms / output_rms
    result = old.tree_scores(pred, truth, storage) | {
        "test_r2_rms": old.r2(factor * pred[-1], truth[-1]),
        "signed_pearson_by_height": corr,
        "population_output_rms": output_rms,
        "rms_factor": factor,
    }
    if gain is not None:
        result.update(root_gain=gain, root_gain_rms=math.copysign(label_rms, gain))
    return result


def max_error(a, b):
    assert a.dtype == b.dtype == DTYPE
    torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-9)
    return (a - b).abs().max().item()


def shard_check(bank, fit, pred, x, y, xt):
    n = len(x)
    sizes = (n // 5, n // 3, n - n // 5 - n // 3)
    a, b, c = (accumulate(xs, ys) for xs, ys in zip(x.split(sizes), y.split(sizes), strict=True))
    merged = a + b + c
    assert merged.count == bank.count == n
    merged_fit, _, _ = fit_bank(merged)
    return {
        "sizes": sizes,
        "y2_max_abs_error": max_error(bank.y2, merged.y2),
        "m_max_abs_error": max_error(bank.m, merged.m),
        "t_max_abs_error_by_height": [
            max_error(a, b) for a, b in zip(bank.t, merged.t, strict=True)
        ],
        "fit_max_abs_error_by_height": [
            max_error(a, b) for a, b in zip(fit, merged_fit, strict=True)
        ],
        "prediction_max_abs_error_by_height": [
            max_error(a, b) for a, b in zip(pred, old.predict_tree(merged_fit, xt), strict=True)
        ],
    }


def rotation_check(seed, x, y, xt, truth, pred, flat, label_rms):
    leaves, width = x.shape[1:]
    rotation, r = torch.linalg.qr(
        torch.randn(
            (leaves, width, width), dtype=DTYPE, generator=subrng(seed, "bank_rotation", leaves)
        )
    )
    rotation *= r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)
    xr = torch.einsum("nbi,bij->nbj", x, rotation)
    xtr = torch.einsum("nbi,bij->nbj", xt, rotation)
    bank = accumulate(xr, y)
    fit, _, _ = fit_bank(bank)
    fixed, gain, _ = fit_bank(bank, fixed=True)
    return {
        "sha256": old.sha256(rotation),
        "svd_root_max_abs_error": max_error(pred[-1], old.predict_tree(fit, xtr)[-1]),
        "flat_max_abs_error": max_error(flat, flat_predict(bank, xtr)),
        "fixed": scores(
            old.predict_tree(fixed, xtr), truth, bank.size, abs(gain), label_rms, gain=gain
        ),
    }


def cell(seed, train, val, test, truth, loading_sha256):
    x, y = train
    xt, yt = test
    leaves = x.shape[1]
    bank = accumulate(x, y)
    assert bank.size == {4: 602, 8: 6402}[leaves]
    label_rms = require_norm(bank.y2 / bank.count, "label mean square").sqrt().item()
    fit, gain, ratio = fit_bank(bank)
    pred = old.predict_tree(fit, xt)
    fixed, fixed_gain, _ = fit_bank(bank, fixed=True)
    flat = flat_predict(bank, xt)
    prior = {}
    for name, coord in (("old_first", 0), ("old_nuisance", 4)):
        stats = old.moments(x, y, context_coord=coord)
        model = old.fit_tree(stats)
        prior[name] = scores(
            old.predict_tree(model, xt), truth, stats.size + 1, propagated_rms(model), label_rms
        )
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
            "raw_hashes": {k: old.sha256(v) for k, v in tensors.items()},
            "processed_hashes": {k: old.sha256(v.float()) for k, v in tensors.items()},
        },
        "train_label_rms": label_rms,
        **prior,
        "bank_svd": scores(pred, truth, bank.size, abs(gain), label_rms, gain=gain)
        | {"sigma2_over_sigma1": ratio},
        "bank_fixed": scores(
            old.predict_tree(fixed, xt),
            truth,
            bank.size,
            abs(fixed_gain),
            label_rms,
            gain=fixed_gain,
        ),
        "bank_flat": {"test_r2": old.r2(flat, yt), "dense_moment_scalars": bank.size},
        "controls": old.fit_controls(train, val, test, fit[0], bank.size, seed),
        "shards": shard_check(bank, fit, pred, x, y, xt),
        "rotation": rotation_check(seed, x, y, xt, truth, pred, flat, label_rms),
    }


def population_check(leaves):
    # Sign cubature for the latent factors and symmetric axis cubature for nuisance.
    bits = torch.arange(1 << leaves)[:, None].bitwise_right_shift(torch.arange(leaves)) & 1
    signs = bits.to(DTYPE).mul_(2).sub_(1)
    eye = torch.eye(4 * leaves, dtype=DTYPE)
    nuisance = torch.cat((eye, -eye)).reshape(-1, leaves, 4) * math.sqrt(4 * leaves)
    h, t = torch.broadcast_tensors(signs[:, None], nuisance[None, :, :, 0])
    other = nuisance[None, :, :, 1:].expand(len(signs), -1, -1, -1)
    x = torch.cat(((0.8 * h + 0.6 * t)[..., None], (0.6 * h - 0.8 * t)[..., None], other), dim=-1)
    x = x.flatten(0, 1)
    y = old.noiseless(h.flatten(0, 1))[-1][:, 0]
    bank = accumulate(x, y)
    for fixed in (False, True):
        fit, gain, _ = fit_bank(bank, fixed=fixed)
        assert math.isclose(gain, 1, abs_tol=1e-12, rel_tol=0)
        torch.testing.assert_close(old.predict_tree(fit, x)[-1][:, 0], y, atol=1e-12, rtol=0)
    flat = old.r2(flat_predict(bank, x), y)
    assert math.isclose(flat, {4: 8 / 9, 8: 128 / 243}[leaves], abs_tol=1e-12, rel_tol=0)

    # Independent signs along each leaf weight direction integrate any fitted tree's RMS.
    leaf, *maps = old.fit_tree(old.moments(x, y))
    leaf[:, 0] += torch.linspace(-0.1, 0.2, leaves, dtype=DTYPE)
    points = signs[..., None] * unit(leaf[:, 1:], "old leaf weight norm")
    tree = (leaf, *maps)
    exact_rms = old.predict_tree(tree, points)[-1].square().mean().sqrt().item()
    assert math.isclose(propagated_rms(tree), exact_rms, abs_tol=1e-12, rel_tol=0)
    return flat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="validate in memory without writing JSON"
    )
    mode.add_argument("--out", type=Path, metavar="NEW.json", help="write the 24-cell pilot")
    args = parser.parse_args()
    if args.out and args.out.suffix != ".json":
        parser.error("--out requires a new .json path")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    seeds = (999,) if args.check else (777, 778, 779)
    train_sizes = (1000,) if args.check else old.TRAIN_SIZES
    val_n, test_n = (256, 1024) if args.check else (4000, 32000)
    leaf_sizes = (4, 8)
    provenance = {
        "code_identity": gate_code_identity(),
        "script_sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, old.__file__)
        },
    }
    payload = {
        "metadata": provenance
        | {
            "check": args.check,
            "torch_version": torch.__version__,
            "dtype": str(DTYPE),
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "tree_alpha": old.TREE_ALPHA,
            "control_alphas": old.ALPHAS,
            "seeds": seeds,
            "leaf_sizes": leaf_sizes,
            "train_sizes": train_sizes,
            "max_n": max(train_sizes),
            "n_val": val_n,
            "n_test": test_n,
        },
        "rows": [],
    }
    if args.out:
        try:
            args.out.touch(exist_ok=False)
        except OSError as exc:
            parser.error(f"cannot reserve new output file: {exc}")
        write_atomic(args.out, payload)

    for leaves in leaf_sizes:
        if args.check:
            print(f"leaves={leaves} exact-population flat R²={population_check(leaves):.8f}")
        for seed in seeds:
            train, val, test, truth, loading = old.make_data(
                seed, leaves, max(train_sizes), val_n, test_n
            )
            for n in train_sizes:
                row = cell(seed, (train[0][:n], train[1][:n]), val, test, truth, loading)
                row.update(provenance)
                payload["rows"].append(row)
                if args.out:
                    write_atomic(args.out, payload)
                else:
                    json.dumps(row, allow_nan=False)
                summary = " ".join(
                    f"{key}={row[key]['test_r2']:.4f}/{row[key]['test_r2_rms']:.4f}"
                    for key in ("old_first", "old_nuisance", "bank_svd", "bank_fixed")
                )
                print(
                    f"leaves={leaves} seed={seed} N={n} R² raw/RMS {summary} flat={row['bank_flat']['test_r2']:.4f}"
                )


if __name__ == "__main__":
    main()
