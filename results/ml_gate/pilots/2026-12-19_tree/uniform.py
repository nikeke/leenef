"""Fit uniform binary merges, including the root, from additive label moments."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import bank
import pilot as old
import shape
import torch
import wiring as w
from torch import Tensor

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, subrng

LEAVES, WIDTH = w.LEAVES, w.WIDTH
IDS = tuple(range(LEAVES))
PAIR_LEFT, PAIR_RIGHT = w.PAIRS.T
EQUAL_WEIGHTS = (1 / shape.NODE_SCALE,) * 3
type Tree = shape.Tree
type Weights = dict[Tree, tuple[float, float, float]]


@dataclass(frozen=True)
class Sums:
    count: int
    first: Tensor
    pairs: Tensor

    def __add__(self, other):
        return Sums(self.count + other.count, self.first + other.first, self.pairs + other.pairs)

    @property
    def size(self):
        return 1 + self.first.numel() + self.pairs.numel()

    def averages(self):
        if self.count <= 0:
            raise ValueError("fit requires a nonempty moment bank")
        return (
            shape.finite(self.first / self.count, "leaf moments"),
            shape.finite(self.pairs / self.count, "pair moments"),
        )


def accumulate(x, y):
    first = x.new_zeros(LEAVES, WIDTH)
    pairs = x.new_zeros(len(PAIR_LEFT), WIDTH, WIDTH)
    for xs, ys in zip(x.split(w.CHUNK), y.split(w.CHUNK), strict=True):
        flat = xs.flatten(1)
        weighted = flat * ys[:, None]
        first += weighted.sum(0).view_as(first)
        cross = (flat.T @ weighted).reshape(LEAVES, WIDTH, LEAVES, WIDTH)
        pairs += cross.transpose(1, 2)[PAIR_LEFT, PAIR_RIGHT]
    return Sums(len(x), first, pairs)


def factor(m, pairs):
    d = bank.require_norm(m.norm(dim=1), "leaf moment norms")
    s = d.square()
    e = m / d[:, None]
    i, j = PAIR_LEFT, PAIR_RIGHT
    edge = torch.einsum("pa,pab,pb->p", m[i], pairs, m[j]) / (s[i] * s[j])
    r = m.new_zeros(LEAVES, LEAVES)
    r[i, j] = r[j, i] = shape.finite(edge, "leaf pair ratios")
    return shape.Side(IDS, e, d, r)


def cross_indices(node):
    return tuple(torch.tensor(shape.leaves(child)) for child in node)


def postorder(node):
    if not isinstance(node, int):
        yield from postorder(node[0])
        yield from postorder(node[1])
        yield node


@dataclass(frozen=True)
class Fit:
    tree: Tree
    m: Tensor
    ratios: dict[Tree, Tensor]

    def states(self, x):
        z = (x * self.m).sum(-1)
        states = dict(zip(IDS, z.unbind(dim=1), strict=True))
        for node, r in self.ratios.items():
            a, b = (states[child] for child in node)
            states[node] = a + b + r * (a * b)
        return states

    def predict(self, x):
        return shape.finite(self.states(x)[self.tree], "predictions")

    def population_rms(self):
        variance = dict(zip(IDS, self.m.square().sum(dim=1), strict=True))
        for node, r in self.ratios.items():
            a, b = (variance[child] for child in node)
            variance[node] = a + b + r.square() * a * b
        return bank.require_norm(variance[self.tree], "population prediction variance").sqrt()


def reconstruct(m, side, tree):
    s = side.d.square()
    ratios = {}
    for node in postorder(tree):
        i, j = cross_indices(node)
        a, b = s[i], s[j]
        ratios[node] = (a @ side.r[i[:, None], j] @ b) / (a.sum() * b.sum())
    return Fit(tree, m, ratios)


def infer(m, pairs):
    side = factor(m, pairs)
    tree, merges = shape.cluster(side)
    return reconstruct(m, side, tree), side, merges


def degree2_predictions(fit, side, pairs, x):
    z = (x * fit.m).sum(-1)
    linear = z.sum(1)
    lca = torch.zeros_like(side.r)
    for node, r in fit.ratios.items():
        i, j = cross_indices(node)
        lca[i[:, None], j] = lca[j[:, None], i] = r
    i, j = PAIR_LEFT, PAIR_RIGHT
    pair_products = z[:, i] * z[:, j]
    direct = x.new_zeros(LEAVES, LEAVES, WIDTH, WIDTH)
    direct[i, j] = pairs
    direct = direct.transpose(1, 2).reshape(LEAVES * WIDTH, LEAVES * WIDTH)
    flat = x.flatten(1)
    return {
        "direct_degree2": linear + ((flat @ direct) * flat).sum(1),
        "rank_one_unpooled": linear + pair_products @ side.r[i, j],
        "inferred_degree2": linear + pair_products @ lca[i, j],
    }


def evaluate(sums, y2, xt, truth):
    m, pairs = sums.averages()
    inferred, side, merges = infer(m, pairs)
    fits = {
        "inferred": inferred,
        "true": reconstruct(m, side, truth),
        "wrong_balanced": reconstruct(m, side, shape.BALANCED),
    }
    pred = {arm: fit.predict(xt) for arm, fit in fits.items()}
    # RMS rescaling is a scoring control; its extra sum never enters fitting.
    label_rms = (y2 / sums.count).sqrt()
    population_rms = inferred.population_rms()
    factor = label_rms / population_rms
    pred["inferred_rms"] = factor * pred["inferred"]
    pred.update(degree2_predictions(inferred, side, pairs, xt))
    return fits, side, merges, pred, (label_rms, population_rms, factor)


def shard_check(sums, y2, joint, x, y, xt, truth):
    n = len(x)
    sizes = (n // 5, n // 3, n - n // 5 - n // 3)
    ys = y.split(sizes)
    a, b, c = (accumulate(xs, y) for xs, y in zip(x.split(sizes), ys, strict=True))
    merged = a + b + c
    merged_y2 = sum(y @ y for y in ys)
    assert merged.count == sums.count == n and merged.size == sums.size
    fits, side, _, pred, rms = joint
    other, other_side, _, other_pred, other_rms = evaluate(merged, merged_y2, xt, truth)
    assert all(fits[arm].tree == other[arm].tree for arm in fits)
    err = bank.max_error
    return {
        "sizes": sizes,
        "tree_identical": True,
        "first_sum_max_abs_error": err(sums.first, merged.first),
        "pair_sum_max_abs_error": err(sums.pairs, merged.pairs),
        "secondary_y2_sum_max_abs_error": err(y2, merged_y2),
        "leaf_moments_max_abs_error": err(fits["inferred"].m, other["inferred"].m),
        "edge_ratios_max_abs_error": err(side.r, other_side.r),
        "merge_ratios_max_abs_error": {
            arm: err(
                torch.stack(list(fit.ratios.values())),
                torch.stack([other[arm].ratios[node] for node in fit.ratios]),
            )
            for arm, fit in fits.items()
        },
        "rms_diagnostics_max_abs_error": err(torch.stack(rms), torch.stack(other_rms)),
        "prediction_max_abs_error": {arm: err(z, other_pred[arm]) for arm, z in pred.items()},
    }


def target(h, tree, weights: Weights):
    states = dict(zip(IDS, h.unbind(dim=1), strict=True))
    for node, (a, b, c) in weights.items():
        left, right = (states[child] for child in node)
        product = left * right
        states[node] = (
            (left + right + product) / shape.NODE_SCALE
            if (a, b, c) == EQUAL_WEIGHTS
            else a * left + b * right + c * product
        )
    return states[tree]


def projection_fraction(tree, weights: Weights):
    energy = dict.fromkeys(IDS, (1.0, 0.0))
    for node, (a, b, c) in weights.items():
        (p, f), (q, g) = (energy[child] for child in node)
        energy[node] = a * a * p + b * b * q, a * a * f + b * b * g + c * c * p * q
    return sum(energy[tree])


def target_specs(seed, *, regular, signed):
    tree, gaps = shape.irregular(seed)
    if regular:
        for task, t, priorities in (("irregular", tree, gaps), ("comb", shape.COMB, None)):
            yield task, t, dict.fromkeys(postorder(t), EQUAL_WEIGHTS), 1.0, priorities
    if signed:
        dims = (LEAVES - 1, 3)
        mag = 0.7 + 0.6 * torch.rand(
            dims, dtype=DTYPE, generator=subrng(seed, "uniform_magnitude")
        )
        sign = 2 * torch.randint(2, dims, generator=subrng(seed, "uniform_sign")) - 1
        triples = mag * sign
        triples = triples / triples.norm(dim=1, keepdim=True)
        weights = dict(zip(postorder(tree), map(tuple, triples.tolist()), strict=True))
        a, b, c = sign[-1].tolist()
        for task, root in (
            ("signed", weights[tree]),
            ("weak", (a * 0.1, b * 0.1, c * math.sqrt(0.98))),
            ("pure_product", (0.0, 0.0, float(c))),
        ):
            yield task, tree, weights | {tree: root}, -1.7, gaps


def packed_weights(weights):
    return [{"node": node, "coefficients": q} for node, q in weights.items()]


def cell(x, y, xt, yt, shuffle, tree, weights, gamma, task, loading):
    truth = shape.canonical(shape.remap(tree, shuffle.argsort().tolist()))
    x, xt = x[:, shuffle], xt[:, shuffle]
    sums, y2 = accumulate(x, y), y @ y
    assert sums.size == 741
    joint = evaluate(sums, y2, xt, truth)
    fits, side, merges, pred, (label_rms, population_rms, factor) = joint
    inferred = fits["inferred"]
    tensors = {"x_train": x, "y_train": y, "x_test": xt, "y_test": yt}
    return {
        "n_train": len(x),
        "n_test": len(xt),
        "shuffle": shuffle.tolist(),
        "true_tree": tree,
        "shuffled_tree": truth,
        "trees": {arm: fit.tree for arm, fit in fits.items()},
        "fit": {
            "tree": inferred.tree,
            "leaf_moments": inferred.m.tolist(),
            "edge_ratios": side.r.tolist(),
            "merge_ratios": [{"node": t, "ratio": r.item()} for t, r in inferred.ratios.items()],
        },
        "merges": merges,
        "min_d": side.d.min().item(),
        "packed_moment_scalars": sums.size,
        "secondary_rms_scalars": 1,
        "train_label_rms": label_rms.item(),
        "test_label_rms": yt.square().mean().sqrt().item(),
        "population_output_rms": population_rms.item(),
        "rms_factor": factor.item(),
        "population_degree2_projection_fraction": projection_fraction(tree, weights),
        "recovery": None if task == "pure_product" else shape.recovery(inferred.tree, truth, True),
        "scores": {
            arm: {"test_r2": old.r2(z, yt), "test_output_rms": z.square().mean().sqrt().item()}
            for arm, z in pred.items()
        },
        "dataset_metadata": {
            "loading_sha256": loading,
            "hash_format": "contiguous observed tensors: float64 raw, float32 processed",
            "raw_hashes": {k: old.sha256(v) for k, v in tensors.items()},
            "processed_hashes": {k: old.sha256(v.float()) for k, v in tensors.items()},
        },
        "shards": shard_check(sums, y2, joint, x, y, xt, truth),
        "config": {"tree": tree, "weights_postorder": packed_weights(weights), "gamma": gamma},
    }


def population_check():
    bits = (torch.arange(1 << LEAVES)[:, None] >> torch.arange(LEAVES)) & 1
    h = bits.to(DTYPE).mul_(2).sub_(1)
    x = torch.zeros(len(h), LEAVES, WIDTH, dtype=DTYPE)
    x[..., 0] = h
    shuffle = w.shuffle_for(999)
    x, observed_h = x[:, shuffle], h[:, shuffle]

    def close(a, b):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=0)

    _, tree, weights, gamma, _ = next(target_specs(999, regular=False, signed=True))
    y = gamma * target(h, tree, weights)
    fits, _, _, pred, _ = evaluate(
        accumulate(x, y), y @ y, x, shape.canonical(shape.remap(tree, shuffle.argsort().tolist()))
    )
    fit = fits["inferred"]
    assert shape.recovery(fit.tree, fits["true"].tree, True)["exact_tree"]
    close(pred["inferred"], y)
    close(pred["inferred_rms"], y)
    for node, z in fit.states(x).items():
        values = observed_h[:, list(shape.leaves(node))]
        same = (values[:, None] == values).all(-1).to(DTYPE)
        close(z, (same @ y) / same.sum(1))
    for arm in ("direct_degree2", "rank_one_unpooled", "inferred_degree2"):
        close(pred[arm], pred["direct_degree2"])
    close(
        pred["direct_degree2"].square().mean() / y.square().mean(),
        y.new_tensor(projection_fraction(tree, weights)),
    )

    y = (1 + h).prod(dim=1) - 1
    m, pairs = accumulate(x, y).averages()
    side = factor(m, pairs)
    edges = side.r[PAIR_LEFT, PAIR_RIGHT]
    close(edges, torch.ones_like(edges))
    for t in (shape.BALANCED, shape.COMB):
        close(reconstruct(m, side, t).predict(x), y)

    # Integer fixture coefficients make the population zero cancellation exact.
    weights = dict.fromkeys(postorder(shape.BALANCED), (1.0, 1.0, 1.0))
    weights[shape.BALANCED] = (0.0, 0.0, 1.0)
    twin = weights | {(0, 1): (1.0, 1.0, -1.0)}
    y, yt = (target(h, shape.BALANCED, q) for q in (weights, twin))
    assert not torch.equal(y, yt)
    first, other = (accumulate(x, z) for z in (y, yt))
    assert torch.count_nonzero(first.first) == 0 and torch.equal(first.first, other.first)
    assert torch.count_nonzero(first.pairs) > 0 and torch.equal(first.pairs, other.pairs)
    for sums in (first, other):
        try:
            infer(*sums.averages())
        except ValueError as exc:
            assert "leaf moment norms" in str(exc)
        else:
            raise AssertionError("exact-zero leaf moments must be rejected")

    print("population checks passed: signed conditional states, associative merges, product twins")


def homogeneity_check(x, y, xt):
    fit, _, merges = infer(*accumulate(x, y).averages())
    scale = -1.7
    other, _, other_merges = infer(*accumulate(x, scale * y).averages())
    assert all(step["tie_count"] == 1 for step in merges + other_merges)
    assert fit.tree == other.tree
    bank.max_error(other.predict(xt), scale * fit.predict(xt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate in memory with seed 999")
    mode.add_argument("--out", type=Path, metavar="NEW.json", help="write the 400-cell pilot")
    args = parser.parse_args()
    if args.out is not None and args.out.suffix != ".json":
        parser.error("--out requires a new .json path")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    sizes = (1000,) if args.check else shape.FRESH_SIZES
    val_n, test_n = (256, 1024) if args.check else (4000, 32000)
    provenance = {
        "code_identity": gate_code_identity(),
        "script_sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, shape.__file__, w.__file__, old.__file__, bank.__file__)
        },
    }
    config = {
        "train_sizes": sizes,
        "n_val_unused": val_n,
        "n_test": test_n,
        "leaves": LEAVES,
        "leaf_width": WIDTH,
        "dtype": str(DTYPE),
        "device": "cpu",
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "noise_std": 0.1,
        "chunk_size": w.CHUNK,
        "tie_tolerance": shape.TIE,
        "merge_rule": "mass-weighted squared external row difference",
        "wrong_tree": shape.BALANCED,
        "shuffle_stream": "wiring_shuffle",
        "signed_weight_streams": ("uniform_magnitude", "uniform_sign"),
    }
    payload = {"metadata": provenance | {"config": config}, "rows": []}
    if args.check:
        population_check()
        seeds = (999,)
    else:
        try:
            args.out.touch(exist_ok=False)
        except OSError as exc:
            parser.error(f"cannot reserve new output file: {exc}")
        write_atomic(args.out, payload)
        seeds = range(790, 830)

    for seed in seeds:
        (x, _), _, (xt, _), test_states, loading = old.make_data(
            seed, LEAVES, max(sizes), val_n, test_n
        )
        h, noise = w.variant_inputs(seed, x, loading)
        shuffle = w.shuffle_for(seed)
        for task, tree, weights, gamma, gaps in target_specs(
            seed, regular=args.check or seed < 810, signed=args.check or seed >= 810
        ):
            y = gamma * target(h, tree, weights) + noise
            yt = gamma * target(test_states[0], tree, weights)
            if args.check and task == "signed":
                homogeneity_check(x[:, shuffle], y, xt[:, shuffle])
            for n in sizes:
                row = cell(x[:n], y[:n], xt, yt, shuffle, tree, weights, gamma, task, loading)
                row.update(provenance, seed=seed, task=task, shuffle_seed=seed)
                row["config"] = config | row["config"] | {"gap_priorities": gaps}
                payload["rows"].append(row)
                if args.check:
                    json.dumps(row, allow_nan=False)
                else:
                    write_atomic(args.out, payload)
                scores = " ".join(
                    f"{arm}={score['test_r2']:.4g}" for arm, score in row["scores"].items()
                )
                print(f"{task} seed={seed} N={n} R² {scores}")
    assert len(payload["rows"]) == (5 if args.check else 400)


if __name__ == "__main__":
    main()
