"""Infer root, depth, and binary wiring from additive pair and triple moments."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import bank
import pilot as old
import torch
import wiring as w
from torch import Tensor

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, subrng

type Tree = int | tuple[Tree, Tree]
type Split = tuple[tuple[int, ...], tuple[int, ...]]

LEAVES, WIDTH = w.LEAVES, w.WIDTH
TIE = 1e-14
NODE_SCALE = math.sqrt(3)
FRESH_SIZES = (4000, 16000, 64000, 256000)
ARMS = ("inferred", "given_root", "true", "forced_balanced", "unweighted")


def leaves(tree: Tree) -> tuple[int, ...]:
    return (tree,) if isinstance(tree, int) else leaves(tree[0]) + leaves(tree[1])


def canonical(tree: Tree) -> Tree:
    if isinstance(tree, int):
        return tree
    a, b = map(canonical, tree)
    return (a, b) if leaves(a)[0] < leaves(b)[0] else (b, a)


def remap(tree: Tree, ids: list[int]) -> Tree:
    if isinstance(tree, int):
        return ids[tree]
    return remap(tree[0], ids), remap(tree[1], ids)


def balanced(ids: tuple[int, ...]) -> Tree:
    if len(ids) == 1:
        return ids[0]
    k = len(ids) // 2
    return balanced(ids[:k]), balanced(ids[k:])


def comb(ids: tuple[int, ...]) -> Tree:
    return ids[0] if len(ids) == 1 else (comb(ids[:-1]), ids[-1])


BALANCED = balanced(tuple(range(LEAVES)))
COMB = comb(tuple(range(LEAVES)))


def finite(x: Tensor, name: str) -> Tensor:
    if not torch.isfinite(x).all():
        raise ValueError(f"nonfinite {name}")
    return x


def infer_root(m: Tensor) -> tuple[Split, Tensor]:
    flat = m.transpose(1, 2).reshape(LEAVES * WIDTH, LEAVES * WIDTH)
    eigenvalues, vectors = torch.linalg.eigh(flat)
    bank.require_norm(eigenvalues[-1], "largest root eigenvalue")
    bank.require_norm(-eigenvalues[0], "negative smallest root eigenvalue")
    scores = (vectors[:, -1] * vectors[:, 0]).reshape(LEAVES, WIDTH).sum(1)
    finite(scores, "root split scores")
    if (scores == 0).any():
        raise ValueError("ambiguous zero root split score")
    scores = scores * scores[0].sign()
    left = tuple(torch.where(scores > 0)[0].tolist())
    right = tuple(torch.where(scores < 0)[0].tolist())
    if not left or not right:
        raise ValueError("root split must have two nonempty sides")
    return (left, right), scores


def root_split(tree: Tree) -> Split:
    a, b = tree
    return tuple(sorted(leaves(a))), tuple(sorted(leaves(b)))


@dataclass(frozen=True)
class Side:
    ids: tuple[int, ...]
    e: Tensor
    d: Tensor
    r: Tensor


def factor(m: Tensor, t: Tensor, split: Split) -> tuple[Side, Side]:
    a, b = (torch.tensor(ids) for ids in split)
    cross = m[a[:, None], b].transpose(1, 2).reshape(len(a) * WIDTH, len(b) * WIDTH)
    us, singular, vs = torch.linalg.svd(cross, full_matrices=False)
    bank.require_norm(singular[0], "leading cross singular value")
    u, v = us[:, 0], vs[0]
    sign = u[u.abs().argmax()].sign()
    u, v = sign * u, sign * v

    def side(ids, other, moment, probe):
        moment = moment.reshape(-1, WIDTH)
        d = bank.require_norm(moment.norm(dim=1), "leaf moment norms")
        e = moment / d[:, None]
        blocks = t[ids[:, None, None], ids[None, :, None], other]
        values = torch.einsum("ijkabc,ia,jb,kc->ij", blocks, e, e, probe.reshape(-1, WIDTH))
        r = finite(values / bank.require_norm(d[:, None] * d, "leaf norm products"), "ratios")
        return Side(tuple(ids.tolist()), e, d, r)

    return side(a, b, cross @ v, v), side(b, a, cross.T @ u, u)


def cluster(side: Side, *, unweighted: bool = False) -> tuple[Tree, list[dict]]:
    active: list[Tree] = list(side.ids)
    s = torch.ones_like(side.d) if unweighted else side.d.square()
    r = side.r
    trace = []
    while (k := len(active)) > 1:
        i, j = torch.triu_indices(k, k, offset=1)
        cols = torch.arange(k)
        others = (cols != i[:, None]) & (cols != j[:, None])
        residual = (r[i] - r[j]).masked_fill(~others, 0)
        costs = finite(s[i] * s[j] / (s[i] + s[j]) * (s * residual.square()).sum(1), "merge costs")
        ranked = costs.sort().values
        tied = torch.where(costs - ranked[0] <= TIE)[0]
        p = tied[0]
        i, j = int(i[p]), int(j[p])
        trace.append(
            {
                "children": (tuple(sorted(leaves(active[i]))), tuple(sorted(leaves(active[j])))),
                "cost": costs[p].item(),
                "margin": (ranked[1] - ranked[0]).item() if k > 2 else None,
                "tie_count": len(tied),
                "forced": k == 2,
            }
        )
        active[i] = (active[i], active.pop(j))
        # The surviving slot retains the merged cluster's smallest leaf.
        keep = cols[cols != j]
        mass = s[i] + s[j]
        row = (s[i] * r[i, keep] + s[j] * r[j, keep]) / mass
        row[i] = 0
        r = r[keep[:, None], keep]
        r[i, :] = r[:, i] = row
        s = s[keep]
        s[i] = mass
    return active[0], trace


@dataclass(frozen=True)
class Fit:
    tree: Tree
    e: Tensor
    weights: dict[Tree, Tensor]
    scale: Tensor

    def predict(self, x: Tensor) -> Tensor:
        z = (x * self.e).sum(-1)

        def state(tree):
            if isinstance(tree, int):
                return z[:, tree]
            a, b = map(state, tree)
            q = self.weights[tree]
            return q[0] * a + q[1] * b + q[2] * (a * b)

        a, b = map(state, self.tree)
        return finite(self.scale * (a * b), "predictions")


def reconstruct(sides: tuple[Side, Side], tree: Tree, scale: Tensor) -> Fit:
    weights = {}
    e = sides[0].e.new_empty(LEAVES, WIDTH)
    for side, child in zip(sides, tree, strict=True):
        e[list(side.ids)] = side.e
        index = {leaf: i for i, leaf in enumerate(side.ids)}
        masses = side.d.square()

        def norm(node):
            if isinstance(node, int):
                return side.d[index[node]]
            a, b = node
            ca, cb = norm(a), norm(b)
            i, j = (torch.tensor([index[leaf] for leaf in leaves(t)]) for t in node)
            sa, sb = masses[i], masses[j]
            r = (sa @ side.r[i[:, None], j] @ sb) / bank.require_norm(
                sa.sum() * sb.sum(), "pooled mass product"
            )
            q = torch.stack((ca, cb, ca * cb * r))
            c = bank.require_norm(q.norm(), "parent moment norm")
            weights[node] = q / c
            return c

        norm(child)
    return Fit(tree, e, weights, scale)


def learn(sides, scale, *, unweighted=False):
    (a, left), (b, right) = (cluster(side, unweighted=unweighted) for side in sides)
    return reconstruct(sides, (a, b), scale), (left, right)


def normalized(sums: w.Sums) -> tuple[Tensor, Tensor, Tensor]:
    if sums.count <= 0:
        raise ValueError("fit requires a nonempty moment bank")
    m, t = sums.unpack()
    scale = bank.require_norm(sums.y2 / sums.count, "mean squared training label").sqrt()
    return finite(m / sums.count, "pair moments"), finite(t / sums.count, "triple moments"), scale


def fit_inferred(m: Tensor, t: Tensor, scale: Tensor):
    split, scores = infer_root(m)
    sides = factor(m, t, split)
    fit, trace = learn(sides, scale)
    return fit, trace, sides, scores


def fit_arms(sums: w.Sums, truth: Tree):
    m, t, scale = normalized(sums)
    inferred, trace, sides, scores = fit_inferred(m, t, scale)
    inferred_split = root_split(inferred.tree)

    def sides_for(tree):
        split = root_split(tree)
        return sides if split == inferred_split else factor(m, t, split)

    given_sides = sides_for(truth)
    given, given_trace = learn(given_sides, scale)
    unweighted, unweighted_trace = learn(sides, scale, unweighted=True)
    forced_sides = sides_for(BALANCED)
    fits = dict(
        zip(
            ARMS,
            (
                inferred,
                given,
                reconstruct(given_sides, truth, scale),
                reconstruct(forced_sides, BALANCED, scale),
                unweighted,
            ),
            strict=True,
        )
    )
    merges = {"inferred": trace, "given_root": given_trace, "unweighted": unweighted_trace}
    min_d = {
        "inferred": min(side.d.min().item() for side in sides),
        "given_root": min(side.d.min().item() for side in given_sides),
        "forced_balanced": min(side.d.min().item() for side in forced_sides),
    }
    return fits, merges, scores, min_d


def shape(tree: Tree) -> str:
    return "." if isinstance(tree, int) else "(" + "".join(sorted(map(shape, tree))) + ")"


def height(tree: Tree) -> int:
    return 0 if isinstance(tree, int) else 1 + max(map(height, tree))


def clades(tree: Tree, *, below_root=False) -> set[tuple[int, ...]]:
    if isinstance(tree, int):
        return set()
    here = set() if below_root else {tuple(sorted(leaves(tree)))}
    return here | clades(tree[0]) | clades(tree[1])


def recovery(tree: Tree, truth: Tree, identifiable: bool) -> dict:
    got, want = (clades(t, below_root=True) for t in (tree, truth))
    assert len(got) == len(want) == LEAVES - 2
    return {
        "exact_root": root_split(tree) == root_split(truth),
        "exact_tree": got == want if identifiable else None,
        "clade_recovery_fraction": len(got & want) / len(want) if identifiable else None,
        "exact_shape": shape(tree) == shape(truth) if identifiable else None,
        "predicted_height": height(tree) if identifiable else None,
        "true_height": height(truth) if identifiable else None,
    }


def shard_check(sums, fits, merges, scores, predictions, x, y, xt, truth):
    n = len(x)
    sizes = (n // 5, n // 3, n - n // 5 - n // 3)
    a, b, c = (w.accumulate(xs, ys) for xs, ys in zip(x.split(sizes), y.split(sizes), strict=True))
    merged = a + b + c
    assert merged.count == sums.count == n and merged.size == sums.size
    other, other_merges, other_scores, _ = fit_arms(merged, truth)
    assert all(fits[arm].tree == other[arm].tree for arm in ARMS)
    cost_errors = []
    for arm, trace in merges.items():
        for joint, sharded in zip(trace, other_merges[arm], strict=True):
            for left, right in zip(joint, sharded, strict=True):
                assert (left["children"], left["tie_count"]) == (
                    right["children"],
                    right["tie_count"],
                )
                cost_errors.append(abs(left["cost"] - right["cost"]))
    return {
        "sizes": sizes,
        "choices_identical": True,
        "y2_max_abs_error": bank.max_error(sums.y2, merged.y2),
        "pair_max_abs_error": bank.max_error(sums.pairs, merged.pairs),
        "triple_max_abs_error": bank.max_error(sums.triples, merged.triples),
        "root_scores_max_abs_error": bank.max_error(scores, other_scores),
        "merge_cost_max_abs_error": max(cost_errors),
        "rms_prediction_max_abs_error": {
            arm: bank.max_error(predictions[arm], other[arm].predict(xt)) for arm in ARMS
        },
    }


def wiring_error(sums, truth, xt, prediction):
    order = leaves(truth)
    ref = w.predict(w.reblock(sums, sums.unpack(), order), xt[:, order]).rms_root
    return bank.max_error(prediction, ref)


def cell(x, y, xt, yt, shuffle, tree, task, loading_sha256):
    x, xt = x[:, shuffle], xt[:, shuffle]
    truth = canonical(remap(tree, shuffle.argsort().tolist()))
    sums = w.accumulate(x, y)
    assert sums.size == 7702
    fits, merges, root_scores, min_d = fit_arms(sums, truth)
    pred = {arm: fit.predict(xt) for arm, fit in fits.items()}
    identifiable = task != "exchangeable"
    tensors = {"x_train": x, "y_train": y, "x_test": xt, "y_test": yt}
    return {
        "n_train": len(x),
        "n_test": len(xt),
        "shuffle": shuffle.tolist(),
        "dataset_metadata": {
            "loading_sha256": loading_sha256,
            "hash_format": "contiguous observed tensors: float64 raw, float32 processed",
            "raw_hashes": {k: old.sha256(v) for k, v in tensors.items()},
            "processed_hashes": {k: old.sha256(v.float()) for k, v in tensors.items()},
        },
        "packed_moment_scalars": sums.size,
        "train_label_rms": fits["inferred"].scale.item(),
        "true_tree": truth,
        "trees": {arm: fit.tree for arm, fit in fits.items()},
        "nominal_shape": None if identifiable else shape(truth),
        "within_root_topology_identifiable": identifiable,
        "root_split_scores": root_scores.tolist(),
        "merges": merges,
        "min_d": min_d,
        "scores": {
            arm: {"test_r2_rms": old.r2(pred[arm], yt)} | recovery(fit.tree, truth, identifiable)
            for arm, fit in fits.items()
        },
        "true_vs_wiring_max_abs_error": (
            wiring_error(sums, truth, xt, pred["true"]) if task in w.WEIGHTS else None
        ),
        "shards": shard_check(sums, fits, merges, root_scores, pred, x, y, xt, truth),
    }


def fresh_target(h, tree):
    def state(node):
        if isinstance(node, int):
            return h[:, node]
        a, b = map(state, node)
        return (a + b + a * b) / NODE_SCALE

    a, b = map(state, tree)
    return a * b


def irregular(seed):
    priority = torch.randperm(LEAVES - 1, generator=subrng(seed, "shape_gaps", LEAVES))

    def split(start, end):
        if end - start == 1:
            return start
        cut = start + 1 + int(priority[start : end - 1].argmax())
        return split(start, cut), split(cut, end)

    return split(0, LEAVES), priority.tolist()


def population_check():
    bits = (torch.arange(1 << LEAVES)[:, None] >> torch.arange(LEAVES)) & 1
    h = bits.to(DTYPE).mul_(2).sub_(1)
    x = torch.zeros(len(h), LEAVES, WIDTH, dtype=DTYPE)
    x[..., 0] = h
    shuffle = w.shuffle_for(999)
    x = x[:, shuffle]
    order = shuffle.argsort().tolist()
    fixtures = [(task, BALANCED, w.target(h, task)) for task in w.WEIGHTS]
    for task, tree in (("comb", COMB), ("irregular", ((0, (1, 2)), ((3, 4), (5, (6, 7)))))):
        fixtures.append((task, tree, fresh_target(h, tree)))

    for task, tree, y in fixtures:
        truth = canonical(remap(tree, order))
        sums = w.accumulate(x, y)
        m, t, scale = normalized(sums)
        learned, trace, sides, _ = fit_inferred(m, t, scale)
        matches = recovery(learned.tree, truth, task != "exchangeable")
        assert matches["exact_root"]
        assert matches["exact_tree"] is (None if task == "exchangeable" else True)
        pred = learned.predict(x)
        torch.testing.assert_close(pred, y, atol=1e-12, rtol=0)
        if task in w.WEIGHTS:
            wiring_error(sums, truth, x, pred)
        if task == "symmetric":
            assert all(side[0]["tie_count"] == 2 for side in trace)
        if task == "exchangeable":
            alternate = canonical(remap((comb(tuple(range(4))), comb(tuple(range(4, 8)))), order))
            assert shape(alternate) != shape(truth) and root_split(alternate) == root_split(truth)
            assert all(side[0]["tie_count"] == 6 for side in trace)
            for tree in (truth, alternate):
                torch.testing.assert_close(
                    reconstruct(sides, tree, scale).predict(x), pred, atol=1e-12, rtol=0
                )
    print("population: exact predictions on five fixtures; exchangeable shapes agree")


def seed_cells(seed, sizes, val_n, test_n, *, prior, fresh):
    (x, sym_y), _, (xt, sym_yt), test_states, loading = old.make_data(
        seed, LEAVES, max(sizes), val_n, test_n
    )
    h, noise = w.variant_inputs(seed, x, loading)
    ht = test_states[0]
    shuffle = w.shuffle_for(seed)
    if prior:
        assert torch.equal(w.target(h, "symmetric") + noise, sym_y)
        for task, weights in w.WEIGHTS.items():
            y, yt = (
                (sym_y, sym_yt)
                if task == "symmetric"
                else (w.target(h, task) + noise, w.target(ht, task))
            )
            for n in sizes:
                yield (
                    cell(x[:n], y[:n], xt, yt, shuffle, BALANCED, task, loading),
                    task,
                    {"weights_by_height": weights},
                )
    if fresh:
        tree, gaps = irregular(seed)
        for task, tree, gaps in (("irregular", tree, gaps), ("comb", COMB, None)):
            y, yt = fresh_target(h, tree) + noise, fresh_target(ht, tree)
            for n in sizes:
                yield (
                    cell(x[:n], y[:n], xt, yt, shuffle, tree, task, loading),
                    task,
                    {
                        "nonroot_weights": (1 / NODE_SCALE,) * 3,
                        "gap_priorities": gaps,
                    },
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate in memory with seed 999")
    mode.add_argument("--out", type=Path, metavar="NEW.json", help="write the 280-cell pilot")
    args = parser.parse_args()
    if args.out is not None and args.out.suffix != ".json":
        parser.error("--out requires a new .json path")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    provenance = {
        "code_identity": gate_code_identity(),
        "script_sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, w.__file__, bank.__file__, old.__file__)
        },
    }
    val_n, test_n = (256, 1024) if args.check else (4000, 32000)
    config = {
        "torch_version": torch.__version__,
        "dtype": str(DTYPE),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "leaves": LEAVES,
        "leaf_width": WIDTH,
        "noise_std": 0.1,
        "n_val_unused": val_n,
        "chunk_size": w.CHUNK,
        "tie_tolerance": TIE,
        "root_rule": "extreme eigenvector leaf-block inner product sign",
        "merge_rule": "mass-weighted squared external row difference",
        "output_scale": "train label RMS",
        "shuffle_stream": "wiring_shuffle",
        "arms": ARMS,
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
        seeds = range(780, 810)

    for seed in seeds:
        prior, fresh = args.check or seed < 790, args.check or seed >= 790
        sizes = (1000,) if args.check else old.TRAIN_SIZES if prior else FRESH_SIZES
        for row, task, task_config in seed_cells(
            seed, sizes, val_n, test_n, prior=prior, fresh=fresh
        ):
            row.update(
                provenance,
                seed=seed,
                task=task,
                shuffle_seed=seed,
                config=config | task_config | {"train_sizes": sizes},
            )
            payload["rows"].append(row)
            if args.check:
                json.dumps(row, allow_nan=False)
            else:
                write_atomic(args.out, payload)
            scores = row["scores"]
            root = scores["inferred"]["exact_root"]
            tree = scores["inferred"]["exact_tree"]
            r2 = " ".join(f"{arm}={scores[arm]['test_r2_rms']:.4f}" for arm in ARMS)
            print(f"{task} seed={seed} N={row['n_train']} root={root} tree={tree} R² {r2}")


if __name__ == "__main__":
    main()
