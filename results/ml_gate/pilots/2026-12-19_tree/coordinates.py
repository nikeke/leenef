"""Off-protocol Idea F pilot: infer linear groups and wiring from scalar coordinates."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import bank
import pilot as old
import shape
import torch
import uniform
import wiring as w

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, subrng

P = w.LEAVES * w.WIDTH
LEGACY_WIDTHS = (w.WIDTH,) * w.LEAVES
DENSE_WIDTHS = (2, 3, 4, 5, 5, 6, 7, 8)
FAMILIES = {
    "comb": range(790, 810),
    "signed": range(810, 830),
    "signed_full_support": range(830, 850),
}
ATOL, RTOL = 1e-8, 1e-9


def accumulate(x, y):
    p = x.shape[1]
    i, j = torch.triu_indices(p, p, offset=1)
    m, pairs = x.new_zeros(p), x.new_zeros(len(i))
    for xs, ys in zip(x.split(w.CHUNK), y.split(w.CHUNK), strict=True):
        weighted = xs * ys[:, None]
        m += weighted.sum(0)
        pairs += (xs.T @ weighted)[i, j]
    return uniform.Sums(len(x), m, pairs)


def unpack(m, pairs):
    i, j = torch.triu_indices(len(m), len(m), offset=1)
    matrix = m.new_zeros(len(m), len(m))
    matrix[i, j] = matrix[j, i] = pairs
    return matrix


def infer(m, matrix):
    active = m != 0
    if (matrix[~active] != 0).any():
        raise ValueError("zero first moment with a nonzero pair row")
    keep = active.nonzero().flatten()
    if not len(keep):
        raise ValueError("empty moment support")
    i, j = keep[:, None], keep
    kept = m[keep]
    ratios = shape.finite(matrix[i, j] / (kept[:, None] * kept), "scalar ratios")
    ids = tuple(keep.tolist())
    d, e = m.abs(), m.sign()[:, None]
    tree, _ = shape.cluster(shape.Side(ids, e[keep], d[keep], ratios))
    r = torch.zeros_like(matrix)
    r[i, j] = ratios
    fit = uniform.reconstruct(m, shape.Side(ids, e, d, r), tree)
    return fit, (~active).nonzero().flatten().tolist()


def supplied_fit(m, matrix, blocks):
    # Project onto the fitted first-moment axis in each supplied block, not the teacher axis.
    axes = blocks * m
    d = bank.require_norm(axes.norm(dim=1), "supplied-block moment norms")
    s = d.square()
    i, j = torch.triu_indices(len(axes), len(axes), offset=1)
    cross = (axes @ matrix @ axes.T)[i, j]
    r = m.new_zeros(len(axes), len(axes))
    r[i, j] = r[j, i] = shape.finite(cross / (s[i] * s[j]), "block ratios")
    side = shape.Side(tuple(range(len(axes))), axes / d[:, None], d, r)
    tree, _ = shape.cluster(side)
    return uniform.reconstruct(axes, side, tree)


def full_prediction(fit, z):
    states = {i: z[:, i] for i in shape.leaves(fit.tree)}
    for node, r in fit.ratios.items():
        a, b = (states[child] for child in node)
        states[node] = a + b + r * (a * b)
    return states[fit.tree]


def degree2_predictions(fit, x, matrix):
    z = x * fit.m
    lca = torch.zeros_like(matrix)
    for node, r in fit.ratios.items():
        i, j = uniform.cross_indices(node)
        lca[i[:, None], j] = r
    linear = z.sum(1)
    return {
        "inferred_degree2": linear + ((z @ lca) * z).sum(1),
        "direct_degree2": linear + ((x @ matrix.triu(1)) * x).sum(1),
    }


def linear_groups(fit, threshold):
    groups = {i: [(i,)] for i in shape.leaves(fit.tree)}
    linear = dict.fromkeys(groups, True)
    for node, r in fit.ratios.items():
        left, right = node
        i, j = uniform.cross_indices(node)
        strength = r.abs() * fit.m[i].norm() * fit.m[j].norm()
        linear[node] = linear[left] and linear[right] and bool(strength <= threshold)
        a, b = groups.pop(left), groups.pop(right)
        groups[node] = [tuple(sorted(a[0] + b[0]))] if linear[node] else a + b
    return sorted(groups[fit.tree])


def recovery(tree, groups, teacher_tree, true_groups):
    actual = {frozenset(g) for g in true_groups}
    support = frozenset().union(*actual)
    clades = {
        frozenset(shape.leaves(node)) & support
        for node in (*shape.leaves(tree), *uniform.postorder(tree))
    }
    teachers = {
        frozenset().union(*(true_groups[i] for i in shape.leaves(node)))
        for node in uniform.postorder(teacher_tree)
        if node != teacher_tree
    }
    estimated = {frozenset(g) & support for g in groups} - {frozenset()}
    shared = sum(math.comb(len(a & b), 2) for a in actual for b in estimated)
    total = sum(math.comb(len(g), 2) for g in actual) + sum(
        math.comb(len(g), 2) for g in estimated
    )
    return {
        "active_group_clade_fraction": len(actual & clades) / len(actual),
        "proper_internal_clade_fraction": len(teachers & clades) / len(teachers)
        if teachers
        else 1.0,
        "exact_clades": (actual | teachers) <= clades,
        "estimated_partition_count": len(estimated),
        "exact_partition": estimated == actual,
        "pairwise_co_group_f1": 2 * shared / total if total else 1.0,
    }


def evaluate(sums, xt, blocks):
    m, pairs = sums.averages()
    matrix = unpack(m, pairs)
    fit, dropped = infer(m, matrix)
    threshold = shape.finite(
        ((m @ m + pairs @ pairs) * (math.log(sums.count) / sums.count)).sqrt(), "group threshold"
    )
    groups = linear_groups(fit, threshold)
    supplied = supplied_fit(m, matrix, blocks)
    pred = {
        "inferred": full_prediction(fit, xt * m),
        **degree2_predictions(fit, xt, matrix),
        "supplied_blocks": full_prediction(supplied, xt @ supplied.m.T),
    }
    return fit, supplied, dropped, threshold.item(), groups, pred


def finite_number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def comparison(a, b):
    maximum = finite_number((a - b).abs().max())
    return {
        "max_abs_error": maximum,
        "close": maximum is not None and bool(torch.allclose(a, b, atol=ATOL, rtol=RTOL)),
    }


def shard_check(sums, joint, x, y, xt, blocks):
    n = len(x)
    sizes = (n // 5, n // 3, n - n // 5 - n // 3)
    a, b, c = (accumulate(xs, ys) for xs, ys in zip(x.split(sizes), y.split(sizes), strict=True))
    merged = a + b + c
    moment_checks = {
        "first_sum": comparison(sums.first, merged.first),
        "pair_sum": comparison(sums.pairs, merged.pairs),
        "first_average": comparison(sums.first / sums.count, merged.first / merged.count),
        "pair_average": comparison(sums.pairs / sums.count, merged.pairs / merged.count),
    }
    report = {
        "sizes": sizes,
        "count_and_size_identical": merged.count == sums.count == n and merged.size == sums.size,
        "moments": moment_checks,
    }
    fit, supplied, dropped, _, groups, pred = joint
    try:
        other, other_supplied, other_dropped, limit, other_groups, other_pred = evaluate(
            merged, xt, blocks
        )
    except ValueError as exc:
        return report | {"passed": False, "error": str(exc)}
    identical = {
        "tree_identical": fit.tree == other.tree,
        "supplied_tree_identical": supplied.tree == other_supplied.tree,
        "dropped_identical": dropped == other_dropped,
        "groups_identical": groups == other_groups,
    }
    predictions = {arm: comparison(z, other_pred[arm]) for arm, z in pred.items()}
    return (
        report
        | identical
        | {
            "passed": (
                report["count_and_size_identical"]
                and all(identical.values())
                and all(
                    check["close"] for check in (*moment_checks.values(), *predictions.values())
                )
            ),
            "predictions": predictions,
            "group_threshold": limit,
            **({} if identical["tree_identical"] else {"merged_tree": other.tree}),
            **({} if identical["groups_identical"] else {"merged_groups": other_groups}),
        }
    )


def block_mask(widths):
    ids = torch.arange(len(widths))
    return ids[:, None] == ids.repeat_interleave(torch.tensor(widths))


def cell(x, y, xt, yt, blocks, loading, teacher_tree):
    sums = accumulate(x, y)
    assert sums.size == 821
    active = blocks & (loading != 0)
    true_groups = [tuple(row.nonzero().flatten().tolist()) for row in active]
    tensors = {"x_train": x, "y_train": y, "x_test": xt, "y_test": yt}
    row = {
        "n_train": len(x),
        "n_test": len(xt),
        "true_tree": teacher_tree,
        "true_support": active.any(dim=0).nonzero().flatten().tolist(),
        "true_active_groups": true_groups,
        "supplied_blocks": [block.nonzero().flatten().tolist() for block in blocks],
        "packed_moment_scalars": sums.size,
        "test_label_rms": yt.square().mean().sqrt().item(),
        "dataset_metadata": {
            "hash_format": "contiguous observed tensors: float64 raw, float32 processed",
            "raw_hashes": {k: old.sha256(v) for k, v in tensors.items()},
            "processed_hashes": {k: old.sha256(v.float()) for k, v in tensors.items()},
        },
    }
    try:
        joint = evaluate(sums, xt, blocks)
    except ValueError as exc:
        return row | {"fit_error": str(exc), "scores": None}
    fit, supplied, dropped, threshold, groups, pred = joint
    return row | {
        "fit": {
            "tree": fit.tree,
            "leaf_moments": fit.m.tolist(),
            "dropped_coordinates": dropped,
            "merge_ratios_postorder": [finite_number(r) for r in fit.ratios.values()],
        },
        "supplied_blocks_tree": supplied.tree,
        "estimated_groups": groups,
        "group_threshold": threshold,
        "recovery": recovery(fit.tree, groups, teacher_tree, true_groups),
        "scores": {
            arm: {
                "test_r2": finite_number(old.r2(z, yt)),
                "test_output_rms": finite_number(z.square().mean().sqrt()),
                "nonfinite_predictions": int((~z.isfinite()).sum()),
            }
            for arm, z in pred.items()
        },
        "shards": shard_check(sums, joint, x, y, xt, blocks),
    }


def data(family, seed, n_train, n_val, n_test):
    if family == "signed_full_support":
        widths = DENSE_WIDTHS
        blocks = block_mask(widths)
        signs = 2 * torch.randint(2, (P,), generator=subrng(seed, "coordinate_signs")) - 1
        loading = signs.to(DTYPE) / torch.tensor(widths, dtype=DTYPE).sqrt().repeat_interleave(
            torch.tensor(widths)
        )
        x, xt = (
            torch.randn(
                (n, w.LEAVES, w.WIDTH), dtype=DTYPE, generator=subrng(seed, split, w.LEAVES)
            ).flatten(1)
            for n, split in ((n_train, "train"), (n_test, "test"))
        )
        h, ht = (z @ (blocks * loading).T for z in (x, xt))
        noise = 0.1 * torch.randn(
            n_train, dtype=DTYPE, generator=subrng(seed, "train_noise", w.LEAVES)
        )
    else:
        widths = LEGACY_WIDTHS
        blocks = block_mask(widths)
        (x, _), _, (xt, _), test_states, loading_hash = old.make_data(
            seed, w.LEAVES, n_train, n_val, n_test
        )
        h, noise = w.variant_inputs(seed, x, loading_hash)
        ht = test_states[0]
        x, xt = x.flatten(1), xt.flatten(1)
        d = torch.randn((w.LEAVES, 3), dtype=DTYPE, generator=subrng(seed, "task", w.LEAVES))
        d = 0.6 * torch.nn.functional.normalize(d, dim=1)
        loading = torch.cat(
            (torch.full_like(d[:, :1], 0.8), d, torch.zeros_like(d[:, :1])), dim=1
        ).flatten()
        assert old.sha256(loading) == loading_hash

    regular = family == "comb"
    name = "comb" if regular else "signed"
    _, tree, weights, gamma, gaps = next(
        spec
        for spec in uniform.target_specs(seed, regular=regular, signed=not regular)
        if spec[0] == name
    )
    y = gamma * uniform.target(h, tree, weights) + noise
    yt = gamma * uniform.target(ht, tree, weights)
    shuffle = torch.randperm(P, generator=subrng(seed, "coordinate_shuffle"))
    config = {
        "tree": tree,
        "weights_postorder": uniform.packed_weights(weights),
        "gamma": gamma,
        "gap_priorities": gaps,
        "block_widths": widths,
        "loading_unshuffled": loading.tolist(),
        "loading_sha256": old.sha256(loading),
        "population_degree2_projection_fraction": uniform.projection_fraction(tree, weights),
    }
    return (
        x[:, shuffle],
        y,
        xt[:, shuffle],
        yt,
        blocks[:, shuffle],
        loading[shuffle],
        shuffle,
        config,
    )


def population_check():
    bits = (torch.arange(128)[:, None] >> torch.arange(7)) & 1
    x = bits.to(DTYPE).mul_(2).sub_(1)
    a = x[:, 0] + 2 * x[:, 1]
    b = -x[:, 3]
    c = 2 * x[:, 4] - x[:, 5] + x[:, 6]
    left = 2 * a - b + 3 * a * b
    y = -left + 2 * c - left * c
    degree2 = -2 * a + b + 2 * c - 3 * a * b - 2 * a * c + b * c
    order = torch.tensor([0, 3, 4, 1, 5, 6, 2])
    x = x[:, order]
    blocks = block_mask((3, 1, 3))[:, order]
    sums = accumulate(x, y)
    joint = evaluate(sums, x, blocks)
    fit, _, dropped, _, groups, pred = joint
    assert dropped == [6]
    true_groups = [(0, 3), (1,), (2, 4, 5)]
    assert groups == true_groups
    expected_recovery = {
        "active_group_clade_fraction": 1.0,
        "proper_internal_clade_fraction": 1.0,
        "exact_clades": True,
        "estimated_partition_count": 3,
        "exact_partition": True,
        "pairwise_co_group_f1": 1.0,
    }
    assert recovery(fit.tree, groups, ((0, 1), 2), true_groups) == expected_recovery
    assert recovery((fit.tree, 6), [*groups, (6,)], ((0, 1), 2), true_groups) == expected_recovery
    for arm, z in pred.items():
        expected = degree2 if arm.endswith("degree2") else y
        torch.testing.assert_close(z, expected, rtol=0, atol=1e-12)
    assert shard_check(sums, joint, x, y, x, blocks)["passed"]

    for labels, reason in ((x[:, 0] * x[:, 1], "nonzero pair row"), (y * 0, "empty")):
        try:
            m, pairs = accumulate(x, labels).averages()
            infer(m, unpack(m, pairs))
        except ValueError as exc:
            assert reason in str(exc)
        else:
            raise AssertionError(f"expected rejection: {reason}")
    print(
        "population checks passed: null, singleton, clades, groups, predictions, and zero support"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate all families in memory")
    mode.add_argument("--out", type=Path, metavar="NEW.json", help="write the 240-cell pilot")
    args = parser.parse_args()
    if args.out is not None and args.out.suffix != ".json":
        parser.error("--out requires a new .json path")
    if args.out is not None:
        try:
            args.out.touch(exist_ok=False)
        except OSError as exc:
            parser.error(f"cannot reserve new output file: {exc}")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    sizes = (1000,) if args.check else shape.FRESH_SIZES
    val_n, test_n = (256, 1024) if args.check else (4000, 32000)
    provenance = {
        "code_identity": gate_code_identity(),
        "script_sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (
                __file__,
                uniform.__file__,
                shape.__file__,
                w.__file__,
                old.__file__,
                bank.__file__,
            )
        },
    }
    config = {
        "off_protocol": True,
        "train_sizes": sizes,
        "n_val_unused": val_n,
        "n_test": test_n,
        "coordinates": P,
        "dtype": str(DTYPE),
        "device": "cpu",
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "noise_std": 0.1,
        "chunk_size": w.CHUNK,
        "tie_tolerance": shape.TIE,
        "merge_rule": "mass-weighted squared external row difference",
        "group_cut_rule": "abs(r) * norm(m_L) * norm(m_R) <= "
        "sqrt((sum(m^2) + sum(M_packed^2)) * log(n) / n)",
        "shard_comparison_tolerance": {"atol": ATOL, "rtol": RTOL},
        "shuffle_stream": "coordinate_shuffle",
        "dense_loading_sign_stream": "coordinate_signs",
        "signed_weight_streams": ("uniform_magnitude", "uniform_sign"),
    }
    payload = {"metadata": provenance | {"config": config}, "rows": []}
    if args.check:
        population_check()
    else:
        write_atomic(args.out, payload)

    for family, seeds in FAMILIES.items():
        for seed in (999,) if args.check else seeds:
            x, y, xt, yt, blocks, loading, shuffle, teacher = data(
                family, seed, max(sizes), val_n, test_n
            )
            for n in sizes:
                row = cell(x[:n], y[:n], xt, yt, blocks, loading, teacher["tree"])
                row.update(
                    provenance, seed=seed, task=family, shuffle_seed=seed, shuffle=shuffle.tolist()
                )
                row["config"] = config | teacher
                row["dataset_metadata"]["loading_sha256"] = teacher["loading_sha256"]
                payload["rows"].append(row)
                if args.check:
                    assert row["scores"] is not None, row.get("fit_error")
                    assert row["shards"]["passed"], row["shards"]
                    assert all(s["test_r2"] is not None for s in row["scores"].values())
                    assert len(row["true_support"]) == (
                        P if family == "signed_full_support" else 32
                    )
                else:
                    write_atomic(args.out, payload)
                if row["scores"] is None:
                    print(f"{family} seed={seed} N={n} fit failed: {row['fit_error']}", flush=True)
                    continue
                scores = " ".join(
                    f"{arm}={r2:.4g}" if (r2 := score["test_r2"]) is not None else f"{arm}=failed"
                    for arm, score in row["scores"].items()
                )
                rec = row["recovery"]
                print(
                    f"{family} seed={seed} N={n} R² {scores} "
                    f"clades={rec['active_group_clade_fraction']:.2f}/"
                    f"{rec['proper_internal_clade_fraction']:.2f} "
                    f"groups={rec['estimated_partition_count']} F1={rec['pairwise_co_group_f1']:.2f}"
                    f"{'' if row['shards']['passed'] else ' SHARD_FAIL'}",
                    flush=True,
                )
    assert len(payload["rows"]) == (3 if args.check else 240)
    if args.check:
        json.loads(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
