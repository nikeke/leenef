"""Paired evidence and variance controls for the blind coordinate tree."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import coordinates as c
import torch
import uniform as u

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, subrng

BISECTIONS = 60
FRESH_SEEDS = range(850, 870)
FAMILIES = (*c.FAMILIES, "pure_product")
SINGLETONS = 1 << torch.arange(c.w.LEAVES)
MASKS = torch.arange(1 << c.w.LEAVES)
LEFT, RIGHT = ((MASKS[:, None] & MASKS) == 0).nonzero(as_tuple=True)
UNION = LEFT | RIGHT
LOW_DEGREE = (UNION[:, None] & SINGLETONS).count_nonzero(dim=1) <= 2
CONVOLUTION = (LEFT, RIGHT, UNION)
DEGREE2_CONVOLUTION = tuple(index[LOW_DEGREE] for index in CONVOLUTION)


@dataclass(frozen=True)
class Arm:
    fit: u.Fit
    ratio_factor: float = 1.0
    output_factor: float = 1.0
    linear_infeasible: bool = False
    variance_before: float | None = None


def variance_inputs(fit):
    values = fit.m.square().reshape(len(fit.m), -1).sum(dim=1).tolist()
    return (
        {i: values[i] for i in c.shape.leaves(fit.tree)},
        {node: r.item() for node, r in fit.ratios.items()},
    )


def root_variance(tree, powers, ratios, factor=1.0, *, degree2=False):
    state = powers.copy()
    quadratic = 0.0
    for node, r in ratios.items():
        a, b = (state[child] for child in node)
        q = factor * r if factor else 0.0
        interaction = q * q * a * b if q else 0.0
        state[node] = a + b
        if degree2:
            quadratic += interaction
        else:
            state[node] += interaction
    return state[tree] + quadratic


def budget(fit, bound):
    powers, ratios = variance_inputs(fit)
    linear = root_variance(fit.tree, powers, ratios, 0.0)
    before = root_variance(fit.tree, powers, ratios)
    infeasible = linear > bound
    output_factor = math.sqrt(bound / linear) if infeasible else 1.0
    if infeasible:
        factor = 0.0
    elif before <= bound:
        factor = 1.0
    else:
        factor, upper = 0.0, 1.0
        for _ in range(BISECTIONS):
            mid = (factor + upper) / 2
            if root_variance(fit.tree, powers, ratios, mid) <= bound:
                factor = mid
            else:
                upper = mid
    scaled = {
        node: r * factor if factor else torch.zeros_like(r) for node, r in fit.ratios.items()
    }
    return Arm(replace(fit, ratios=scaled), factor, output_factor, infeasible, before)


def evidence(fit, threshold):
    keep = {}
    for node, r in fit.ratios.items():
        i, j = u.cross_indices(node)
        strength = r.abs() * fit.m[i].norm() * fit.m[j].norm()
        keep[node] = bool(strength > threshold)
    ratios = {node: r if keep[node] else torch.zeros_like(r) for node, r in fit.ratios.items()}
    return replace(fit, ratios=ratios), keep


def variants(raw, threshold, bound):
    filtered, keep = evidence(raw, threshold)
    before = root_variance(raw.tree, *variance_inputs(raw))
    factor = math.sqrt(bound / before) if before > bound else 1.0
    arms = dict.fromkeys(("raw", "degree2", "direct_degree2"), Arm(raw))
    arms.update(
        output_cap=Arm(raw, output_factor=factor, variance_before=before),
        budget=budget(raw, bound),
        evidence=Arm(filtered, variance_before=before),
        combined=budget(filtered, bound),
    )
    return arms, keep


def fit_blind(sums, y2):
    m, pairs = sums.averages()
    matrix = c.unpack(m, pairs)
    raw, dropped = c.infer(m, matrix)
    pair_power = pairs @ pairs
    threshold = c.shape.finite(
        ((m @ m + pair_power) * (math.log(sums.count) / sums.count)).sqrt(), "group threshold"
    ).item()
    bound = c.shape.finite(y2 / sums.count, "training second moment").item()
    arms, keep = variants(raw, threshold, bound)
    return arms, keep, matrix, pair_power.item(), dropped, threshold, bound


def predictions(arms, x, matrix):
    raw = arms["raw"].fit
    z = x * raw.m
    full = c.full_prediction(raw, z)
    quadratic = c.degree2_predictions(raw, x, matrix)
    pred = {
        "raw": full,
        "degree2": quadratic["inferred_degree2"],
        "direct_degree2": quadratic["direct_degree2"],
        "output_cap": full * arms["output_cap"].output_factor,
    }
    for name in ("budget", "evidence", "combined"):
        arm = arms[name]
        pred[name] = c.full_prediction(arm.fit, z) * arm.output_factor
    if "supplied_blocks" in arms:
        fit = arms["supplied_blocks"].fit
        pred["supplied_blocks"] = c.full_prediction(fit, x @ fit.m.T)
    return pred


def polynomial(tree, overlaps, weights, *, degree2=False):
    # A product using two coordinates from the same teacher block has zero overlap.
    i, j, union = DEGREE2_CONVOLUTION if degree2 else CONVOLUTION
    leaves = overlaps.new_zeros((len(overlaps), len(MASKS)))
    leaves[:, SINGLETONS] = overlaps
    states = {k: leaves[k] for k in c.shape.leaves(tree)}
    for node, (a, b, r) in weights.items():
        left, right = (states.pop(child) for child in node)
        coeff = a * left + b * right
        if r:
            coeff.index_add_(0, union, r * (left[i] * right[j]))
        states[node] = coeff
    return states[tree]


def population_moments(name, arm, matrix, pair_power, axes, truth):
    fit = arm.fit
    if name == "direct_degree2":
        i, j = torch.triu_indices(len(axes), len(axes), offset=1)
        cross = (axes @ fit.m) @ truth[SINGLETONS]
        cross += (axes @ matrix @ axes.T)[i, j] @ truth[SINGLETONS[i] | SINGLETONS[j]]
        variance = (fit.m @ fit.m).item() + pair_power
    else:
        powers, ratios = variance_inputs(fit)
        overlaps = fit.m[:, None] * axes.T if fit.m.ndim == 1 else fit.m @ axes.T
        weights = {node: (1.0, 1.0, r) for node, r in ratios.items()}
        coefficients = polynomial(fit.tree, overlaps, weights, degree2=name == "degree2")
        cross = coefficients @ truth
        variance = root_variance(fit.tree, powers, ratios, degree2=name == "degree2")
    return variance * arm.output_factor**2, cross.item() * arm.output_factor


def teacher_polynomial(tree, weights, gamma):
    return gamma * polynomial(tree, torch.eye(c.w.LEAVES, dtype=DTYPE), weights)


def with_supplied(arms, matrix, blocks):
    try:
        fit = c.supplied_fit(arms["raw"].fit.m, matrix, blocks)
    except ValueError as exc:
        return arms, str(exc)
    return arms | {"supplied_blocks": Arm(fit)}, None


def shard_check(sums, y2, joint, pred, x, y, xt, blocks):
    n = len(y)
    sizes = (n // 5, n // 3, n - n // 5 - n // 3)
    ys = y.split(sizes)
    a, b, d = (c.accumulate(xs, zs) for xs, zs in zip(x.split(sizes), ys, strict=True))
    merged = a + b + d
    merged_y2 = sum(z @ z for z in ys)
    moments = {
        "first_sum": c.comparison(sums.first, merged.first),
        "pair_sum": c.comparison(sums.pairs, merged.pairs),
        "first_average": c.comparison(sums.first / n, merged.first / merged.count),
        "pair_average": c.comparison(sums.pairs / n, merged.pairs / merged.count),
        "y2_sum": c.comparison(y2, merged_y2),
    }
    report = {
        "sizes": sizes,
        "count_and_size_identical": merged.count == sums.count == n and merged.size == sums.size,
        "moments": moments,
    }
    try:
        other, other_keep, matrix, _, other_dropped, other_threshold, other_bound = fit_blind(
            merged, merged_y2
        )
    except ValueError as exc:
        return report | {"passed": False, "error": str(exc)}
    other, error = with_supplied(other, matrix, blocks)
    arms, keep, _, _, dropped, threshold, bound = joint
    tree = arms["raw"].fit.tree
    other_tree = other["raw"].fit.tree
    same = {
        "tree_identical": tree == other_tree,
        "dropped_identical": dropped == other_dropped,
        "groups_identical": c.linear_groups(arms["raw"].fit, threshold)
        == c.linear_groups(other["raw"].fit, other_threshold),
        "evidence_mask_identical": keep == other_keep,
        "arm_set_identical": arms.keys() == other.keys(),
        "supplied_tree_identical": (
            "supplied_blocks" in arms
            and "supplied_blocks" in other
            and arms["supplied_blocks"].fit.tree == other["supplied_blocks"].fit.tree
        ),
        "fallbacks_identical": all(
            arms[name].linear_infeasible == other[name].linear_infeasible
            for name in ("budget", "combined")
        ),
    }

    def compare_numbers(a, b):
        return c.comparison(torch.tensor(a, dtype=DTYPE), torch.tensor(b, dtype=DTYPE))

    diagnostics = {
        "threshold": compare_numbers(threshold, other_threshold),
        "B": compare_numbers(bound, other_bound),
    }
    for name in ("output_cap", "budget", "combined"):
        a, b = arms[name], other[name]
        diagnostics[f"{name}_ratio_factor"] = compare_numbers(a.ratio_factor, b.ratio_factor)
        diagnostics[f"{name}_output_factor"] = compare_numbers(a.output_factor, b.output_factor)
        diagnostics[f"{name}_variance_before"] = compare_numbers(
            a.variance_before, b.variance_before
        )
        diagnostics[f"{name}_variance_after"] = compare_numbers(
            root_variance(a.fit.tree, *variance_inputs(a.fit)) * a.output_factor**2,
            root_variance(b.fit.tree, *variance_inputs(b.fit)) * b.output_factor**2,
        )
    other_pred = predictions(other, xt, matrix)
    errors = {
        name: c.comparison(z, other_pred[name])
        if name in other_pred
        else {"close": False, "error": "merged prediction unavailable"}
        for name, z in pred.items()
    }
    return (
        report
        | same
        | {
            "passed": (
                report["count_and_size_identical"]
                and all(same.values())
                and all(
                    k["close"]
                    for k in (*moments.values(), *diagnostics.values(), *errors.values())
                )
            ),
            "diagnostics": diagnostics,
            "predictions": errors,
            **({"supplied_fit_error": error} if error is not None else {}),
            **({"merged_tree": other_tree} if tree != other_tree else {}),
            **({"merged_evidence_keep": list(other_keep.values())} if keep != other_keep else {}),
        }
    )


def cell(x, y, xt, yt, blocks, loading, truth, loading_hash):
    sums, y2 = c.accumulate(x, y), y @ y
    assert sums.size == 821
    tensors = {"x_train": x, "y_train": y, "x_test": xt, "y_test": yt}
    row = {
        "n_train": len(x),
        "n_test": len(xt),
        "packed_moment_scalars": sums.size,
        "additional_scalars": 1,
        "dataset_metadata": {
            "loading_sha256": loading_hash,
            "raw_hashes": {k: c.old.sha256(v) for k, v in tensors.items()},
            "processed_hashes": {k: c.old.sha256(v.float()) for k, v in tensors.items()},
        },
    }
    try:
        blind = fit_blind(sums, y2)
    except ValueError as exc:
        return row | {"fit_error": str(exc), "scores": None}
    arms, keep, matrix, pair_power, dropped, threshold, bound = blind
    arms, supplied_error = with_supplied(arms, matrix, blocks)
    pred = predictions(arms, xt, matrix)
    teacher_variance = (truth @ truth).item()
    axes = blocks * loading
    scores = {}
    for name, arm in arms.items():
        variance, cross = population_moments(name, arm, matrix, pair_power, axes, truth)
        scores[name] = {
            "test_r2": c.finite_number(c.old.r2(pred[name], yt)),
            "nonfinite_predictions": int((~pred[name].isfinite()).sum()),
            "population_r2": c.finite_number((2 * cross - variance) / teacher_variance),
            "population_cross_moment": c.finite_number(cross),
            "population_variance": c.finite_number(variance),
            "variance_before": c.finite_number(arm.variance_before)
            if arm.variance_before is not None
            else c.finite_number(variance),
            "ratio_factor": arm.ratio_factor,
            "output_factor": arm.output_factor,
            "linear_infeasible": arm.linear_infeasible,
            "nonzero_ratios": sum(bool(r) for r in arm.fit.ratios.values())
            if name != "direct_degree2"
            else None,
        }
    raw = arms["raw"].fit
    if supplied_error is not None:
        scores["supplied_blocks"] = {"error": supplied_error}
    return row | {
        "B": bound,
        "evidence_threshold": threshold,
        "teacher_variance": teacher_variance,
        "fit": {
            "tree": raw.tree,
            "leaf_moments": raw.m.tolist(),
            "merge_ratios_postorder": [c.finite_number(r) for r in raw.ratios.values()],
            "evidence_keep_postorder": list(keep.values()),
            "dropped_coordinates": dropped,
        },
        "scores": scores,
        "shards": shard_check(sums, y2, (arms, *blind[1:]), pred, x, y, xt, blocks),
    }


def product_data(seed, signed):
    x, _, xt, _, blocks, loading, shuffle, teacher = signed
    _, tree, weights, gamma, gaps = next(
        spec
        for spec in u.target_specs(seed, signed=True, regular=False)
        if spec[0] == "pure_product"
    )
    unshuffle = shuffle.argsort()
    legacy_axes = loading[unshuffle].view(c.w.LEAVES, c.w.WIDTH)
    h, ht = (
        (z[:, unshuffle].view(-1, c.w.LEAVES, c.w.WIDTH) * legacy_axes).sum(dim=-1)
        for z in (x, xt)
    )
    noise = 0.1 * torch.randn(
        len(x), dtype=DTYPE, generator=subrng(seed, "train_noise", c.w.LEAVES)
    )
    y = gamma * u.target(h, tree, weights) + noise
    yt = gamma * u.target(ht, tree, weights)
    teacher = teacher | {
        "tree": tree,
        "weights_postorder": u.packed_weights(weights),
        "gamma": gamma,
        "gap_priorities": gaps,
        "population_degree2_projection_fraction": u.projection_fraction(tree, weights),
    }
    return x, y, xt, yt, blocks, loading, shuffle, teacher


def teacher_weights(teacher):
    return {
        node: tuple(row["coefficients"])
        for node, row in zip(
            u.postorder(teacher["tree"]), teacher["weights_postorder"], strict=True
        )
    }


def population_check():
    bits = (torch.arange(1024)[:, None] >> torch.arange(10)) & 1
    x = bits.to(DTYPE) * 2 - 1
    axes = c.block_mask((2, 2, 1, 1, 1, 1, 1, 1)) * x.new_tensor(
        [0.6, 0.8, 5 / 13, -12 / 13, 1, 1, 1, 1, 1, 1]
    )
    _, teacher, weights, gamma, _ = next(u.target_specs(999, regular=False, signed=True))
    truth = teacher_polynomial(teacher, weights, gamma)
    y = gamma * u.target(x @ axes.T, teacher, weights)
    torch.testing.assert_close(truth.square().sum(), y.square().mean(), atol=1e-12, rtol=0)

    tree = (((0, 2), 1), ((3, 5), (4, (6, (7, (8, 9))))))
    m = x.new_tensor([0.3, -0.5, 0.6, 0.2, 0.4, -0.2, 0.7, 0.3, 0.4, -0.3])
    r = dict(
        zip(
            u.postorder(tree),
            x.new_tensor([0.1, 1.2, 0.0, 0.7, -1.1, 0.3, -0.7, 0.2, 1.7]),
            strict=True,
        )
    )
    fit = u.Fit(tree, m, r)
    pairs = torch.linspace(-0.2, 0.3, 45, dtype=DTYPE)
    matrix = c.unpack(m, pairs)
    power = (pairs @ pairs).item()
    threshold = (r[(0, 2)].abs() * m[[0]].norm() * m[[2]].norm()).item()
    low, raw = (root_variance(tree, *variance_inputs(fit), t) for t in (0.0, 1.0))
    binding = root_variance(tree, *variance_inputs(fit), 0.4)
    for bound in (2 * raw, binding, low / 2):
        arms, keep = variants(fit, threshold, bound)
        assert not keep[(0, 2)] and keep[((0, 2), 1)]
        assert arms["evidence"].fit.ratios[(0, 2)] == 0
        assert arms["evidence"].fit.ratios[((0, 2), 1)] == r[((0, 2), 1)]
        guarded = arms["budget"]
        expected = 1.0 if bound > raw else 0.4 if bound == binding else 0.0
        assert math.isclose(guarded.ratio_factor, expected, abs_tol=1e-14)
        assert guarded.linear_infeasible == (low > bound)
        assert guarded.fit.m is fit.m
        if bound == binding:
            assert root_variance(tree, *variance_inputs(guarded.fit)) <= bound
            assert root_variance(tree, *variance_inputs(fit), 0.4 + 1e-10) > bound
        if guarded.linear_infeasible:
            torch.testing.assert_close(
                c.full_prediction(guarded.fit, x * m) * guarded.output_factor,
                (x @ m) * math.sqrt(bound / low),
            )
        arms, error = with_supplied(arms, matrix, axes != 0)
        assert error is None
        pred = predictions(arms, x, matrix)
        if bound > raw:
            assert torch.equal(pred["raw"], pred["output_cap"])
            assert torch.equal(pred["raw"], pred["budget"])
            assert torch.equal(pred["evidence"], pred["combined"])
        if bound == binding:
            torch.testing.assert_close(pred["output_cap"], pred["raw"] * math.sqrt(bound / raw))
        for name, arm in arms.items():
            z = pred[name]
            variance, cross = population_moments(name, arm, matrix, power, axes, truth)
            assert math.isclose(variance, z.square().mean().item(), abs_tol=1e-12), name
            assert math.isclose(cross, (z @ y).item() / len(x), abs_tol=1e-12), name
            assert math.isclose(
                (2 * cross - variance) / (truth @ truth).item(), c.old.r2(z, y), abs_tol=1e-12
            ), name
            if name in ("output_cap", "budget", "combined"):
                assert variance <= bound * (1 + 1e-14)
    scaled = Arm(fit, output_factor=-1.7)
    var, cross = population_moments("raw", scaled, matrix, power, axes, truth)
    z = -1.7 * c.full_prediction(fit, x * m)
    assert math.isclose(var, z.square().mean().item(), abs_tol=1e-12)
    assert math.isclose(cross, (z @ y).item() / len(x), abs_tol=1e-12)
    print("Exact cube checks passed for all arms, masking, and the three budget cases.")


def homogeneity_check(x, y, xt, blocks):
    factor = -1.7
    results = []
    for labels in (y, factor * y):
        arms, keep, matrix, *_ = fit_blind(c.accumulate(x, labels), labels @ labels)
        arms, error = with_supplied(arms, matrix, blocks)
        assert error is None
        results.append((arms, keep, predictions(arms, xt, matrix)))
    (arms, keep, pred), (scaled, scaled_keep, scaled_pred) = results
    assert keep == scaled_keep and arms["raw"].fit.tree == scaled["raw"].fit.tree
    for name, arm in arms.items():
        assert arm.linear_infeasible == scaled[name].linear_infeasible
        for key in ("ratio_factor", "output_factor"):
            assert math.isclose(getattr(arm, key), getattr(scaled[name], key), abs_tol=1e-12)
        torch.testing.assert_close(scaled_pred[name], factor * pred[name], atol=1e-8, rtol=1e-9)


def archived_check():
    archive = json.loads(Path(__file__).with_name("coordinates.json").read_text())
    row = next(r for r in archive["rows"] if r["seed"] == 832 and r["n_train"] == 4000)
    x, y, xt, yt, _, _, _, teacher = c.data("signed_full_support", 832, 4000, 4000, 32000)
    sums = c.accumulate(x, y)
    m, pairs = sums.averages()
    fit, _ = c.infer(m, c.unpack(m, pairs))
    score = c.old.r2(c.full_prediction(fit, xt * m), yt)
    assert math.isclose(score, row["scores"]["inferred"]["test_r2"], abs_tol=1e-6, rel_tol=0)
    variance_ratio = root_variance(fit.tree, *variance_inputs(fit)) / teacher["gamma"] ** 2
    assert math.isclose(variance_ratio, 6132, abs_tol=1)
    print(
        f"Archived seed 832 reproduced: raw test R²={score:.3f}, variance/gamma²={variance_ratio:.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate all families in memory")
    mode.add_argument("--out", type=Path, metavar="NEW.json", help="write the 560-cell pilot")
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
    sizes = (1000,) if args.check else c.shape.FRESH_SIZES
    val_n, test_n = (256, 1024) if args.check else (4000, 32000)
    identity = gate_code_identity()
    dependencies = (c, u, c.shape, c.w, c.old, c.bank)
    payload = {
        "metadata": {
            "code_identity": identity,
            "script_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in map(Path, (__file__, *(module.__file__ for module in dependencies)))
            },
            "config": {
                "off_protocol": True,
                "train_sizes": sizes,
                "n_val_unused": val_n,
                "n_test": test_n,
                "coordinates": c.P,
                "dtype": str(DTYPE),
                "device": "cpu",
                "torch_version": torch.__version__,
                "threads": 4,
                "interop_threads": 4,
                "noise_std": 0.1,
                "chunk_size": c.w.CHUNK,
                "tie_tolerance": c.shape.TIE,
                "merge_rule": "mass-weighted squared external row difference",
                "budget_bisections": BISECTIONS,
                "budget": "uncentered training second moment",
                "evidence": "abs(r) * norm(m_L) * norm(m_R) > "
                "sqrt((sum(m^2) + sum(M_packed^2)) * log(n) / n)",
                "shard_comparison_tolerance": {"atol": c.ATOL, "rtol": c.RTOL},
                "hash_format": "contiguous observed tensors: float64 raw, float32 processed",
                "shuffle_stream": "coordinate_shuffle",
                "dense_loading_sign_stream": "coordinate_signs",
                "signed_weight_streams": ("uniform_magnitude", "uniform_sign"),
                "train_noise_stream": "train_noise",
            },
        },
        "datasets": {},
        "rows": [],
    }
    if args.check:
        population_check()
        archived_check()
        plan = [(family, 999, "check") for family in FAMILIES]
    else:
        write_atomic(args.out, payload)
        plan = [
            (family, seed, "replay") for family, seeds in c.FAMILIES.items() for seed in seeds
        ] + [(family, seed, "fresh") for seed in FRESH_SEEDS for family in FAMILIES]

    signed = None
    for family, seed, cohort in plan:
        if family == "pure_product":
            assert signed is not None and signed[0] == seed
            bundle = product_data(seed, signed[1])
            signed = None
        else:
            bundle = c.data(family, seed, max(sizes), val_n, test_n)
            if family == "signed" and cohort != "replay":
                signed = seed, bundle
        x, y, xt, yt, blocks, loading, shuffle, teacher = bundle
        truth = teacher_polynomial(teacher["tree"], teacher_weights(teacher), teacher["gamma"])
        key = f"{family}:{seed}"
        payload["datasets"][key] = {
            "teacher": teacher,
            "shuffle_seed": seed,
            "shuffle": shuffle.tolist(),
        }
        if args.check and family == "signed":
            homogeneity_check(x, y, xt, blocks)
        if args.check and family == "pure_product":
            (original, _), _, _, test_states, loading_hash = c.old.make_data(
                seed, c.w.LEAVES, max(sizes), val_n, test_n
            )
            h, noise = c.w.variant_inputs(seed, original, loading_hash)
            weights = teacher_weights(teacher)
            t, gamma = teacher["tree"], teacher["gamma"]
            torch.testing.assert_close(y, gamma * u.target(h, t, weights) + noise, atol=0, rtol=0)
            torch.testing.assert_close(
                yt, gamma * u.target(test_states[0], t, weights), atol=0, rtol=0
            )
        for n in sizes:
            row = cell(x[:n], y[:n], xt, yt, blocks, loading, truth, teacher["loading_sha256"])
            row.update(code_identity=identity, seed=seed, task=family, cohort=cohort, dataset=key)
            payload["rows"].append(row)
            if row["scores"] is None:
                print(f"{key} N={n} fit failed: {row['fit_error']}", flush=True)
            else:
                scores = " ".join(
                    f"{arm}={r2:.4g}"
                    if (r2 := score.get("test_r2")) is not None
                    else f"{arm}=failed"
                    for arm, score in row["scores"].items()
                )
                shard = "" if row["shards"]["passed"] else " SHARD_FAIL"
                print(f"{key} N={n} test R² {scores}{shard}", flush=True)
            if args.check:
                assert row["scores"] is not None, row.get("fit_error")
                assert row["shards"]["passed"], row["shards"]
                assert all(
                    score["test_r2"] is not None and score["population_r2"] is not None
                    for score in row["scores"].values()
                )
                assert row["scores"]["combined"]["population_variance"] <= row["B"] * (1 + 1e-14)
                assert row["scores"]["evidence"]["nonzero_ratios"] == sum(
                    row["fit"]["evidence_keep_postorder"]
                )
        if not args.check:
            write_atomic(args.out, payload)
    assert len(payload["rows"]) == (4 if args.check else 560)
    if args.check:
        json.loads(json.dumps(payload, allow_nan=False))
        signed_row, pure_row = payload["rows"][1], payload["rows"][-1]
        for kind in ("raw_hashes", "processed_hashes"):
            a, b = (row["dataset_metadata"][kind] for row in (signed_row, pure_row))
            assert all(a[name] == b[name] for name in ("x_train", "x_test"))
            assert all(a[name] != b[name] for name in ("y_train", "y_test"))


if __name__ == "__main__":
    main()
