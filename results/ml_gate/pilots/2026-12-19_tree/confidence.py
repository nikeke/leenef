"""Compare quadratic and full-subtree replicate agreement on a fixed proposed tree."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import coordinates as c
import torch
import uniform as u
import variance as v
from torch import Tensor

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, subrng

FAMILIES = (*v.FAMILIES, "linear")
SEEDS = range(870, 890)
REPLICAS = 4
KINDS = ("degree2", "full")
HOLDOUT = (1, 3, 5, 7)
FINITE = c.shape.finite


@dataclass(frozen=True)
class Bank:
    sums: u.Sums
    y2: Tensor

    def __add__(self, other):
        return Bank(self.sums + other.sums, self.y2 + other.y2)

    def bound(self):
        if self.sums.count <= 0:
            raise ValueError("empty moment bank")
        return FINITE(self.y2 / self.sums.count, "training second moment")


def accumulate(x, y, offset=0):
    def take(period, residue):
        subset = slice((residue - offset) % period, None, period)
        ys = y[subset]
        return Bank(c.accumulate(x[subset], ys), ys @ ys)

    return (take(2, 0), *(take(8, residue) for residue in HOLDOUT))


def forced_fit(tree, m, matrix, name):
    missing = [i for i in c.shape.leaves(tree) if m[i] == 0]
    if missing:
        raise ValueError(f"{name}: missing first-moment support at coordinates {missing}")
    ratios = {}
    for node in u.postorder(tree):
        i, j = u.cross_indices(node)
        a, b = m[i], m[j]
        denom = FINITE((a @ a) * (b @ b), f"{name} ratio denominator")
        if denom <= 0:
            raise ValueError(f"{name}: vanished first-moment mass at {node}")
        ratios[node] = FINITE((a @ matrix[i[:, None], j] @ b) / denom, f"{name} ratio")
    return u.Fit(tree, m, ratios)


def ratios_of(fit):
    return FINITE(torch.stack(tuple(fit.ratios.values())), "postorder ratios")


def raw_grams(tree, moments, ratios):
    # Each small matrix holds all 16 fold pairs. Only uncapped states propagate.
    leaves = c.shape.leaves(tree)
    leaf_grams = moments.T.unsqueeze(2) * moments.T.unsqueeze(1)
    linear = {i: leaf_grams[i] for i in leaves}
    full = linear.copy()
    increments = []
    for (left, right), r in zip(u.postorder(tree), ratios, strict=True):
        outer = r[:, None] * r
        a, b = linear.pop(left), linear.pop(right)
        p, q = full.pop(left), full.pop(right)
        quadratic, interaction = outer * a * b, outer * p * q
        linear[(left, right)] = a + b
        full[(left, right)] = FINITE(p + q + interaction, "recursive state Gram")
        increments.append(torch.stack((quadratic, interaction)))
    return FINITE(torch.stack(increments), "raw increment Grams")


def cap_grams(grams, bounds):
    FINITE(bounds, "replica budgets")
    diagonal = grams.diagonal(dim1=-2, dim2=-1).clamp_min(0)
    capped = diagonal > bounds
    # Use separate square roots so B / J_aa cannot underflow before taking its root.
    factors = torch.where(capped, bounds, 1).sqrt() / torch.where(capped, diagonal, 1).sqrt()
    grams = grams * factors.unsqueeze(-1) * factors.unsqueeze(-2)
    return FINITE(grams, "capped increment Grams"), capped.sum(-1)


def agreement(grams):
    off_diagonal = ~torch.eye(REPLICAS, dtype=torch.bool)
    d = grams.diagonal(dim1=-2, dim2=-1).mean(-1)
    s = grams[..., off_diagonal].mean(-1)
    FINITE(torch.stack((d, s)), "agreement moments")
    signal = s.clamp_min(0)
    noise = (d / REPLICAS - s / REPLICAS).clamp_min(0)
    denom = FINITE(signal + noise, "agreement denominator")
    rho = signal / torch.where(denom > 0, denom, 1)
    return {"D": d, "S": s, "rho": FINITE(rho.clamp(0, 1), "agreement shrinkage")}


def confidence(tree, evidence):
    fits = []
    for index, bank in enumerate(evidence, start=1):
        m, pairs = bank.sums.averages()
        fits.append(forced_fit(tree, m, c.unpack(m, pairs), f"evidence fold {index}"))
    bounds = torch.stack([b.bound() for b in evidence])
    moments = torch.stack([f.m for f in fits])
    ratios = torch.stack([ratios_of(f) for f in fits], dim=1)
    grams, counts = cap_grams(raw_grams(tree, moments, ratios), bounds)
    return agreement(grams) | {"capped_diagonals": counts}, bounds


def pool(banks):
    return sum(banks[1:], banks[0])


@dataclass(frozen=True)
class FitResult:
    proposal: u.Fit
    pooled: u.Fit
    proposal_keep: dict
    pooled_keep: dict
    diagnostics: dict
    evidence_bounds: Tensor
    arms: dict
    matrix: Tensor
    pair_power: float
    threshold: float
    bound: float


def fit(banks):
    a, *evidence = banks
    m, pairs = a.sums.averages()
    proposed, missing = c.infer(m, c.unpack(m, pairs))
    if missing:
        raise ValueError(f"proposal: missing first-moment support at coordinates {missing}")
    ratios_of(proposed)
    pooled = pool(banks)
    reference, reference_keep, matrix, pair_power, _, threshold, bound = v.fit_blind(
        pooled.sums, pooled.y2
    )
    raw = reference["raw"].fit
    proposal = forced_fit(proposed.tree, raw.m, matrix, "pooled proposal")
    diagnostics, bounds = confidence(proposal.tree, evidence)
    proposal_arms, keep = v.variants(proposal, threshold, bound)
    arms = {
        "pooled_combined": reference["combined"],
        "direct_degree2": reference["direct_degree2"],
        "proposal_budget": proposal_arms["budget"],
        "proposal_combined": proposal_arms["combined"],
    }
    for suffix, rho in zip(("2", "_full"), diagnostics["rho"].unbind(1), strict=True):
        shrunk = {
            node: r * lam for (node, r), lam in zip(proposal.ratios.items(), rho, strict=True)
        }
        arms[f"soft{suffix}"] = v.budget(replace(proposal, ratios=shrunk), bound)
        hard = {node: r if keep[node] else torch.zeros_like(r) for node, r in shrunk.items()}
        arms[f"hard_soft{suffix}"] = v.budget(replace(proposal, ratios=hard), bound)
    return FitResult(
        proposal,
        raw,
        keep,
        reference_keep,
        diagnostics,
        bounds,
        arms,
        matrix,
        pair_power,
        threshold,
        bound,
    )


def predict(result, x):
    z = x * result.pooled.m
    pred = {}
    for name, arm in result.arms.items():
        if name == "direct_degree2":
            value = z.sum(1) + ((x @ result.matrix.triu(1)) * x).sum(1)
        else:
            value = c.full_prediction(arm.fit, z) * arm.output_factor
        pred[name] = FINITE(value, f"{name} predictions")
    return pred


def close(a, b, name="", *, atol=c.ATOL, rtol=c.RTOL):
    a, b = (torch.as_tensor(z, dtype=DTYPE) for z in (a, b))
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=lambda msg: f"{name}: {msg}")
    return (a - b).abs().max().item()


def compare_fits(a, b, pred_a, pred_b, scale=1.0):
    assert a.pooled.tree == b.pooled.tree and a.proposal.tree == b.proposal.tree, "trees differ"
    assert a.pooled_keep == b.pooled_keep and a.proposal_keep == b.proposal_keep, "masks differ"
    assert a.arms.keys() == b.arms.keys()
    power = scale * scale
    close(b.pooled.m, scale * a.pooled.m, "pooled moments")
    close(ratios_of(b.pooled), ratios_of(a.pooled) / scale, "pooled raw ratios")
    close(ratios_of(b.proposal), ratios_of(a.proposal) / scale, "proposal raw ratios")
    close(b.evidence_bounds, power * a.evidence_bounds, "evidence budgets")
    close(b.bound, power * a.bound, "pooled budget")
    close(b.threshold, abs(scale) * a.threshold, "evidence threshold")
    for key in ("D", "S", "rho"):
        close(b.diagnostics[key], a.diagnostics[key] * (power if key != "rho" else 1), key)
    assert torch.equal(a.diagnostics["capped_diagonals"], b.diagnostics["capped_diagonals"])
    for name, arm in a.arms.items():
        other = b.arms[name]
        assert arm.linear_infeasible == other.linear_infeasible, name
        close(other.ratio_factor, arm.ratio_factor, f"{name} contraction")
        close(other.output_factor, arm.output_factor, f"{name} output factor")
        close(ratios_of(other.fit), ratios_of(arm.fit) / scale, f"{name} fitted ratios")
        if arm.variance_before is not None:
            close(
                other.variance_before, power * arm.variance_before, f"{name} pre-budget variance"
            )
    return {name: close(pred_b[name], scale * pred, name) for name, pred in pred_a.items()}


def shard_check(banks, result, pred, x, y, xt):
    n = len(y)
    sizes = (n // 5, n // 3, n - n // 5 - n // 3)
    offsets = (0, sizes[0], sum(sizes[:2]))
    shards = [
        accumulate(xs, ys, offset)
        for xs, ys, offset in zip(x.split(sizes), y.split(sizes), offsets, strict=True)
    ]
    merged = tuple(pool(parts) for parts in zip(*shards, strict=True))
    errors = []
    for a, b in zip(banks, merged, strict=True):
        assert a.sums.count == b.sums.count and a.sums.size == b.sums.size, "bank sizes differ"
        errors.append(
            max(
                close(a.sums.first, b.sums.first, "sharded first sums"),
                close(a.sums.pairs, b.sums.pairs, "sharded pair sums"),
                close(a.y2, b.y2, "sharded squared-label sum"),
            )
        )
    other = fit(merged)
    return {
        "sizes": sizes,
        "passed": True,
        "bank_max_abs_errors": errors,
        "prediction_max_abs_errors": compare_fits(result, other, pred, predict(other, xt)),
    }


def linear_data(seed, signed):
    x, _, xt, _, blocks, loading, shuffle, teacher = signed
    weights = {}
    for node, (a, b, _) in v.teacher_weights(teacher).items():
        norm = math.hypot(a, b)
        weights[node] = (a / norm, b / norm, 0.0)
    tree, gamma = teacher["tree"], teacher["gamma"]
    unshuffle = shuffle.argsort()
    axes = loading[unshuffle].view(c.w.LEAVES, c.w.WIDTH)
    h, ht = ((z[:, unshuffle].view(-1, c.w.LEAVES, c.w.WIDTH) * axes).sum(-1) for z in (x, xt))
    noise = 0.1 * torch.randn(
        len(x), dtype=DTYPE, generator=subrng(seed, "train_noise", c.w.LEAVES)
    )
    config = teacher | {
        "weights_postorder": u.packed_weights(weights),
        "population_degree2_projection_fraction": u.projection_fraction(tree, weights),
    }
    y = gamma * u.target(h, tree, weights) + noise
    yt = gamma * u.target(ht, tree, weights)
    return x, y, xt, yt, blocks, loading, shuffle, config


def score(result, pred, yt, axes, truth):
    teacher_variance = (truth @ truth).item()
    if not math.isfinite(teacher_variance) or teacher_variance <= 0:
        raise ValueError("invalid teacher population variance")
    scores = {}
    for name, arm in result.arms.items():
        variance, cross = v.population_moments(
            name, arm, result.matrix, result.pair_power, axes, truth
        )
        metrics = {
            "test_r2": c.old.r2(pred[name], yt),
            "population_r2": (2 * cross - variance) / teacher_variance,
            "population_cross_moment": cross,
            "population_variance": variance,
            "variance_before": variance if arm.variance_before is None else arm.variance_before,
            "ratio_factor": arm.ratio_factor,
            "output_factor": arm.output_factor,
            "linear_infeasible": arm.linear_infeasible,
        }
        if not all(math.isfinite(z) for z in metrics.values()):
            raise ValueError(f"nonfinite {name} score or budget diagnostic")
        scores[name] = metrics
    return scores, teacher_variance


def cell(x, y, xt, yt, axes, truth, loading_hash, *, check):
    banks = accumulate(x, y)
    n = len(y)
    counts = [b.sums.count for b in banks]
    assert n % 8 == 0 and counts == [n // 2, *([n // 8] * REPLICAS)]
    assert all(b.sums.size + 1 == 822 for b in banks)
    result = fit(banks)
    pred = predict(result, xt)
    scores, teacher_variance = score(result, pred, yt, axes, truth)
    if check:
        helper_checks(banks, result, pred, x, y, xt)
        for name, metrics in scores.items():
            if name != "direct_degree2":
                assert metrics["population_variance"] <= result.bound * (1 + 1e-14), name
    tensors = {"x_train": x, "y_train": y, "x_test": xt, "y_test": yt}
    return {
        "n_train": n,
        "n_test": len(xt),
        "bank_counts": counts,
        "B": result.bound,
        "evidence_B": result.evidence_bounds.tolist(),
        "evidence_threshold": result.threshold,
        "teacher_variance": teacher_variance,
        "pooled_leaf_moments": result.pooled.m.tolist(),
        "pooled_tree": result.pooled.tree,
        "pooled_evidence_keep_postorder": list(result.pooled_keep.values()),
        "proposal": {
            "tree": result.proposal.tree,
            "pooled_ratios_postorder": ratios_of(result.proposal).tolist(),
            "evidence_keep_postorder": list(result.proposal_keep.values()),
            "replicate_agreement_postorder": {
                kind: {key: values[:, i].tolist() for key, values in result.diagnostics.items()}
                for i, kind in enumerate(KINDS)
            },
        },
        "scores": scores,
        "dataset_metadata": {
            "loading_sha256": loading_hash,
            "raw_hashes": {k: c.old.sha256(z) for k, z in tensors.items()},
            "processed_hashes": {k: c.old.sha256(z.float()) for k, z in tensors.items()},
        },
        "shards": shard_check(banks, result, pred, x, y, xt),
    }


def helper_checks(banks, result, pred, x, y, xt):
    for bank, indices in zip(
        banks, (slice(0, None, 2), *(slice(i, None, 8) for i in HOLDOUT)), strict=True
    ):
        expected = c.accumulate(x[indices], y[indices])
        close(bank.sums.first, expected.first, "bank first sums", atol=0, rtol=0)
        close(bank.sums.pairs, expected.pairs, "bank pair sums", atol=0, rtol=0)
    ref, keep, matrix, _, _, _, _ = v.fit_blind(c.accumulate(x, y), y @ y)
    expected = v.predictions(ref, xt, matrix)
    assert ref["raw"].fit.tree == result.pooled.tree and keep == result.pooled_keep
    close(pred["pooled_combined"], expected["combined"], "old combined")
    close(pred["direct_degree2"], expected["direct_degree2"], "old direct degree two")
    unfiltered = v.budget(result.proposal, result.bound)
    close(
        pred["proposal_budget"],
        c.full_prediction(unfiltered.fit, xt * result.pooled.m) * unfiltered.output_factor,
        "same-tree budget without filtering",
    )
    for bank in (pool(banks), *banks[1:]):
        m, pairs = bank.sums.averages()
        matrix = c.unpack(m, pairs)
        tree = result.proposal.tree
        side = c.shape.Side(
            tuple(range(len(m))), m.sign()[:, None], m.abs(), matrix / (m[:, None] * m)
        )
        reconstructed = u.reconstruct(m, side, tree)
        forced = forced_fit(tree, m, matrix, "check")
        close(ratios_of(forced), ratios_of(reconstructed), "forced reconstruction")
        close(
            c.full_prediction(forced, xt * m),
            c.full_prediction(reconstructed, xt * m),
            "forced prediction",
        )
    altered = y.clone()
    altered[::2] *= -2
    alternate = accumulate(x, altered)
    assert not torch.equal(banks[0].sums.first, alternate[0].sums.first)
    fixed, bounds = confidence(result.proposal.tree, alternate[1:])
    close(bounds, result.evidence_bounds, "independent budgets", atol=0, rtol=0)
    for name, values in fixed.items():
        close(values, result.diagnostics[name], f"independent {name}", atol=0, rtol=0)


def gram_check():
    tree = (((0, 1), 2), (3, 4))
    m = (
        torch.tensor(
            [[1, -2, 1, 1, 2], [2, 1, -1, 2, 1], [-1, 1, 2, -1, 1], [1, 2, 1, 2, -1]],
            dtype=DTYPE,
        )
        / 2
    )
    ratios = m.new_tensor([[1, -2, 0.5, 2], [2, 1, -2, 1], [-1, 2, 1, 0.5], [2, -1, 1, -2]])
    bits = (torch.arange(32)[:, None] >> torch.arange(5)) & 1
    z = (bits.to(DTYPE) * 2 - 1)[:, None, :] * m
    states = dict(enumerate(z.unbind(-1)))
    increments = []
    for (left, right), r in zip(u.postorder(tree), ratios, strict=True):
        a, b = states[left], states[right]
        linear_a, linear_b = (z[..., c.shape.leaves(t)].sum(-1) for t in (left, right))
        interaction = r * a * b
        states[(left, right)] = a + b + interaction
        increments.append(torch.stack((r * linear_a * linear_b, interaction)))
    explicit = torch.stack(increments)
    exact = explicit.transpose(-1, -2) @ explicit / len(z)
    raw = raw_grams(tree, m, ratios)
    assert (exact < 0).any() and not torch.equal(exact[-1, 0], exact[-1, 1])
    close(raw, exact, "exact raw Grams", atol=1e-12, rtol=0)
    bounds = m.new_tensor([0.03, 0.4, 100, 0.0])
    capped, counts = cap_grams(raw, bounds)
    norms = explicit.square().mean(-2).sqrt()
    scales = torch.where(norms > 0, (bounds.sqrt() / norms).clamp_max(1), 1)
    scaled = explicit * scales.unsqueeze(-2)
    exact = scaled.transpose(-1, -2) @ scaled / len(z)
    close(capped, exact, "exact capped Grams", atol=1e-12, rtol=0)
    assert (counts > 0).all() and (counts < REPLICAS).all() and (capped < 0).any()
    assert torch.equal(counts, (scales < 1).sum(-1))
    diag = exact.diagonal(dim1=-2, dim2=-1)
    d = diag.mean(-1)
    s = (exact.sum((-1, -2)) - diag.sum(-1)) / 12
    signal = s.clamp_min(0)
    denom = signal + (d - s).clamp_min(0) / REPLICAS
    for key, value in {"D": d, "S": s, "rho": signal / denom}.items():
        close(agreement(capped)[key], value, f"cubature {key}", atol=1e-12, rtol=0)
    vectors = m.new_tensor([[1, 1, 1, 1], [1, -1, 1, -1], [0, 0, 0, 0]])
    cases, counts = cap_grams(vectors.unsqueeze(-1) * vectors.unsqueeze(-2), m.new_zeros(4) + 1)
    assert not counts.any()
    check = agreement(cases)
    close(check["rho"], [1, 0, 0], "identical, cancelling and zero replicates", atol=0, rtol=0)
    try:
        forced_fit((0, 1), m.new_tensor([0, 1]), m.new_zeros(2, 2), "check")
    except ValueError as exc:
        assert "missing first-moment support" in str(exc)
    else:
        raise AssertionError("an unsupported forced tree must be rejected")
    print("Exact cubature, agreement edge cases, and missing support checks passed.", flush=True)


def paired_check(seed, signed, product, linear):
    x, _, xt, _, blocks, loading, _, teacher = signed
    axes = blocks * loading
    h = x @ axes.T
    noise = 0.1 * torch.randn(
        len(x), dtype=DTYPE, generator=subrng(seed, "train_noise", c.w.LEAVES)
    )
    for bundle in (signed, product, linear):
        other_x, y, other_xt, yt, mask, loads, shuffle, config = bundle
        assert all(
            torch.equal(a, b)
            for a, b in zip(
                (x, xt, blocks, loading, signed[6]),
                (other_x, other_xt, mask, loads, shuffle),
                strict=True,
            )
        )
        assert (config["tree"], config["gamma"]) == (teacher["tree"], teacher["gamma"])
        weights = v.teacher_weights(config)
        tree, gamma = config["tree"], config["gamma"]
        close(y, gamma * u.target(h, tree, weights) + noise, "paired noise", atol=1e-12, rtol=0)
        close(yt, gamma * u.target(xt @ axes.T, tree, weights), "clean test", atol=1e-12, rtol=0)
    weights = v.teacher_weights(linear[-1])
    assert all(q == 0 for _, _, q in weights.values())
    ab = xt.new_tensor(list(v.teacher_weights(teacher).values()))[:, :2]
    close(
        [q[:2] for q in weights.values()],
        torch.nn.functional.normalize(ab, dim=1),
        "normalized signed linear weights",
        atol=1e-14,
        rtol=0,
    )
    truth = v.teacher_polynomial(tree, weights, gamma)
    assert truth.count_nonzero() == len(v.SINGLETONS)
    close(truth @ truth, gamma**2, "linear teacher variance", atol=1e-12)
    close(linear[3], (xt @ axes.T) @ truth[v.SINGLETONS], "linear identity", atol=1e-12)
    assert all(not torch.equal(z[1], signed[1]) for z in (product, linear))
    assert all(not torch.equal(z[3], signed[3]) for z in (product, linear))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate all families in memory")
    mode.add_argument("--out", type=Path, metavar="NEW.json", help="write the 400-cell pilot")
    args = parser.parse_args()
    if args.out is not None:
        if args.out.suffix != ".json":
            parser.error("--out requires a new .json path")
        try:
            args.out.touch(exist_ok=False)
        except OSError as exc:
            parser.error(f"cannot reserve new output file: {exc}")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    sizes = (1024,) if args.check else c.shape.FRESH_SIZES
    val_n, test_n = (4000, 1024 if args.check else 32000)
    seeds = (999,) if args.check else SEEDS
    identity = gate_code_identity()
    deps = (c, u, v, c.shape, c.w, c.old, c.bank)
    config = {
        "off_protocol": True,
        "families": FAMILIES,
        "seeds": list(seeds),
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
        "budget_bisections": v.BISECTIONS,
        "budget": "uncentered training second moment",
        "evidence": "abs(r) * norm(m_L) * norm(m_R) > "
        "sqrt((sum(m^2) + sum(M_packed^2)) * log(n) / n)",
        "bank_split": "original zero-based IDs: even A, mod 8 residues 1,3,5,7 evidence",
        "packed_statistics_per_bank": 822,
        "packed_statistics_total": 5 * 822,
        "agreement": "S estimates the squared norm of the expected capped replicate given "
        "the topology, not true signal; rho is a heuristic transfer to pooled ratios",
        "shard_comparison_tolerance": {"atol": c.ATOL, "rtol": c.RTOL},
        "hash_format": "contiguous observed tensors: float64 raw, float32 processed",
        "shuffle_stream": "coordinate_shuffle",
        "dense_loading_sign_stream": "coordinate_signs",
        "signed_weight_streams": ("uniform_magnitude", "uniform_sign"),
        "train_noise_stream": "train_noise",
    }
    payload = {
        "metadata": {
            "code_identity": identity,
            "script_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in map(Path, (__file__, *(module.__file__ for module in deps)))
            },
            "config": config,
        },
        "datasets": {},
        "rows": [],
    }
    if args.check:
        gram_check()
    else:
        write_atomic(args.out, payload)

    for seed in seeds:
        signed = c.data("signed", seed, max(sizes), val_n, test_n)
        product, linear = v.product_data(seed, signed), linear_data(seed, signed)
        if args.check:
            paired_check(seed, signed, product, linear)
            x, y, xt, *_ = signed
            a, b = (fit(accumulate(x, ys)) for ys in (y, -1.7 * y))
            compare_fits(a, b, predict(a, xt), predict(b, xt), scale=-1.7)
        datasets = {"signed": signed, "pure_product": product, "linear": linear}
        for family in FAMILIES:
            bundle = datasets.get(family)
            if bundle is None:
                bundle = c.data(family, seed, max(sizes), val_n, test_n)
            x, y, xt, yt, blocks, loading, shuffle, teacher = bundle
            truth = v.teacher_polynomial(
                teacher["tree"], v.teacher_weights(teacher), teacher["gamma"]
            )
            key = f"{family}:{seed}"
            payload["datasets"][key] = {
                "teacher": teacher,
                "shuffle_seed": seed,
                "shuffle": shuffle.tolist(),
            }
            for n in sizes:
                try:
                    row = cell(
                        x[:n],
                        y[:n],
                        xt,
                        yt,
                        blocks * loading,
                        truth,
                        teacher["loading_sha256"],
                        check=args.check,
                    )
                except (ValueError, AssertionError) as exc:
                    raise RuntimeError(f"{key} N={n}: {exc}") from exc
                row.update(
                    code_identity=identity,
                    seed=seed,
                    task=family,
                    cohort="check" if args.check else "fresh",
                    dataset=key,
                )
                payload["rows"].append(row)
                scores = " ".join(f"{arm}={z['test_r2']:.4g}" for arm, z in row["scores"].items())
                print(f"{key} N={n} test R² {scores}", flush=True)
        if args.out is not None:
            write_atomic(args.out, payload)
    assert len(payload["rows"]) == (5 if args.check else 400)
    if args.check:
        json.dumps(payload, allow_nan=False)


if __name__ == "__main__":
    main()
