"""Infer an eight-leaf tree from a frozen moment bank; run by file path."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from itertools import combinations, permutations
from pathlib import Path

import bank
import pilot as old
import torch
from torch import Tensor

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, subrng

LEAVES, WIDTH = 8, 5
CHUNK = 4096
TIE = 1e-12
WEIGHTS = {
    "symmetric": ((1 / math.sqrt(3),) * 3,) * 2,
    "asymmetric": ((0.8, math.sqrt(0.32), 0.2), (0.5, 0.5, math.sqrt(0.5))),
    "exchangeable": (
        (1 / math.sqrt(3),) * 3,
        (math.sqrt(3) / math.sqrt(15), math.sqrt(3) / math.sqrt(15), 3 / math.sqrt(15)),
    ),
}
ARMS = ("inferred", "given_root", "true", "wrong_within_halves")
PAIRS = torch.tensor(list(combinations(range(LEAVES), 2)))
TRIPLE_KEYS = list(combinations(range(LEAVES), 3))
TRIPLES = torch.tensor(TRIPLE_KEYS)
TRIPLE_GROUPS = tuple(
    torch.tensor([TRIPLE_KEYS.index((i, j, k)) for i in range(j) for k in range(j + 1, LEAVES)])
    for j in range(1, LEAVES - 1)
)
SPLITS = torch.tensor(
    [
        ((0, *left), tuple(i for i in range(1, LEAVES) if i not in left))
        for left in combinations(range(1, LEAVES), 3)
    ]
)
EDGES = torch.tensor(list(combinations(range(4), 2)))
PAIRINGS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
WITHIN = torch.tensor(((0, 5), (1, 4), (2, 3)))
CROSS = torch.tensor([tuple(i for i in range(6) if i not in within) for within in WITHIN.tolist()])


@dataclass(frozen=True)
class Sums:
    count: int
    y2: Tensor
    pairs: Tensor
    triples: Tensor

    def __add__(self, other):
        return Sums(
            self.count + other.count,
            self.y2 + other.y2,
            self.pairs + other.pairs,
            self.triples + other.triples,
        )

    @property
    def size(self):
        return 2 + self.pairs.numel() + self.triples.numel()

    def unpack(self):
        m = self.pairs.new_zeros(LEAVES, LEAVES, WIDTH, WIDTH)
        i, j = PAIRS.T
        m[i, j], m[j, i] = self.pairs, self.pairs.mT
        t = self.triples.new_zeros(*(LEAVES,) * 3, *(WIDTH,) * 3)
        for p in permutations(range(3)):
            t[tuple(TRIPLES[:, i] for i in p)] = self.triples.permute(0, *(i + 1 for i in p))
        return m, t


def accumulate(x, y):
    pair_sums = x.new_zeros(len(PAIRS), WIDTH, WIDTH)
    triple_sums = x.new_zeros(len(TRIPLES), WIDTH, WIDTH, WIDTH)
    for xs, ys in zip(x.split(CHUNK), y.split(CHUNK), strict=True):
        flat = xs.flatten(1)
        weighted = ys[:, None] * flat
        cross = (flat.T @ weighted).reshape(LEAVES, WIDTH, LEAVES, WIDTH).transpose(1, 2)
        pair_sums += cross[PAIRS[:, 0], PAIRS[:, 1]]
        # Share the left products for all triples with the same middle leaf.
        for j, indices in enumerate(TRIPLE_GROUPS, start=1):
            left = xs[:, :j, :, None] * xs[:, j, None, None, :]
            both = left.flatten(1).T @ weighted[:, (j + 1) * WIDTH :]
            block = both.reshape(j, WIDTH, WIDTH, LEAVES - j - 1, WIDTH)
            triple_sums[indices] += block.permute(0, 3, 1, 2, 4).flatten(0, 1)
    return Sums(len(x), y @ y, pair_sums, triple_sums)


def cross_matrix(m, halves):
    left, right = halves.unbind(dim=-2)
    blocks = m[left[..., :, None], right[..., None, :]]
    return blocks.transpose(-3, -2).reshape(*left.shape[:-1], 4 * WIDTH, 4 * WIDTH)


def reblock(sums, dense, order):
    m, t = dense
    leaves = torch.tensor(order)
    halves = leaves.reshape(2, 4)
    blocks = []
    for nodes in (4, 2):
        left, right = leaves.reshape(nodes, 2, -1).unbind(dim=1)
        other = halves.flip(0).repeat_interleave(nodes // 2, dim=0)
        block = t[left[:, :, None, None], right[:, None, :, None], other[:, None, None, :]]
        width = left.shape[1] * WIDTH
        blocks.append(block.permute(0, 1, 4, 2, 5, 3, 6).reshape(nodes, width, width, 4 * WIDTH))
    return bank.Bank(sums.count, sums.y2, cross_matrix(m, halves), tuple(blocks))


@dataclass(frozen=True)
class Choice:
    index: int
    margin: float
    tied: bool
    scores: list[float]


def choose(scores, *, maximize=False):
    costs = -scores if maximize else scores
    best, runner = costs.sort().values[:2]
    margin = (runner - best).item()
    index = int(torch.where(costs - best <= TIE)[0][0])
    return Choice(index, margin, margin <= TIE, scores.tolist())


@dataclass(frozen=True)
class Grouping:
    order: tuple[int, ...]
    pairing: tuple[Choice, Choice]
    abs_baseline: tuple[Choice, Choice]


def group(dense, count, halves):
    matrix = cross_matrix(dense[0], halves) / count
    us, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    u, v = us[:, 0], vh[0]
    sign = u[u.abs().argmax()].sign()
    u, v = sign * u, sign * v
    m = torch.stack((matrix @ v, matrix.T @ u)).reshape(2, 4, WIDTH)
    d = bank.require_norm(m.norm(dim=-1), "leaf moment norm")
    unit_m = m / d[..., None]
    i, j = EDGES.T
    a, b = halves[:, i], halves[:, j]
    t = dense[1][a[..., None], b[..., None], halves.flip(0)[:, None, :]]
    probes = torch.stack((v, u)).reshape(2, 4, WIDTH)
    values = torch.einsum("heqabc,hea,heb,hqc->he", t / count, unit_m[:, i], unit_m[:, j], probes)
    cross_d = (d[:, i] * d[:, j])[:, CROSS]
    cross_t = values[:, CROSS]
    tau = (cross_d * cross_t).sum(dim=-1) / cross_d.square().sum(dim=-1)
    ssr = (cross_t - tau[..., None] * cross_d).square().sum(dim=-1)
    pairing = tuple(choose(s) for s in ssr)
    baseline = tuple(choose(s, maximize=True) for s in values.abs()[:, WITHIN].sum(dim=-1))
    order = tuple(
        half[i]
        for half, choice in zip(halves.tolist(), pairing, strict=True)
        for i in PAIRINGS[choice.index]
    )
    return Grouping(order, pairing, baseline)


def root_key(order):
    return tuple(sorted((tuple(sorted(order[:4])), tuple(sorted(order[4:])))))


def pair_key(order):
    return {tuple(sorted(order[i : i + 2])) for i in range(0, len(order), 2)}


def discover(dense, count, true_order):
    root = choose(
        torch.linalg.svdvals(cross_matrix(dense[0], SPLITS) / count)[:, 0], maximize=True
    )
    given = torch.tensor(root_key(true_order))
    selected = SPLITS[root.index]
    inferred = group(dense, count, selected)
    return root, inferred, inferred if torch.equal(selected, given) else group(dense, count, given)


def recovery(root, inferred, given_root, true_order, task):
    true_pairs = pair_key(true_order)
    true_halves = root_key(true_order)
    root_match = root_key(inferred.order) == true_halves
    tree_match = root_match and pair_key(inferred.order) == true_pairs

    def pairs(choices, *, credit):
        return [
            (not credit or not choice.tied)
            and pair_key(tuple(half[i] for i in PAIRINGS[choice.index])) <= true_pairs
            for half, choice in zip(true_halves, choices, strict=True)
        ]

    identifiable = task != "exchangeable"
    pair_match = pairs(given_root.pairing, credit=True)
    abs_match = pairs(given_root.abs_baseline, credit=True)
    return {
        "exact_root": root_match and not root.tied,
        "exact_tree": (
            tree_match and not root.tied and not any(c.tied for c in inferred.pairing)
            if identifiable
            else None
        ),
        "given_root_pair_matches": pair_match if identifiable else None,
        "both_pairs_given_root": all(pair_match) if identifiable else None,
        "abs_baseline_pair_matches": abs_match if identifiable else None,
        "abs_baseline_both_pairs_given_root": all(abs_match) if identifiable else None,
        "nominal_exchangeable_matches": None
        if identifiable
        else {
            "entire_tree": tree_match,
            "given_root_pairs": pairs(given_root.pairing, credit=False),
            "abs_baseline_given_root_pairs": pairs(given_root.abs_baseline, credit=False),
        },
    }


def wrong_order(true_order):
    return tuple(true_order[i] for i in (0, 2, 1, 3, 4, 6, 5, 7))


@dataclass(frozen=True)
class Prediction:
    states: list[Tensor]
    rms_root: Tensor
    gain: float
    ratio: float
    rms_factor: float

    def scores(self, yt):
        return {
            "test_r2_raw": old.r2(self.states[-1][:, 0], yt),
            "test_r2_rms": old.r2(self.rms_root, yt),
            "root_gain": self.gain,
            "sigma2_over_sigma1": self.ratio,
            "rms_factor": self.rms_factor,
        }


def predict(stats, x):
    fit, gain, ratio = bank.fit_bank(stats)
    states = old.predict_tree(fit, x)
    factor = (stats.y2 / stats.count).sqrt().item() / abs(gain)
    return Prediction(states, factor * states[-1][:, 0], gain, ratio, factor)


def predictions(sums, dense, xt, inferred, given, true_order):
    orders = (inferred.order, given.order, true_order, wrong_order(true_order))
    return {
        name: predict(reblock(sums, dense, order), xt[:, order])
        for name, order in zip(ARMS, orders, strict=True)
    }


def prediction_errors(a, b):
    return {
        "max_abs_error_by_height": [
            bank.max_error(left, right) for left, right in zip(a.states, b.states, strict=True)
        ],
        "rms_root_max_abs_error": bank.max_error(a.rms_root, b.rms_root),
    }


def shard_check(sums, wiring, pred, x, y, xt, true_order):
    n = len(x)
    sizes = (n // 5, n // 3, n - n // 5 - n // 3)
    a, b, c = (accumulate(xs, ys) for xs, ys in zip(x.split(sizes), y.split(sizes), strict=True))
    merged = a + b + c
    assert merged.count == sums.count == n and merged.size == sums.size
    dense = merged.unpack()
    root, inferred, given = discover(dense, n, true_order)
    compare = predictions(merged, dense, xt, inferred, given, true_order)
    assert (inferred.order, given.order) == (wiring[1].order, wiring[2].order)
    choices = (
        root,
        *inferred.pairing,
        *inferred.abs_baseline,
        *given.pairing,
        *given.abs_baseline,
    )
    r, i, g = wiring
    joint_choices = (r, *i.pairing, *i.abs_baseline, *g.pairing, *g.abs_baseline)
    errors = []
    for left, right in zip(joint_choices, choices, strict=True):
        assert (left.index, left.tied) == (right.index, right.tied)
        errors.append(
            bank.max_error(
                torch.tensor(left.scores, dtype=DTYPE), torch.tensor(right.scores, dtype=DTYPE)
            )
        )
    return {
        "sizes": sizes,
        "y2_max_abs_error": bank.max_error(sums.y2, merged.y2),
        "pair_max_abs_error": bank.max_error(sums.pairs, merged.pairs),
        "triple_max_abs_error": bank.max_error(sums.triples, merged.triples),
        "root_ranking_max_abs_error": errors[0],
        "pairing_score_max_abs_error": max(errors[1:]),
        "recovery_identical": True,
        "predictions": {name: prediction_errors(pred[name], compare[name]) for name in ARMS},
    }


def cell(x, y, xt, yt, shuffle, task, loading_sha256):
    observed, test_observed = x[:, shuffle], xt[:, shuffle]
    true_order = tuple(shuffle.argsort().tolist())
    sums = accumulate(observed, y)
    assert sums.size == 7702
    dense = sums.unpack()
    wiring = root, inferred, given = discover(dense, sums.count, true_order)
    pred = predictions(sums, dense, test_observed, inferred, given, true_order)
    oracle = reblock(sums, dense, true_order)
    direct = bank.accumulate(x, y)
    assert oracle.count == direct.count and oracle.size == direct.size == 6402
    tensors = {
        "x_train": observed,
        "y_train": y,
        "x_test": test_observed,
        "y_test": yt,
        "x_train_unshuffled": x,
        "x_test_unshuffled": xt,
    }
    return {
        "n_train": len(x),
        "n_test": len(xt),
        "shuffle": shuffle.tolist(),
        "dataset_metadata": {
            "loading_sha256": loading_sha256,
            "hash_format": "contiguous synthetic tensors: raw as used (float64), processed float32",
            "raw_hashes": {k: old.sha256(v) for k, v in tensors.items()},
            "processed_hashes": {k: old.sha256(v.float()) for k, v in tensors.items()},
        },
        "packed_moment_scalars": sums.size,
        "train_label_rms": (sums.y2 / sums.count).sqrt().item(),
        "root": asdict(root) | {"split": SPLITS[root.index].tolist()},
        "inferred": asdict(inferred),
        "given_root": asdict(given),
        "true_order": true_order,
        "wrong_order": wrong_order(true_order),
        "recovery": recovery(root, inferred, given, true_order, task),
        "scores": {name: pred[name].scores(yt) for name in ARMS},
        "oracle_vs_direct": {
            "y2_max_abs_error": bank.max_error(oracle.y2, direct.y2),
            "m_max_abs_error": bank.max_error(oracle.m, direct.m),
            "t_max_abs_error_by_height": [
                bank.max_error(a, b) for a, b in zip(oracle.t, direct.t, strict=True)
            ],
            "predictions": prediction_errors(pred["true"], predict(direct, xt)),
        },
        "shards": shard_check(sums, wiring, pred, observed, y, test_observed, true_order),
    }


def shuffle_for(seed):
    return torch.randperm(LEAVES, generator=subrng(seed, "wiring_shuffle", LEAVES))


def target(h, task):
    if task == "symmetric":
        return old.noiseless(h)[-1][:, 0]
    for a, b, c in WEIGHTS[task]:
        left, right = h[:, ::2], h[:, 1::2]
        h = a * left + b * right + c * (left * right)
    return h.prod(dim=1)


def variant_inputs(seed, x, loading_sha256):
    d = torch.randn((LEAVES, 3), dtype=DTYPE, generator=subrng(seed, "task", LEAVES))
    d = 0.6 * torch.nn.functional.normalize(d, dim=1)
    loading = torch.cat((torch.full_like(d[:, :1], 0.8), d, torch.zeros_like(d[:, :1])), dim=1)
    assert old.sha256(loading) == loading_sha256
    noise = torch.randn(len(x), dtype=DTYPE, generator=subrng(seed, "train_noise", LEAVES))
    return (x * loading).sum(dim=-1), 0.1 * noise


def population_check():
    bits = torch.arange(1 << LEAVES)[:, None].bitwise_right_shift(torch.arange(LEAVES)) & 1
    h = bits.to(DTYPE).mul_(2).sub_(1)
    x = torch.zeros(len(h), LEAVES, WIDTH, dtype=DTYPE)
    x[..., 0] = h
    shuffle = shuffle_for(999)
    order = tuple(shuffle.argsort().tolist())
    observed = x[:, shuffle]
    for task in WEIGHTS:
        y = target(h, task)
        sums = accumulate(observed, y)
        dense = sums.unpack()
        root, inferred, given = discover(dense, sums.count, order)
        matches = recovery(root, inferred, given, order, task)
        assert matches["exact_root"]
        arms = ["true", "inferred", "given_root"]
        if task == "exchangeable":
            assert all(c.tied for c in given.pairing)
            assert all(c.tied for c in given.abs_baseline)
            assert matches["both_pairs_given_root"] is None
            arms.append("wrong_within_halves")
        else:
            assert matches["exact_tree"] and matches["both_pairs_given_root"]
            assert matches["abs_baseline_pair_matches"] == [task == "symmetric"] * 2
        pred = predictions(sums, dense, observed, inferred, given, order)
        for arm in arms:
            torch.testing.assert_close(pred[arm].rms_root, y, atol=1e-12, rtol=0)
    print("population: identifiable wiring exact; asymmetric |t| fails; exchangeable ties")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="validate in memory without writing JSON"
    )
    mode.add_argument("--out", type=Path, metavar="NEW.json", help="write the full wiring pilot")
    args = parser.parse_args()
    if args.out and args.out.suffix != ".json":
        parser.error("--out requires a new .json path")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    seeds = (999,) if args.check else range(777, 790)
    sizes = (1000,) if args.check else old.TRAIN_SIZES
    val_n, test_n = (256, 1024) if args.check else (4000, 32000)
    provenance = {
        "code_identity": gate_code_identity(),
        "script_sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, bank.__file__, old.__file__)
        },
    }
    config = {
        "torch_version": torch.__version__,
        "dtype": str(DTYPE),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "leaves": LEAVES,
        "leaf_width": WIDTH,
        "noise_std": 0.1,
        "train_sizes": sizes,
        "n_val_unused": val_n,
        "chunk_size": CHUNK,
        "tie_tolerance": TIE,
        "root_rule": "maximize sigma1",
        "pairing_rule": "minimize unnormalized cross-pair SSR",
        "pairing_candidates": PAIRINGS,
        "output_scale": "train label RMS / absolute fitted root gain",
    }
    payload = {"metadata": provenance | {"config": config, "task_weights": WEIGHTS}, "rows": []}
    if args.out:
        try:
            args.out.touch(exist_ok=False)
        except OSError as exc:
            parser.error(f"cannot reserve new output file: {exc}")
        write_atomic(args.out, payload)
    else:
        population_check()

    for seed in seeds:
        (x, sym_y), _, (xt, sym_yt), truth, loading = old.make_data(
            seed, LEAVES, max(sizes), val_n, test_n
        )
        shuffle = shuffle_for(seed)
        targets = {"symmetric": (sym_y, sym_yt)}
        if seed >= 780:
            h, noise = variant_inputs(seed, x, loading)
            assert torch.equal(target(h, "symmetric") + noise, sym_y)
            for task in ("asymmetric", "exchangeable"):
                targets[task] = target(h, task) + noise, target(truth[0], task)
        for task, (y, yt) in targets.items():
            for n in sizes:
                row = (
                    cell(x[:n], y[:n], xt, yt, shuffle, task, loading)
                    | provenance
                    | {
                        "seed": seed,
                        "task": task,
                        "replication": seed < 780,
                        "config": config | {"weights_by_height": WEIGHTS[task]},
                    }
                )
                payload["rows"].append(row)
                if args.out:
                    write_atomic(args.out, payload)
                else:
                    json.dumps(row, allow_nan=False)
                scores = " ".join(f"{arm}={row['scores'][arm]['test_r2_rms']:.4f}" for arm in ARMS)
                recovered = row["recovery"]
                print(
                    f"{task} seed={seed} N={n} root={recovered['exact_root']} "
                    f"tree={recovered['exact_tree']} R² {scores}"
                )


if __name__ == "__main__":
    main()
