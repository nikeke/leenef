"""Off-protocol quadratic recovery pilot; not registered and not gate evidence.

Run from the repository root:
    PYTHONPATH=$PWD/src:$PWD ../leenef/venv/bin/python -u \
        results/ml_gate/pilots/2026-12-19_quadratic/pilot.py --out PATH
"""

import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from benchmarks.ml_gate import gate_code_identity
from benchmarks.ml_gate.coupled import (
    ALPHAS,
    CHUNK,
    covariance,
    encoders,
    fit_layer,
    fit_stack,
    initial_block_metric,
    pearson,
    r2,
    row_energy,
    shared_features,
    stack_config,
)
from benchmarks.ml_gate.run_gate import write_atomic
from benchmarks.ml_gate.tasks import DTYPE, TASK_TABLE, Data, Split, Task, orthogonal, subrng
from benchmarks.sl_clean.sl_repro import hardware_info
from leenef.solvers import solve_regularized_normal_equations

MAIN = ("cubic", "sin", "cos")
STRESS = ("unequal", "non_gaussian", "cancel")
SEEDS = (777, 778, 779)
TRAIN_SIZES = (4000, 16000)
G1 = TASK_TABLE["t2a_cubic"]
THREADS, WIDTH, SCALAR_WIDTH = 6, 1000, 128
FREQ, CANCEL_FREQ = 1.5, 3.0
UNEQUAL_RANGE = (0.1, 1.9)
KERNEL_DEGREE = 4
FIT_FRACTION = (3, 4)


def finite(name: str, *values: Tensor) -> None:
    if any(not torch.isfinite(v).all() for v in values):
        raise ValueError(f"Nonfinite {name}")


def location_scale(v: Tensor, name: str) -> tuple[Tensor, Tensor]:
    mean, scale = v.mean(), v.std(correction=0)
    finite(name, mean, scale)
    if scale <= 0:
        raise ValueError(f"Degenerate {name}: zero standard deviation")
    return mean, scale


def cancel_weight(d: int) -> float:
    def gap(t: float) -> float:
        return t**2 * (1 + 2 * t**2 / d) ** (-d / 4 - 2)

    return gap(FREQ) / gap(CANCEL_FREQ)


def task_matrix(task: str, d: int, seed: int) -> Tensor:
    if d < 2 or d % 2:
        raise ValueError("Expected an even dimension of at least two")
    pos, neg = orthogonal(d, d, subrng(seed, "task")).split(d // 2, dim=1)
    if task == "unequal":
        eig = torch.linspace(*UNEQUAL_RANGE, d // 2, dtype=DTYPE)
        eig = eig / eig.square().mean().sqrt()
        return (pos * eig) @ pos.T - (neg * eig) @ neg.T
    return pos @ pos.T - neg @ neg.T


def link(task: str, h: Tensor, d: int) -> Tensor:
    if task == "cubic":
        return h.pow(3)
    if task == "sin":
        return (FREQ * h).sin()
    y = (FREQ * h).cos()
    return y - cancel_weight(d) * (CANCEL_FREQ * h).cos() if task == "cancel" else y


def make_pilot_data(task: str, n: int, seed: int, spec: Task = G1) -> tuple[Data, Tensor, dict]:
    """Mirror the G1 draw order, retaining raw and processed split fingerprints."""
    if task not in (*MAIN, *STRESS) or not 1 <= n <= spec.max_n:
        raise ValueError(f"Invalid task or training size: {task}, {n}")
    S = task_matrix(task, spec.d, seed)
    Q = S / math.sqrt(2 * spec.d)

    def inputs(size: int, rng: torch.Generator) -> Tensor:
        x = torch.randn((size, spec.d), dtype=DTYPE, generator=rng)
        return x.sign().masked_fill_(x == 0, 1) if task == "non_gaussian" else x

    def raw(x: Tensor) -> Split:
        h = ((x @ Q) * x).sum(dim=1, keepdim=True)
        return Split(x, link(task, h, spec.d), h)

    norm = raw(inputs(spec.norm_n, subrng(seed, "norm")))
    y_mean, y_std = location_scale(norm.y, "normalization labels")
    h_mean, h_std = location_scale(norm.h, "normalization latent")
    rng = subrng(seed, "data")
    x_train = inputs(spec.max_n, rng)[:n]
    x_val = inputs(spec.val_n, rng)
    x_test = inputs(spec.test_n, rng)
    noise_train = torch.randn((spec.max_n, 1), dtype=DTYPE, generator=rng)[:n]
    noise_val = torch.randn((spec.val_n, 1), dtype=DTYPE, generator=rng)
    raw_hashes, processed_hashes = {}, {}

    def fingerprint(v: Tensor) -> str:
        return hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()

    def process(name: str, split: Split, noise: Tensor | None = None) -> Split:
        y = (split.y - y_mean) / y_std
        if noise is not None:
            y += spec.noise_std * noise
            raw_hashes[f"noise_{name}"] = fingerprint(noise)
        h = (split.h - h_mean) / h_std
        for field, before, after in (
            ("x", split.x, split.x),
            ("y", split.y, y),
            ("h", split.h, h),
        ):
            key = f"{field}_{name}"
            after32 = after.to(torch.float32)
            finite(key, before, after32)
            raw_hashes[key] = fingerprint(before)
            processed_hashes[key] = fingerprint(after32)
        return Split(split.x, y, h)

    process("norm", norm)
    train = process("train", raw(x_train), noise_train)
    val = process("val", raw(x_val), noise_val)
    test = process("test", raw(x_test))
    metadata = {
        "raw_hashes": raw_hashes,
        "processed_hashes": processed_hashes,
        "hash_format": "contiguous CPU bytes: raw float64 before standardization/noise, processed float32",
        "normalization": {
            "split": "norm",
            "y_mean": y_mean.item(),
            "y_std": y_std.item(),
            "h_mean": h_mean.item(),
            "h_std": h_std.item(),
        },
    }
    return Data(train, val, test, None), S, metadata


def helmert_contrasts(diagonal: Tensor) -> Tensor:
    k = torch.arange(1, diagonal.shape[-1], dtype=DTYPE)
    return (diagonal.cumsum(dim=-1)[..., :-1] - k * diagonal[..., 1:]) / (k * (k + 1)).sqrt()


def quadratic_features(x: Tensor) -> Tensor:
    """Orthonormal coordinates of (xx^T - ||x||² I/d) / sqrt(2)."""
    d = x.shape[1]
    i, j = torch.triu_indices(d, d, offset=1)
    return torch.cat((x[:, i] * x[:, j], helmert_contrasts(x.square()) / math.sqrt(2)), dim=1)


def quadratic_direction(S: Tensor) -> Tensor:
    """Truth in the feature basis; used only for evaluation."""
    d = S.shape[0]
    i, j = torch.triu_indices(d, d, offset=1)
    return torch.cat((math.sqrt(2) * S[i, j], helmert_contrasts(S.diagonal()))) / math.sqrt(d)


def unit(v: Tensor) -> Tensor:
    norm = v.norm()
    finite("quadratic direction norm", norm)
    if norm <= 0:
        raise ValueError("Degenerate quadratic direction")
    return v / norm


def moment_directions(F: Tensor, y: Tensor) -> tuple[dict[str, Tensor], dict]:
    C = F.T @ (F * (y - y.mean())) / len(F)
    finite("weighted Gram", C)
    eig, V = torch.linalg.eigh((C + C.T) * 0.5)
    finite("weighted Gram eigensystem", eig, V)
    gap_bottom, gap_top = eig[1] - eig[0], eig[-1] - eig[-2]
    if gap_bottom <= 0 or gap_top <= 0:
        raise ValueError("Degenerate weighted Gram extreme: zero eigengap")
    return {
        "moment": unit(F.T @ y),
        "spectral_bottom": V[:, :1],
        "spectral_top": V[:, -1:],
    }, {
        "eigenvalues_ascending": eig.tolist(),
        "bottom": {"eigenvalue": eig[0].item(), "gap": gap_bottom.item()},
        "top": {"eigenvalue": eig[-1].item(), "gap": gap_top.item()},
    }


def ridge_path(gram: Tensor, rhs: Tensor) -> Tensor:
    finite("ridge system", gram, rhs)
    path = torch.cat(
        [solve_regularized_normal_equations(gram, rhs, alpha=(a, "trace")) for a in ALPHAS],
        dim=1,
    )
    finite("ridge coefficients", path)
    return path


def choose_alpha(pv: Tensor, yv: Tensor) -> tuple[int, float]:
    mse = (pv - yv).square().mean(dim=0)
    finite("validation MSE", mse)
    i = mse.argmin().item()
    return i, ALPHAS[i]


def fit_quadratic(F: Tensor, y: Tensor, Fv: Tensor, yv: Tensor) -> tuple[Tensor, Tensor, float]:
    path = ridge_path(F.T @ F, F.T @ y)
    pv = Fv @ path
    i, alpha = choose_alpha(pv, yv)
    return path[:, i : i + 1], pv[:, i : i + 1], alpha


def scores(pv: Tensor, pt: Tensor, yv: Tensor, yt: Tensor, alpha: float) -> dict:
    finite("predictions", pv, pt)
    record = {"validation_r2": r2(pv, yv), "test_r2": r2(pt, yt), "alpha": alpha}
    if not all(map(math.isfinite, record.values())):
        raise ValueError("Nonfinite score (check validation and test variance)")
    return record


def polynomial_kernel(x: Tensor, v: Tensor) -> Tensor:
    return (x @ v.T).div_(x.shape[1]).add_(1).pow_(KERNEL_DEGREE)


def fit_polynomial(data: Data) -> dict:
    x, y = data.train.x, data.train.y
    # Regularize K itself, not K^T K or the polynomial primal feature Gram.
    path = ridge_path(polynomial_kernel(x, x), y)

    def predict(v: Tensor, coefficients: Tensor) -> Tensor:
        return torch.cat([polynomial_kernel(u, x) @ coefficients for u in v.split(CHUNK)])

    pv = predict(data.val.x, path)
    i, alpha = choose_alpha(pv, data.val.y)
    pt = predict(data.test.x, path[:, i : i + 1])
    return {
        **scores(pv[:, i : i + 1], pt, data.val.y, data.test.y, alpha),
        "alpha_policy": "trace_on_dual_kernel_gram",
    }


def fit_readers(z: tuple[Tensor, Tensor, Tensor], x, y, scalar_draws, joint_draws) -> dict:
    mean, scale = location_scale(z[0], "reader training latent")
    z = tuple((v - mean) / scale for v in z)
    finite("standardized reader inputs", *z)
    Cx, Cz = covariance(x[0]), covariance(z[0])
    v, g, c = joint_draws
    d = x[0].shape[1]
    M = initial_block_metric(v, torch.eye(d, dtype=DTYPE), Cx, Cz, 1.0)
    e = encoders(v, M)
    energy_x = row_energy(e[:, :d], Cx).mean().item()
    energy_z = row_energy(e[:, d:], Cz).mean().item()
    if not 0 < energy_x < math.inf or not math.isclose(energy_x, energy_z, rel_tol=1e-10):
        raise ValueError("Degenerate or unbalanced joint reader energy")
    joint = tuple(torch.cat((u, s), dim=1) for u, s in zip(x, z, strict=True))
    return {
        "z_train_mean": mean.item(),
        "z_train_std": scale.item(),
        "z_only": fit_abs(z, y, scalar_draws),
        "joint": {**fit_abs(joint, y, (e, g, c)), "energy_x": energy_x, "energy_z": energy_z},
    }


def abs_layer(x, y, draws):
    layer = fit_layer(x[0], y[0], x[1], y[1], *draws, ALPHAS)
    finite("abs fit", layer.output.W, layer.output.b, layer.output.D, layer.validation)
    return layer


def fit_abs(x, y, draws) -> dict:
    layer = abs_layer(x, y, draws)
    return scores(layer.validation, layer.output.predict(x[2]), y[1], y[2], layer.output.alpha)


def latent_scores(z: Tensor, h: Tensor, truth: Tensor, direction: Tensor | None = None) -> dict:
    corr = pearson(z, h)
    if corr is None or not math.isfinite(corr):
        raise ValueError("Degenerate test latent correlation")
    record = {"abs_test_h_correlation": abs(corr)}
    if direction is not None:
        w = direction.flatten()
        record.update(
            quadratic_direction=w.tolist(), abs_alignment=abs(torch.dot(w, truth).item())
        )
    return record


def run_cell(task: str, n: int, seed: int) -> dict:
    start = perf_counter()
    data, S, metadata = make_pilot_data(task, n, seed)
    train, val, test = data.train, data.val, data.test
    p, q = FIT_FRACTION
    cut = p * n // q
    x_full, y_full = (train.x, val.x, test.x), (train.y, val.y, test.y)
    x, y = (train.x[cut:], val.x, test.x), (train.y[cut:], val.y, test.y)
    F, Fv, Ft = map(quadratic_features, x_full)
    f_fit, y_fit = F[:cut], train.y[:cut]
    d = G1.d
    stage1_draws = shared_features(seed, 0, WIDTH, d)
    scalar_draws = shared_features(seed, 1, SCALAR_WIDTH, 1)
    joint_draws = shared_features(seed, 1, WIDTH, d + 1)

    first = abs_layer((train.x[:cut], val.x), (y_fit, val.y), stage1_draws)
    abs_z = (first.output.predict(x[0]), first.validation, first.output.predict(test.x))
    coef, pv, alpha = fit_quadratic(f_fit, y_fit, Fv, val.y)
    directions, spectrum = moment_directions(f_fit, y_fit)
    directions["quadratic_ridge"] = unit(coef)

    latents = {"abs-1000": abs_z, "oracle_h": (train.h[cut:], val.h, test.h)}
    for name, direction in directions.items():
        # Ridge readers use raw predictions; only the alignment uses unit coefficients.
        w = coef if name == "quadratic_ridge" else direction
        latents[name] = (F[cut:] @ w, Fv @ w, Ft @ w)

    truth = quadratic_direction(S)
    readers = {
        name: {
            **fit_readers(z, x, y, scalar_draws, joint_draws),
            **latent_scores(z[2], test.h, truth, directions.get(name)),
        }
        for name, z in latents.items()
    }
    readers["abs-1000"]["first_stage"] = scores(
        abs_z[1], abs_z[2], val.y, test.y, first.output.alpha
    )
    readers["quadratic_ridge"]["first_stage"] = scores(pv, Ft @ coef, val.y, test.y, alpha)

    coef, pv, alpha = fit_quadratic(F, train.y, Fv, val.y)
    pt = Ft @ coef
    baselines = {
        "S-1000": fit_abs(x_full, y_full, stage1_draws),
        "quadratic_ridge": {
            **scores(pv, pt, val.y, test.y, alpha),
            **latent_scores(pt, test.h, truth, unit(coef)),
        },
    }
    if n == TRAIN_SIZES[0]:
        baselines["polynomial_kernel_ridge"] = fit_polynomial(data)
        if task in MAIN:
            no_latent = Data(*(Split(s.x, s.y, None) for s in (train, val, test)), None)
            stack = fit_stack(no_latent, seed, stack_config("B-loo"))
            for record in stack.records:
                if not all(
                    math.isfinite(record[k]) for k in ("alpha", "validation_r2", "test_r2")
                ):
                    raise ValueError("Nonfinite G1 B-loo fit")
            output = stack.output_record
            baselines["B-loo"] = {
                k: output[k] for k in ("validation_r2", "test_r2", "alpha", "layer")
            }
    return {
        "task": task,
        "n_train": n,
        "seed": seed,
        "dataset_metadata": metadata,
        "n_first_stage": cut,
        "n_reader": n - cut,
        "readers": readers,
        "weighted_gram_spectrum": spectrum,
        "baselines": baselines,
        "wall_seconds": perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    config = {
        "device": "cpu",
        "dtype": str(DTYPE),
        "threads": THREADS,
        "workers": 1,
        "main_tasks": MAIN,
        "stress_tasks": STRESS,
        "train_sizes": TRAIN_SIZES,
        "seeds": SEEDS,
        "d": G1.d,
        "max_train_draw": G1.max_n,
        "n_val": G1.val_n,
        "n_test": G1.test_n,
        "n_norm": G1.norm_n,
        "label_noise_std": G1.noise_std,
        "first_stage_fraction": FIT_FRACTION,
        "abs_width": WIDTH,
        "scalar_reader_width": SCALAR_WIDTH,
        "joint_encoder_energy_ratio": 1.0,
        "activation": "abs",
        "centers": "own_training_split",
        "alphas": ALPHAS,
        "alpha_policy": "trace",
        "frequencies": (FREQ, CANCEL_FREQ),
        "cancel_weight": cancel_weight(G1.d),
        "unequal_eigenvalue_range_before_rms_normalization": UNEQUAL_RANGE,
        "kernel_degree": KERNEL_DEGREE,
        "quadratic_coordinate_order": "row-major strict upper triangle, then Helmert contrasts",
    }
    provenance = {
        "off_protocol": True,
        "config": config,
        "code_identity": gate_code_identity(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hardware": hardware_info(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x"):
        pass
    payload = {"off_protocol": True, "rows": []}
    write_atomic(out, payload)
    cells = [
        (task, n, seed)
        for task in (*MAIN, *STRESS)
        for n in (TRAIN_SIZES if task in MAIN else TRAIN_SIZES[:1])
        for seed in SEEDS
    ]
    for i, (task, n, seed) in enumerate(cells, 1):
        print(f"[{i}/{len(cells)}] {task} n_train={n} seed={seed}", flush=True)
        row = run_cell(task, n, seed)
        payload["rows"].append({**row, **provenance})
        write_atomic(out, payload)
        print(f"  saved ({row['wall_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
