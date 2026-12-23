"""Adapt the rotated Wave tasks and California Housing to scalar feedback."""

from time import perf_counter

import fitness as f
import scalar_feedback as sf
import torch
from torch.nn.functional import cosine_similarity

from benchmarks.ml_gate import coupled, real_data

fd, ff = f.fd, f.ff
FAMILIES = tuple(name for name in fd.TRANSFER if name.startswith("turnedwave_"))
WAVE_TASKS = slice(len(fd.GRID) - len(FAMILIES), len(fd.GRID))
TEST_ROWS = ff._CHUNK
FLAT_WIDTH = 256
HOUSING = "housing"
SYNTHETIC_HASH_KEYS = fd.HASH_KEYS | {"fit_bank", "val_bank", "test_bank"}


def wave_group(seed, teacher, x, noisy, outer):
    # The frozen fitness helper also evaluates a chooser. Supply fit rows for
    # that discarded computation so evolution never receives the new chooser suffix.
    n_val = fd.u.N - f.RANK_END
    prefix = torch.cat((x[: f.RANK_END], x[:n_val]))
    labels = torch.cat((noisy[: f.RANK_END], noisy[:n_val]))
    models, _, _, _, _ = f.fit(
        prefix,
        teacher.features(prefix),
        teacher.directions[:, :12],
        labels,
        f.innovations(seed),
        outer,
    )
    return models["next_wave"]


def wave_bank(teacher, x, evolved):
    if evolved is None:
        return teacher.bank(x @ teacher.rotation)[1].T.expand(len(FAMILIES), -1, -1)
    fixed = teacher.bank(x)[1].T
    moved = f.activities(x, evolved.directions, "wave")
    return torch.where(evolved.changed[:, None, None], moved, fixed)


def predict(search, raw, outer):
    chunks = [search.predict(part, outer) for part in raw.split(TEST_ROWS, dim=-1)]
    return tuple(torch.cat(pieces, dim=-1) for pieces in zip(*chunks, strict=True))


def r2(pred, truth):
    ss_tot = (truth - truth.mean(-1, keepdim=True)).square().sum(-1)
    return 1 - (pred - truth).square().sum(-1) / ss_tot


def selection_record(search, task, scores, alignment=None):
    results = {}
    metrics = {}
    for arm, name in enumerate(sf.ARMS):
        model_hash = search.model_hash(task, arm)
        # Arm copies of a shared fit are ties even if batched predictions differ by roundoff.
        if model_hash not in metrics:
            metrics[model_hash] = {"test_r2": float(scores[task, arm])}
            if alignment is not None:
                metrics[model_hash]["alignment"] = float(alignment[task, arm])
        record = dict(
            model_hash=model_hash,
            start=int(search.starts[task, arm]),
            step=int(search.steps[task, arm]),
            val_mse=float(search.selected.mse[task, arm]),
            **metrics[model_hash],
        )
        results[name] = record
    return dict(
        fits=results,
        trajectory_val_mse=search.trajectory_mse[task].tolist(),
        fresh_val_mse=search.fresh_mse[task].tolist(),
    )


def synthetic_metadata(x, noisy, teacher, calibration, test, truth, hidden, j, banks):
    original = fd.metadata(x, noisy, teacher, calibration, test, truth, hidden, j)
    bank_meta = fd.u.metadata(
        **dict(zip(("fit_bank", "val_bank", "test_bank"), banks, strict=True))
    )
    return {key: hashes | bank_meta[key] for key, hashes in original.items()}


@torch.no_grad()
def synthetic(seed, identity, outer, bank):
    x, noisy, teacher, rms, calibration = fd.prepare(seed)
    y = noisy[:, WAVE_TASKS].T
    start = perf_counter()
    evolved = wave_group(seed, teacher, x, y.T, outer) if bank == "evolved" else None
    fit_bank = wave_bank(teacher, x[: f.FIT], evolved)
    val_bank = wave_bank(teacher, x[f.RANK_END :], evolved)
    bank_seconds = perf_counter() - start
    draws = sf.directions(seed, f.SLOTS)
    start = perf_counter()
    search = sf.fit(fit_bank, val_bank, y[:, : f.FIT], y[:, f.RANK_END :], draws, outer)
    fit_seconds = perf_counter() - start

    # Only the models selected on noisy validation MSE reach these examples.
    test = fd.u.inputs(seed, "test", fd.u.TEST)
    truth, hidden = teacher.targets(test)
    test_bank = wave_bank(teacher, test, evolved)
    z, pred = predict(search, test_bank, outer)
    scores = r2(pred, truth[:, WAVE_TASKS].T[:, None])
    h = hidden[:, WAVE_TASKS].T[:, None]
    alignment = cosine_similarity(
        z - z.mean(-1, keepdim=True), h - h.mean(-1, keepdim=True), dim=-1
    ).square()
    draws_hash = fd.u.p.digest(draws)
    return [
        dict(
            code_identity=identity,
            seed=seed,
            family=family,
            bank=bank,
            outer=outer,
            n=fd.u.N,
            noise_sd=float(fd.u.p.NOISE * rms[WAVE_TASKS][task]),
            bank_seconds=bank_seconds,
            fit_seconds=fit_seconds,
            draws_hash=draws_hash,
            dataset_metadata=synthetic_metadata(
                x,
                noisy,
                teacher,
                calibration,
                test,
                truth,
                hidden,
                WAVE_TASKS.start + task,
                (fit_bank[task], val_bank[task], test_bank[task]),
            ),
            **selection_record(search, task, scores, alignment),
        )
        for task, family in enumerate(FAMILIES)
    ]


def fit_housing_baselines(fit, val, seed):
    """Select both ordinary baselines using only the fit and validation splits."""
    bias = fit.y.mean(0)
    y = fit.y - bias
    ridge = [ff._Ridge.fit(fit.x.T, y, (alpha, "trace")) for alpha in coupled.ALPHAS]
    val_linear = torch.cat([model.predict(val.x.T).T for model in ridge], dim=1) + bias
    linear_mse = (val_linear - val.y).square().mean(0)
    best = int(linear_mse.argmin())
    e, g, c = coupled.shared_features(seed, 0, FLAT_WIDTH, fit.x.shape[1])
    flat = coupled.fit_layer(fit.x, y, val.x, val.y - bias, e, g, c, coupled.ALPHAS)
    return bias, ridge[best], linear_mse, best, flat


@torch.no_grad()
def housing(seed, identity, smoke=False):
    data = real_data.load_data(real_data.Cell(HOUSING, seed, (), smoke=smoke))
    draws = sf.directions(seed, data.fit.x.size(1))
    start = perf_counter()
    search = sf.fit(
        data.fit.x.T[None], data.val.x.T[None], data.fit.y.T, data.val.y.T, draws, "fourier"
    )
    fit_seconds = perf_counter() - start
    start = perf_counter()
    bias, linear, linear_mse, linear_best, flat = fit_housing_baselines(data.fit, data.val, seed)
    baseline_seconds = perf_counter() - start

    _, pred = predict(search, data.test.x.T[None], "fourier")
    scores = r2(pred, data.test.y.T)
    flat_pred = flat.output.predict(data.test.x) + bias
    return [
        dict(
            code_identity=identity,
            seed=seed,
            family=HOUSING,
            bank="coordinates",
            outer="fourier",
            n=len(data.train.x),
            fit_seconds=fit_seconds,
            baseline_seconds=baseline_seconds,
            draws_hash=fd.u.p.digest(draws),
            dataset_metadata=data.metadata,
            **selection_record(search, 0, scores),
            baselines=dict(
                linear=dict(
                    alpha=coupled.ALPHAS[linear_best],
                    val_mse=float(linear_mse[linear_best]),
                    test_r2=float(r2(linear.predict(data.test.x.T) + bias, data.test.y.T)),
                ),
                flat=dict(
                    alpha=flat.output.alpha,
                    val_mse=float((flat.validation + bias - data.val.y).square().mean()),
                    test_r2=float(r2(flat_pred.T, data.test.y.T)),
                ),
            ),
        )
    ]
