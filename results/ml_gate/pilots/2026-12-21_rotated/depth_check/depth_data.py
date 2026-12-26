"""Run the matched outer-readout ablation on the study's data splits."""

from hashlib import sha256
from time import perf_counter

import depth_fit as df
import joint_data as previous
import torch

f, fd, ff, sf = previous.f, previous.fd, previous.ff, previous.sf
digest = previous.digest
r2 = previous.sd.r2
HOUSING = previous.HOUSING
HOUSING_WIDTH = previous.HOUSING_WIDTH
FLAT_WIDTH = previous.FLAT_WIDTH
ARMS = ("fourier", "linear")
DIAGNOSTIC = "frozen_linear"


def families(stage):
    if stage == HOUSING:
        return (HOUSING,)
    return tuple(name for name in fd.TRANSFER if name.startswith(f"turned{stage}_"))


def synthetic_bank(teacher, kind):
    idx = f.KINDS.index(kind)
    bank = teacher.directions[:, idx * f.SLOTS : (idx + 1) * f.SLOTS].T
    gains = bank.new_tensor([1.25, 2.5] * 3) if kind == "wave" else bank.new_ones(f.SLOTS)
    centers = bank.new_zeros(f.SLOTS, bank.size(1))
    return bank.expand(len(families(kind)), -1, -1), gains, centers


def housing_bank(seed, fit):
    e, g, c = previous.coupled.shared_features(seed, 0, FLAT_WIDTH, fit.x.size(1))
    centers = fit.x[(c[:HOUSING_WIDTH] * len(fit.x)).long()]
    return (e[None, :HOUSING_WIDTH], g[:HOUSING_WIDTH], centers), (e, g, c)


def bank_hash(bank, task):
    directions, gains, centers = bank
    return digest(torch.cat((directions[task].flatten(), gains, centers.flatten())))


def records(models, frozen, x, truth, hidden=None):
    scores = {name: [] for name in (*ARMS, DIAGNOSTIC)}
    for name, model in models.items():
        predictions = [model.predict(part) for part in x.split(ff._CHUNK)]
        z, pred = (torch.cat(parts, dim=-1) for parts in zip(*predictions, strict=True))
        score = r2(pred, truth)
        alignment = previous.align(z, hidden) if hidden is not None else None
        if name == "fourier":
            linear_pred = frozen.predict(z.unsqueeze(-2)).squeeze(-2) + model.bias
            frozen_scores = r2(linear_pred, truth)
        for task in range(len(truth)):
            key = model.model_hash(task)
            start, step = int(model.starts[task]), int(model.steps[task])
            scores[name].append(
                dict(
                    model_hash=key,
                    start=start,
                    step=step,
                    val_mse=float(model.selected.mse[task]),
                    trajectory_val_mse=model.trajectory_mse[task].tolist(),
                    **previous.metric_values(score, alignment, task),
                )
            )
            if name == "fourier":
                tensors = (frozen.center[task], frozen.scale[task], frozen.weights[task])
                readout_hash = digest(torch.cat([value.flatten() for value in tensors]))
                frozen_hash = sha256(bytes.fromhex(key + readout_hash)).hexdigest()
                scores[DIAGNOSTIC].append(
                    dict(
                        model_hash=frozen_hash,
                        source_model_hash=key,
                        slope=float((frozen.weights[task] / frozen.scale[task]).item()),
                        **previous.metric_values(frozen_scores, alignment, task),
                    )
                )
    return [dict(zip(scores, fits, strict=True)) for fits in zip(*scores.values(), strict=True)]


@torch.no_grad()
def synthetic(stage, seed, identity):
    x, noisy, teacher, rms, calibration = fd.prepare(seed)
    columns = previous.task_columns(stage)
    y = noisy[:, columns].T
    bank = synthetic_bank(teacher, stage)
    draws = sf.directions(seed, f.SLOTS)

    start = perf_counter()
    models = df.fit_pair(
        x[: f.FIT], x[f.RANK_END :], y[:, : f.FIT], y[:, f.RANK_END :], *bank, stage, draws
    )
    joint_seconds = perf_counter() - start
    start = perf_counter()
    frozen = df.fit_frozen_linear(models["fourier"], x[: f.FIT], y[:, : f.FIT])
    linear_seconds = perf_counter() - start

    test = fd.u.inputs(seed, "test", fd.u.TEST)
    truth, hidden = teacher.targets(test)
    fits = records(models, frozen, test, truth[:, columns].T, hidden[:, columns].T)
    return [
        dict(
            code_identity=identity,
            seed=seed,
            family=family,
            n=fd.u.N,
            noise_sd=float(fd.u.p.NOISE * rms[columns][task]),
            draws_hash=digest(draws[: sf.STARTS - 1]),
            bank_hash=bank_hash(bank, task),
            dataset_metadata=fd.metadata(
                x, noisy, teacher, calibration, test, truth, hidden, columns.start + task
            ),
            fits=fits[task],
            timing=dict(joint=joint_seconds, frozen_linear=linear_seconds),
        )
        for task, family in enumerate(families(stage))
    ]


@torch.no_grad()
def housing(seed, identity, *, smoke=False):
    data = previous.real_data.load_data(previous.real_data.Cell(HOUSING, seed, (), smoke=smoke))
    fit, val, test = data.fit, data.val, data.test
    bank, reference = housing_bank(seed, fit)
    start = perf_counter()
    models = df.fit_pair(fit.x, val.x, fit.y.T, val.y.T, *bank, "abs", None, ridge_only=True)
    joint_seconds = perf_counter() - start
    start = perf_counter()
    frozen = df.fit_frozen_linear(models["fourier"], fit.x, fit.y.T)
    linear_seconds = perf_counter() - start
    start = perf_counter()
    bias = fit.y.mean(0)
    predict, tensors, losses = previous.flat_baseline(fit, val, fit.y - bias, bias, *reference)
    ref_seconds = perf_counter() - start
    best = int(losses.argmin())
    flat = dict(
        alpha=previous.coupled.ALPHAS[best],
        losses=losses.tolist(),
        val_mse=float(losses[best]),
        test_r2=float(r2((predict(test.x) + bias).T, test.y.T)),
        model_hash=digest(torch.cat([value.flatten() for value in (*tensors, bias)])),
    )
    fits = records(models, frozen, test.x, test.y.T)[0]
    return [
        dict(
            code_identity=identity,
            seed=seed,
            family=HOUSING,
            n=[len(fit.x), len(val.x), len(test.x)],
            bank_hash=bank_hash(bank, 0),
            shared_features_hash=digest(torch.cat([value.flatten() for value in reference])),
            dataset_metadata=data.metadata,
            fits={**fits, "flat256": flat},
            timing=dict(joint=joint_seconds, frozen_linear=linear_seconds, flat256=ref_seconds),
        )
    ]
