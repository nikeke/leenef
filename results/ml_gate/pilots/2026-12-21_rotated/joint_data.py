"""Evaluate matched bank/scalar fitting protocols on synthetic and Housing tasks."""

from hashlib import sha256
from time import perf_counter

import joint_fit as jf
import joint_search as js
import scalar_data as sd
import torch
from torch.nn.functional import cosine_similarity

from benchmarks.ml_gate import coupled, real_data

f, sf, fd, ff = js.f, js.sf, sd.fd, sd.ff
digest = js.digest
HOUSING = "housing"
HOUSING_WIDTH = 32
FLAT_WIDTH = 256
JOINT_BANKS = ("frozen", "post8")
KINDS = {"first": "wave", "repeat": "wave", "transfer": "abs"}
BASELINES = ("linear", "flat32", "flat256")


def families(stage):
    if stage == HOUSING:
        return (HOUSING,)
    return tuple(name for name in fd.TRANSFER if name.startswith(f"turned{KINDS[stage]}_"))


def task_columns(kind):
    offset = fd.GRID.index(f"turned{kind}_wave_v0")
    return slice(offset, offset + len(sd.FAMILIES))


def synthetic_bank(teacher, x, kind, tasks):
    idx = f.KINDS.index(kind)
    directions = teacher.directions[:, idx * f.SLOTS : (idx + 1) * f.SLOTS].T
    raw = teacher.bank(x)[idx].T.expand(tasks, -1, -1)
    return directions.expand(tasks, -1, -1), raw


def raw_for_bank(x, directions, frozen_raw, changed, kind):
    return torch.where(changed[:, None, None], f.activities(x, directions, kind), frozen_raw)


def path_record(history, task):
    return [
        {"loss": float_list[task], "winner": selected[task]}
        for float_list, selected in (
            (scores.tolist(), winners.tolist()) for scores, winners in history
        )
    ]


def guided_records(search, bank_hashes, x, activities, truth, hidden=None):
    predictions = [search.predict(activities(part)) for part in x.split(ff._CHUNK)]
    z, pred = (torch.cat(parts, dim=-1) for parts in zip(*predictions, strict=True))
    scores = sd.r2(pred, truth[:, None])
    alignment = align(z, hidden[:, None]) if hidden is not None else None
    results = []
    for task, bank in enumerate(bank_hashes):
        fits = {}
        seen = {}
        for arm, name in enumerate(js.ARMS):
            key = search.model_hash(task, arm)
            metrics = seen.setdefault(key, metric_values(scores, alignment, (task, arm)))
            fits[name] = dict(
                model_hash=sha256(bytes.fromhex(bank + key)).hexdigest(),
                start=int(search.starts[task, arm]),
                step=int(search.steps[task, arm]),
                val_mse=float(search.selected.mse[task, arm]),
                **metrics,
            )
        results.append(dict(fits=fits, val_mse=search.trajectory_mse[task].tolist()))
    return results


def align(z, hidden):
    return cosine_similarity(
        z - z.mean(-1, keepdim=True), hidden - hidden.mean(-1, keepdim=True), dim=-1
    ).square()


def metric_values(scores, alignment, index):
    values = {"test_r2": float(scores[index])}
    if alignment is not None:
        values["alignment"] = float(alignment[index])
    return values


def joint_records(search, x, truth, hidden=None):
    predictions = [search.predict(part) for part in x.split(ff._CHUNK)]
    z, pred = (torch.cat(parts, dim=-1) for parts in zip(*predictions, strict=True))
    scores = sd.r2(pred, truth)
    alignment = align(z, hidden) if hidden is not None else None
    rows = []
    for task, (start, step) in enumerate(
        zip(search.starts.tolist(), search.steps.tolist(), strict=True)
    ):
        rows.append(
            dict(
                model_hash=search.model_hash(task),
                start=start,
                step=step,
                val_mse=float(search.trajectory_mse[task, step, start]),
                trajectory_val_mse=search.trajectory_mse[task].tolist(),
                **metric_values(scores, alignment, task),
            )
        )
    return rows


@torch.no_grad()
def synthetic(stage, seed, identity):
    kind = KINDS[stage]
    names = families(stage)
    columns = task_columns(kind)
    x, noisy, teacher, rms, calibration = fd.prepare(seed)
    y = noisy[:, columns].T
    noise = js.innovations(seed)
    draws = sf.directions(seed, f.SLOTS)
    directions, frozen_raw = synthetic_bank(teacher, x, kind, len(names))
    args = (x[: f.RANK_END], y[:, : f.RANK_END], directions, frozen_raw[..., : f.RANK_END])
    post32, post8, post_history, post_times = js.evolve(*args, noise, kind, during=False)
    during8, _, during_history, during_times = js.evolve(
        *args, noise[: f.ROUNDS], kind, during=True
    )
    bank_directions = dict(frozen=directions, post8=post8, during8=during8, post32=post32)
    histories = dict(post8=post_history[: f.ROUNDS], during8=during_history, post32=post_history)
    changed = {
        key: torch.stack([winner != 0 for _, winner in path]).any(0)
        for key, path in histories.items()
    }
    gains = x.new_tensor([1.25, 2.5] * 3 if kind == "wave" else [1.0] * f.SLOTS)
    centers = x.new_zeros(f.SLOTS, x.size(1))
    choices, fit_seconds, joint, joint_seconds = {}, {}, {}, {}
    first_slate = js.proposal(directions, noise[0], 1)
    for key, bank in bank_directions.items():
        raw = (
            frozen_raw
            if key == "frozen"
            else raw_for_bank(x, bank, frozen_raw, changed[key], kind)
        )
        start = perf_counter()
        choices[key] = js.guided(
            raw[..., : f.FIT], raw[..., f.RANK_END :], y[:, : f.FIT], y[:, f.RANK_END :], draws
        )
        fit_seconds[key] = perf_counter() - start
        if key in JOINT_BANKS:
            start = perf_counter()
            joint[key] = jf.fit(
                x[: f.FIT],
                x[f.RANK_END :],
                y[:, : f.FIT],
                y[:, f.RANK_END :],
                bank,
                gains,
                centers,
                kind,
                draws,
            )
            joint_seconds[key] = perf_counter() - start
    flat_y = y[:, : f.FIT]
    bias = flat_y.mean(-1, keepdim=True)
    start = perf_counter()
    flat = ff._Ridge.fit(teacher.features(x[: f.FIT]).T, (flat_y - bias).T, ff.ALPHA)
    flat_seconds = perf_counter() - start

    # Every selection is frozen before the independent test draw and clean targets.
    test = fd.u.inputs(seed, "test", fd.u.TEST)
    full_truth, full_hidden = teacher.targets(test)
    truth, hidden = full_truth[:, columns].T, full_hidden[:, columns].T
    flat_r2 = sd.r2(flat.predict(teacher.features(test).T) + bias, truth)
    banks = {
        key: [digest(bank[j]) for j in range(len(names))] for key, bank in bank_directions.items()
    }

    results = {}

    def bank_test(part, bank, mask):
        _, raw = synthetic_bank(teacher, part, kind, len(names))
        return raw if mask is None else raw_for_bank(part, bank, raw, mask, kind)

    for key, search in choices.items():
        bank, mask = bank_directions[key], changed.get(key)
        results[key] = guided_records(
            search, banks[key], test, lambda v: bank_test(v, bank, mask), truth, hidden
        )
    joint_results = {
        key: joint_records(search, test, truth, hidden) for key, search in joint.items()
    }
    return [
        dict(
            code_identity=identity,
            seed=seed,
            family=name,
            n=fd.u.N,
            noise_sd=float(fd.u.p.NOISE * rms[columns][j]),
            draws_hash=digest(draws[: sf.STARTS - 1]),
            innovations_hash=digest(noise),
            first_slate_hash=digest(first_slate[j]),
            bank_hashes={key: values[j] for key, values in banks.items()},
            dataset_metadata=fd.metadata(
                x, noisy, teacher, calibration, test, full_truth, full_hidden, columns.start + j
            ),
            # Post8 is exactly the prefix of the saved Post32 trajectory.
            paths={key: path_record(histories[key], j) for key in ("post32", "during8")},
            banks={key: values[j] for key, values in results.items()},
            joint={key: values[j] for key, values in joint_results.items()},
            flat49_r2=float(flat_r2[j]),
            timing=dict(
                banking=dict(post8=post_times[0], post32=post_times[1], during8=during_times[1]),
                guided=fit_seconds,
                joint=joint_seconds,
                flat49=flat_seconds,
            ),
        )
        for j, name in enumerate(names)
    ]


def flat_baseline(fit, val, centered, bias, e, g, c):
    weights, offsets, decoders, _ = coupled.fit_decoders(fit.x, centered, e, g, c, coupled.ALPHAS)
    all_models = coupled.AbsFit(weights, offsets, torch.cat(decoders, dim=1), 0.0)
    losses = (all_models.predict(val.x) - (val.y - bias)).square().mean(0)
    best = int(losses.argmin())
    model = coupled.AbsFit(weights, offsets, decoders[best], coupled.ALPHAS[best])
    return model.predict, [weights, offsets, model.D], losses


@torch.no_grad()
def housing(seed, identity, *, smoke=False):
    data = real_data.load_data(real_data.Cell(HOUSING, seed, (), smoke=smoke))
    fit, val = data.fit, data.val
    e, g, c = coupled.shared_features(seed, 0, FLAT_WIDTH, fit.x.size(1))
    centers = fit.x[(c[:HOUSING_WIDTH] * len(fit.x)).long()]
    e_bank, g_bank = e[None, :HOUSING_WIDTH], g[:HOUSING_WIDTH]
    draws = sf.directions(seed, HOUSING_WIDTH)

    def activities(x):
        return jf.activities(x, e_bank, g_bank, centers, "abs")

    times = {}
    start = perf_counter()
    guided = js.guided(activities(fit.x), activities(val.x), fit.y.T, val.y.T, draws)
    times["guided"] = perf_counter() - start
    start = perf_counter()
    joint = jf.fit(
        fit.x, val.x, fit.y.T, val.y.T, e_bank, g_bank, centers, "abs", draws, ridge_only=True
    )
    times["joint"] = perf_counter() - start
    start = perf_counter()
    coordinates = js.guided(fit.x.T[None], val.x.T[None], fit.y.T, val.y.T, None, ridge_only=True)
    times["coordinates"] = perf_counter() - start
    start = perf_counter()
    bias = fit.y.mean(0)
    y = fit.y - bias
    linear = [ff._Ridge.fit(fit.x.T, y, (alpha, "trace")) for alpha in coupled.ALPHAS]
    linear_loss = (
        (torch.cat([m.predict(val.x.T).T for m in linear], 1) + bias - val.y).square().mean(0)
    )
    selected = linear[int(linear_loss.argmin())]
    baselines = {
        "linear": (
            lambda x: selected.predict(x.T).T,
            [selected.center, selected.scale, selected.weights],
            linear_loss,
        ),
        "flat32": flat_baseline(fit, val, y, bias, e[:HOUSING_WIDTH], g_bank, c[:HOUSING_WIDTH]),
        "flat256": flat_baseline(fit, val, y, bias, e, g, c),
    }
    times["baselines"] = perf_counter() - start

    test = data.test
    bank_hash = digest(torch.cat((e_bank.flatten(), g_bank, centers.flatten())))
    coordinate_hash = digest(fit.x)
    baseline_scores = {}
    for name, (predict, tensors, losses) in baselines.items():
        best = int(losses.argmin())
        baseline_scores[name] = dict(
            alpha=coupled.ALPHAS[best],
            losses=losses.tolist(),
            val_mse=float(losses[best]),
            test_r2=float(sd.r2((predict(test.x) + bias).T, test.y.T)),
            model_hash=digest(torch.cat([value.flatten() for value in (*tensors, bias)])),
        )
    return [
        dict(
            code_identity=identity,
            seed=seed,
            family=HOUSING,
            n=[len(fit.x), len(val.x), len(test.x)],
            draws_hash=digest(draws[: sf.STARTS - 1]),
            bank_hash=bank_hash,
            shared_features_hash=digest(torch.cat((e.flatten(), g, c))),
            dataset_metadata=data.metadata,
            bank=guided_records(guided, [bank_hash], test.x, activities, test.y.T)[0],
            joint=joint_records(joint, test.x, test.y.T)[0],
            coordinates=guided_records(
                coordinates, [coordinate_hash], test.x, lambda x: x.T[None], test.y.T
            )[0],
            baselines=baseline_scores,
            timing=times,
        )
    ]
