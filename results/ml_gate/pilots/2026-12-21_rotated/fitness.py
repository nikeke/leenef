"""Evolve six projection directions using immediate or downstream validation error."""

import time
from dataclasses import dataclass, fields

import forward_data as fd
import forward_fit as ff
import torch
from torch.nn.functional import cosine_similarity, normalize

FIT, RANK_END = 2500, 3250
ROUNDS, SLOTS, RESTART = 8, 6, 4
STEP = 0.3
KINDS = ("abs", "wave")
ARMS = ("frozen", "now", "next")
FIXED = ("flat", *ff.GROUPS)
EVOLVED = {arm: tuple(f"{arm}_{kind}" for kind in KINDS) for arm in ARMS[1:]}
MENUS = {"frozen": FIXED, **{arm: (*FIXED, *names) for arm, names in EVOLVED.items()}}
NAMES = (*FIXED, *(name for names in EVOLVED.values() for name in names))
TRANSFER = slice(len(fd.PRIMARY), len(fd.GRID))


def innovations(seed):
    return torch.randn(
        ROUNDS, SLOTS, 3, dtype=fd.u.p.DTYPE, generator=fd.u.p.subrng(seed, "fitness_directions")
    )


def activities(x, directions, kind):
    phase = directions @ x.T
    if kind == "abs":
        return phase.abs()
    return fd.g.ACTS[2](phase * x.new_tensor([1.25, 2.5] * 3)[:, None])


def offspring(raw, replacement):
    """[task, alternative, slot, row], with one replacement per alternative."""
    diagonal = torch.eye(SLOTS, dtype=torch.bool, device=raw.device)[None, :, :, None]
    return torch.where(diagonal, replacement[:, None], raw[:, None])


def mse(pred, targets):
    return (pred - targets).square().mean(-1)


def pick(parent, children, choice):
    joined = torch.cat((parent, children), dim=1)
    return joined[torch.arange(len(choice)), choice][:, None]


def pick_ridge(parent, children, choice):
    return ff._Ridge(
        *(pick(getattr(parent, f.name), getattr(children, f.name), choice) for f in fields(parent))
    )


def outer_features(z, outer):
    return ff._outer_features(z.flatten(0, 1)[:, None], outer).unflatten(0, z.shape[:2])


@dataclass
class Downstream:
    center: torch.Tensor
    scale: torch.Tensor
    ridge: ff._Ridge

    @classmethod
    def fit(cls, first, centered, outer):
        center, scale = ff._normalizer(first)
        z = (first - center) / scale
        return cls(
            center, scale, ff._Ridge.fit(outer_features(z, outer), centered, ff.OUTER_ALPHA)
        )

    def predict(self, first, bias, outer):
        z = (first - self.center) / self.scale
        return self.ridge.predict(outer_features(z, outer)).squeeze(-2) + bias

    def select(self, children, choice):
        return Downstream(
            pick(self.center, children.center, choice),
            pick(self.scale, children.scale, choice),
            pick_ridge(self.ridge, children.ridge, choice),
        )


@dataclass
class Candidate:
    first: ff._Ridge
    second: Downstream | None
    columns: slice
    directions: torch.Tensor | None = None
    kind: str | None = None
    changed: torch.Tensor | None = None

    def raw(self, x, features):
        fixed = features.T[self.columns]
        if self.directions is None:
            return fixed
        raw = activities(x, self.directions, self.kind)[:, None]
        return torch.where(self.changed[:, None, None, None], raw, fixed)

    def predict(self, raw, bias, outer):
        first = self.first.predict(raw).squeeze(-2) + bias
        second = first if self.second is None else self.second.predict(first, bias, outer)
        return first[:, 0], second[:, 0]

    def digest(self, task, bias):
        tensors = [bias[task]]
        tensors.extend(getattr(self.first, f.name)[task] for f in fields(self.first))
        if self.second is not None:
            tensors.extend((self.second.center[task], self.second.scale[task]))
            tensors.extend(
                getattr(self.second.ridge, f.name)[task] for f in fields(self.second.ridge)
            )
        if self.directions is not None:
            tensors.append(self.directions[task])
        return fd.u.p.digest(torch.cat([v.flatten() for v in tensors]))


def evolve(x, features, directions, base, y, bias, centered, noise, outer, arm):
    """Search one six-neuron group, retaining the already fitted winning model."""
    x = x[:RANK_END]
    directions = directions.expand(len(y), -1, -1)
    first, second = base.first, base.second
    rank = slice(FIT, RANK_END)
    parent_first, parent_second = base.predict(base.raw(x[rank], features[rank]), bias, outer)
    parent_mse = mse(parent_first[:, None], y[..., rank])
    parent_objective = mse(parent_second[:, None], y[..., rank]) if arm == "next" else parent_mse
    history = []
    changed = torch.zeros(len(y), dtype=torch.bool, device=x.device)
    slots = torch.arange(1, SLOTS + 1, device=x.device)
    for round_number, perturbation in enumerate(noise, start=1):
        refreshed = round_number % RESTART == 0
        proposal = normalize(
            perturbation if refreshed else directions + STEP * perturbation, dim=-1
        )
        # A refresh uses the same new directions in every task.
        proposal = proposal.expand_as(directions)
        raw = offspring(activities(x, directions, base.kind), activities(x, proposal, base.kind))
        child = ff._Ridge.fit(raw[..., :FIT], centered, ff.ALPHA)
        child_rank = child.predict(raw[..., rank]).squeeze(-2) + bias
        child_mse = mse(child_rank, y[..., rank])
        child_objective = child_mse
        if arm == "next":
            child_train = child.predict(raw[..., :FIT]).squeeze(-2) + bias
            child_second = Downstream.fit(child_train, centered, outer)
            child_objective = mse(child_second.predict(child_rank, bias, outer), y[..., rank])
        objectives = torch.cat((parent_objective, child_objective), dim=1)
        immediate = torch.cat((parent_mse, child_mse), dim=1)
        winner = objectives.argmin(1)
        changed |= winner != 0
        history.append((winner.tolist(), objectives.tolist(), immediate.tolist()))
        parent_mse = immediate.gather(1, winner[:, None])
        parent_objective = objectives.gather(1, winner[:, None])
        first = pick_ridge(first, child, winner)
        if arm == "next":
            second = second.select(child_second, winner)
        directions = torch.where((winner[:, None] == slots)[..., None], proposal, directions)
    if arm == "now":
        first_train = first.predict(activities(x[:FIT], directions, base.kind)[:, None]).squeeze(
            -2
        )
        downstream = Downstream.fit(first_train + bias, centered, outer)
        second = second.select(downstream, changed.long())
    return Candidate(first, second, base.columns, directions, base.kind, changed), history


@torch.no_grad()
def fit(x, features, directions, noisy, noise, outer):
    """Return fixed and evolved predictors and choices from the final noisy suffix."""
    if outer not in ("fourier", "abs"):
        raise ValueError(f"unknown outer basis {outer!r}")
    y = noisy.T[:, None]
    bias = y[..., :FIT].mean(-1, keepdim=True)
    centered = (y[..., :FIT] - bias).unsqueeze(-1)
    candidates = {}
    for name, columns in zip(FIXED, (slice(None), *ff._COLUMNS), strict=True):
        raw = features[:FIT, columns].T[None, None].expand(len(y), -1, -1, -1)
        first = ff._Ridge.fit(raw, centered, ff.ALPHA)
        second = None
        if name != "flat":
            first_train = first.predict(raw).squeeze(-2) + bias
            second = Downstream.fit(first_train, centered, outer)
        candidates[name] = Candidate(first, second, columns, kind=name)
    histories = {}
    for arm, names in EVOLVED.items():
        for i, (kind, name) in enumerate(zip(KINDS, names, strict=True)):
            bank = directions[:, i * SLOTS : (i + 1) * SLOTS].T
            candidates[name], histories[name] = evolve(
                x, features, bank, candidates[kind], y, bias, centered, noise, outer, arm
            )
    errors = {}
    for name, model in candidates.items():
        first, second = model.predict(model.raw(x[FIT:], features[FIT:]), bias, outer)
        rank_rows = RANK_END - FIT
        first_sq = (first - noisy[FIT:].T).square()
        second_sq = (second - noisy[FIT:].T).square()
        errors[name] = dict(
            rank_first=first_sq[:, :rank_rows].mean(1),
            rank_second=second_sq[:, :rank_rows].mean(1),
            val_first=first_sq[:, rank_rows:].mean(1),
            val_second=second_sq[:, rank_rows:].mean(1),
        )
    choices = {
        arm: torch.stack([errors[name]["val_second"] for name in menu], dim=1).argmin(1)
        for arm, menu in MENUS.items()
    }
    return candidates, bias, errors, choices, histories


def test_scores(model, bias, outer, test, features, truth, hidden):
    predictions = [
        model.predict(model.raw(v, a), bias, outer)
        for v, a in zip(test.split(ff._CHUNK), features.split(ff._CHUNK), strict=True)
    ]
    first, second = (torch.cat(stage, dim=1) for stage in zip(*predictions, strict=True))
    correlation = cosine_similarity(
        first - first.mean(1, keepdim=True), (hidden - hidden.mean(0)).T
    )
    return dict(
        first=fd.md.scores(first, truth),
        second=fd.md.scores(second, truth),
        alignment=correlation.square(),
    )


@torch.no_grad()
def batch(seed, identity, outer):
    x, noisy, teacher, rms, calibration = fd.prepare(seed)
    y = noisy[:, TRANSFER].contiguous()
    noise = innovations(seed)
    start = time.perf_counter()
    models, bias, errors, choices, histories = fit(
        x, teacher.features(x), teacher.directions[:, :12], y, noise, outer
    )
    seconds = time.perf_counter() - start
    # All paths and final validation choices are frozen before the test draw.
    test = fd.u.inputs(seed, "test", fd.u.TEST)
    truth, hidden = teacher.targets(test)
    features = teacher.features(test)
    scores = {
        name: test_scores(
            model, bias, outer, test, features, truth[:, TRANSFER], hidden[:, TRANSFER]
        )
        for name, model in models.items()
    }
    return [
        dict(
            code_identity=identity,
            seed=seed,
            family=family,
            n=fd.u.N,
            noise_sd=float(fd.u.p.NOISE * rms[len(fd.PRIMARY) + j]),
            batch_fit_seconds=seconds,
            dataset_metadata=fd.metadata(
                x, noisy, teacher, calibration, test, truth, hidden, len(fd.PRIMARY) + j
            ),
            choices={arm: menu[choices[arm][j]] for arm, menu in MENUS.items()},
            fits={
                name: dict(
                    model_hash=models[name].digest(j, bias),
                    **{key: float(v[j]) for key, v in (errors[name] | scores[name]).items()},
                )
                for name in NAMES
            },
            history={
                name: [
                    dict(winner=winner[j], objective=obj[j], first=immediate[j])
                    for winner, obj, immediate in rounds
                ]
                for name, rounds in histories.items()
            },
        )
        for j, family in enumerate(fd.TRANSFER)
    ]
