"""Matched mutation ranking and final scalar-only feedback for the joint pilot."""

from dataclasses import dataclass
from time import perf_counter

import fitness as f
import scalar_feedback as sf
import torch
from torch.nn.functional import normalize

ff = f.ff
BANKS = ("frozen", "post8", "during8", "post32")
ROUND_COUNTS = {"post8": 8, "during8": 8, "post32": 32}
RANK_STEPS = 3
ARMS = ("ridge", "ridge_path", "guided")
OUTER = "fourier"
digest = f.fd.u.p.digest


def innovations(seed):
    """Keep the historical eight-round prefix and reserve an independent extension."""
    old = f.innovations(seed)
    extension = torch.randn(
        24,
        f.SLOTS,
        3,
        dtype=old.dtype,
        generator=f.fd.u.p.subrng(seed, "fitness_directions_extension"),
    )
    return torch.cat((old, extension))


def evaluation(a, w, target, *, needs_update):
    """Fit a Fourier decoder and take one scalar feedback update if requested."""
    z = w @ a
    raw = f.outer_features(z, OUTER)
    readout = ff._Ridge.fit(raw, target, ff.OUTER_ALPHA)
    if needs_update:
        residual = target[:, 0, :, 0].unsqueeze(1) - readout.predict(raw).squeeze(-2)
        w = sf.update(a, w, z, sf.sensitivity(z, raw, readout, OUTER), residual)
    return readout, w


@dataclass
class GuidedSearch:
    center: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor
    selected: sf.Candidate
    starts: torch.Tensor
    steps: torch.Tensor
    trajectory_mse: torch.Tensor

    def predict(self, raw):
        z = self.selected.w @ ((raw - self.center) / self.scale)
        pred = (
            self.selected.readout.predict(f.outer_features(z, OUTER)).squeeze(-2)
            + self.bias[:, None]
        )
        return z, pred

    def model_hash(self, task, arm):
        return sf.Search.model_hash(self, task, arm)


def guided(fit_raw, val_raw, y, y_val, draws, *, ridge_only=False):
    """Use the historical feedback path and candidate ordering without the random arm."""
    bias = y.mean(-1, keepdim=True)
    target = (y - bias)[:, None, :, None]
    first = ff._Ridge.fit(fit_raw[:, None], target, ff.ALPHA)
    center, scale = first.center[:, 0], first.scale[:, 0]
    a, a_val = (fit_raw - center) / scale, (val_raw - center) / scale
    initial = first.weights.squeeze(-1)
    if not ridge_only:
        initial = torch.cat((initial, draws[: sf.STARTS - 1].expand(len(a), -1, -1)), 1)
    w = sf.unit_index(a, initial)
    steps = []
    for step in range(sf.STEPS + 1):
        readout, after = evaluation(a, w, target, needs_update=step < sf.STEPS)
        pred = readout.predict(f.outer_features(w @ a_val, OUTER)).squeeze(-2) + bias[:, None]
        steps.append(sf.Candidate(w, readout, f.mse(pred, y_val[:, None])))
        w = after
    trajectory = torch.stack([step.mse for step in steps], dim=1)
    path = sf.join(steps)
    starts = initial.size(1)
    best = path.mse.argmin(1)
    ridge_step = trajectory[:, :, 0].argmin(1)
    zeros = torch.zeros_like(best)
    selected = sf.join([path.take(zeros), path.take(ridge_step * starts), path.take(best)])
    return GuidedSearch(
        center,
        scale,
        bias,
        selected,
        torch.stack((zeros, zeros, best % starts), dim=1),
        torch.stack((zeros, ridge_step, best // starts), dim=1),
        trajectory,
    )


def proposal(directions, perturbation, round_number):
    return normalize(
        perturbation if round_number % f.RESTART == 0 else directions + f.STEP * perturbation,
        dim=-1,
    ).expand_as(directions)


def accepted(directions, children, winner):
    slots = torch.arange(1, f.SLOTS + 1, device=directions.device)
    return torch.where((winner[:, None] == slots)[..., None], children, directions)


def rank_candidates(raw, bias, target, y_rank, *, during):
    """Score every fresh bank on the rank suffix, after either zero or three updates."""
    train, rank = raw[..., : f.FIT], raw[..., f.FIT :]
    ridge = ff._Ridge.fit(train, target, ff.ALPHA)
    if not during:
        readout = f.Downstream.fit(ridge.predict(train).squeeze(-2) + bias, target, OUTER)
        pred = readout.predict(ridge.predict(rank).squeeze(-2) + bias, bias, OUTER)
    else:
        a = ((train - ridge.center) / ridge.scale).flatten(0, 1)
        a_rank = ((rank - ridge.center) / ridge.scale).flatten(0, 1)
        w = sf.unit_index(a, ridge.weights.mT.flatten(0, 1))
        local_target = target.expand(-1, train.size(1), -1, -1).flatten(0, 1)[:, None]
        for step in range(RANK_STEPS + 1):
            readout, w = evaluation(a, w, local_target, needs_update=step < RANK_STEPS)
        pred = readout.predict(f.outer_features(w @ a_rank, OUTER)).squeeze(-2)
        pred = pred.reshape(*train.shape[:2], -1) + bias
    return f.mse(pred, y_rank)


def evolve(x, y, frozen, frozen_raw, noise, kind, *, during):
    """Keep the parent first and reuse its already-computed ranking score."""
    label_bias = y[:, None, : f.FIT].mean(-1, keepdim=True)
    target = (y[:, None, : f.FIT] - label_bias).unsqueeze(-1)
    y_rank = y[:, None, f.FIT :]
    start = perf_counter()
    directions = frozen
    history = []
    bank8 = None
    elapsed8 = None
    parent = rank_candidates(frozen_raw[:, None], label_bias, target, y_rank, during=during)
    for number, perturbation in enumerate(noise, start=1):
        children = proposal(directions, perturbation, number)
        child_raw = f.offspring(f.activities(x, directions, kind), f.activities(x, children, kind))
        child_scores = rank_candidates(child_raw, label_bias, target, y_rank, during=during)
        scores = torch.cat((parent, child_scores), dim=1)
        winner = scores.argmin(1)
        history.append((scores, winner))
        parent = scores.gather(1, winner[:, None])
        directions = accepted(directions, children, winner)
        if number == ROUND_COUNTS["post8"]:
            bank8 = directions
            elapsed8 = perf_counter() - start
    return directions, bank8, history, (elapsed8, perf_counter() - start)
