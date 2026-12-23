"""Cross the exact activity bank with privileged first-stage supervision."""

import time
from dataclasses import dataclass, fields

import fitness as f
import torch
from torch.nn.functional import cosine_similarity

fd, ff = f.fd, f.ff
FAMILIES = fd.TRANSFER
FAMILY_KINDS = tuple(family.split("_")[0].removeprefix("turned") for family in FAMILIES)
KIND_ROWS = {
    kind: slice(FAMILY_KINDS.index(kind), len(FAMILY_KINDS) - FAMILY_KINDS[::-1].index(kind))
    for kind in f.KINDS
}
POPULATION_ROWS = 65536
POPULATION_STREAM = "diagnosis_population"
CELLS = ("e_y", "t_y", "e_h", "t_h", "t_population")
EVALUATED = (*CELLS, "h", "next", "flat")
HIDDEN_FITS = ("e_h", "t_h")
HASH_KEYS = fd.HASH_KEYS | {"fit_hidden", "population_x", "population_y"}


def exact_bank(teacher, x):
    return torch.cat(
        [
            activities.T.expand(KIND_ROWS[kind].stop - KIND_ROWS[kind].start, 1, -1, -1)
            for kind, activities in zip(f.KINDS, teacher.bank(x @ teacher.rotation), strict=True)
        ]
    )


def evolved_bank(models, x, features):
    return torch.cat(
        [models[f"next_{kind}"].raw(x, features)[KIND_ROWS[kind]] for kind in f.KINDS]
    )


def labels(y):
    y = y.T[:, None]
    bias = y.mean(-1, keepdim=True)
    return bias, (y - bias).unsqueeze(-1)


@dataclass
class Readout:
    first: ff._Ridge
    first_bias: torch.Tensor
    last: f.Downstream

    @classmethod
    def fit(cls, raw, target, fit_raw, bias, centered, outer):
        first_bias, first_target = labels(target)
        first = ff._Ridge.fit(raw, first_target, ff.ALPHA)
        z = first.predict(fit_raw).squeeze(-2) + first_bias
        return cls(first, first_bias, f.Downstream.fit(z, centered, outer))

    def predict(self, raw, bias, outer):
        z = self.first.predict(raw).squeeze(-2) + self.first_bias
        return z[:, 0], self.last.predict(z, bias, outer)[:, 0]


def fit_references(teacher, x, y, models, features, pop_x, outer):
    """Fit all privileged references after the ordinary models are frozen."""
    _, hidden = teacher.targets(x)
    hidden = hidden[:, f.TRANSFER]
    pop_y = teacher.targets(pop_x)[0][:, f.TRANSFER]
    exact = exact_bank(teacher, x)
    evolved = evolved_bank(models, x, features)
    bias, centered = labels(y)
    refs = {
        "e_h": Readout.fit(evolved, hidden, evolved, bias, centered, outer),
        "t_y": Readout.fit(exact, y, exact, bias, centered, outer),
        "t_h": Readout.fit(exact, hidden, exact, bias, centered, outer),
        "t_population": Readout.fit(
            exact_bank(teacher, pop_x), pop_y, exact, bias, centered, outer
        ),
    }
    control = f.Downstream.fit(hidden.T[:, None], centered, outer)
    return refs, control, hidden, pop_y


def digest(task, bias, last, first=None, first_bias=None):
    tensors = [bias[task], last.center[task], last.scale[task]]
    tensors.extend(getattr(last.ridge, field.name)[task] for field in fields(last.ridge))
    if first is not None:
        tensors.append(first_bias[task])
        tensors.extend(getattr(first, field.name)[task] for field in fields(first))
    return fd.u.p.digest(torch.cat([tensor.flatten() for tensor in tensors]))


def ref_scores(refs, control, models, bias, outer, test, features, teacher, truth, hidden):
    predictions = {name: [] for name in (*refs, "h")}
    for v, a, h in zip(
        test.split(ff._CHUNK), features.split(ff._CHUNK), hidden.split(ff._CHUNK), strict=True
    ):
        exact = exact_bank(teacher, v)
        evolved = evolved_bank(models, v, a)
        for name, model in refs.items():
            raw = evolved if name == "e_h" else exact
            predictions[name].append(model.predict(raw, bias, outer))
        z = h.T[:, None]
        predictions["h"].append((z[:, 0], control.predict(z, bias, outer)[:, 0]))
    h_centered = (hidden - hidden.mean(0)).T
    scores = {}
    for name, chunks in predictions.items():
        z, pred = (torch.cat(stage, dim=1) for stage in zip(*chunks, strict=True))
        alignment = cosine_similarity(z - z.mean(1, keepdim=True), h_centered).square()
        scores[name] = dict(second=fd.md.scores(pred, truth), alignment=alignment)
        if name != "h":
            target = hidden if name in HIDDEN_FITS else truth
            scores[name]["first"] = fd.md.scores(z, target)
    return scores


@torch.no_grad()
def batch(seed, identity, outer):
    x, noisy, teacher, rms, calibration = fd.prepare(seed)
    y = noisy[:, f.TRANSFER].contiguous()
    features = teacher.features(x)
    start = time.perf_counter()
    models, bias, errors, choices, _ = f.fit(
        x, features, teacher.directions[:, :12], y, f.innovations(seed), outer
    )
    menu = f.MENUS["next"]
    chosen = [menu[index] for index in choices["next"].tolist()]
    pop_x = fd.u.inputs(seed, POPULATION_STREAM, POPULATION_ROWS)
    refs, control, fit_hidden, pop_y = fit_references(
        teacher, x[: f.FIT], y[: f.FIT], models, features[: f.FIT], pop_x, outer
    )
    seconds = time.perf_counter() - start

    # The ordinary chooser and every fitted parameter precede even the test draw.
    test = fd.u.inputs(seed, "test", fd.u.TEST)
    truth_all, hidden_all = teacher.targets(test)
    truth, hidden = truth_all[:, f.TRANSFER], hidden_all[:, f.TRANSFER]
    test_features = teacher.features(test)
    ordinary = {
        name: f.test_scores(models[name], bias, outer, test, test_features, truth, hidden)
        for name in sorted({"flat", *chosen, *f.EVOLVED["next"]})
    }
    scores = ref_scores(
        refs, control, models, bias, outer, test, test_features, teacher, truth, hidden
    )
    pop_hashes = fd.u.metadata(population_x=pop_x)

    def ordinary_record(name, j, first=False):
        metrics = ordinary[name] if first else {"second": ordinary[name]["second"]}
        return dict(
            model_hash=models[name].digest(j, bias),
            **{key: float(v[j]) for key, v in metrics.items()},
        )

    rows = []
    for j, (family, kind) in enumerate(zip(FAMILIES, FAMILY_KINDS, strict=True)):
        idx = len(fd.PRIMARY) + j
        metadata = fd.metadata(x, noisy, teacher, calibration, test, truth_all, hidden_all, idx)
        extra = fd.u.metadata(fit_hidden=fit_hidden[:, j], population_y=pop_y[:, j])
        fits = {
            name: dict(
                model_hash=digest(j, bias, model.last, model.first, model.first_bias),
                **{key: float(value[j]) for key, value in scores[name].items()},
            )
            for name, model in refs.items()
        }
        fits["h"] = dict(
            model_hash=digest(j, bias, control),
            **{key: float(value[j]) for key, value in scores["h"].items()},
        )
        fits["e_y"] = ordinary_record(f"next_{kind}", j, first=True)
        fits["next"] = ordinary_record(chosen[j], j)
        fits["flat"] = ordinary_record("flat", j)
        rows.append(
            dict(
                code_identity=identity,
                seed=seed,
                family=family,
                n=fd.u.N,
                noise_sd=float(fd.u.p.NOISE * rms[idx]),
                batch_fit_seconds=seconds,
                dataset_metadata={
                    key: metadata[key] | extra[key] | pop_hashes[key] for key in metadata
                },
                next_choice=chosen[j],
                validation_mse={name: float(errors[name]["val_second"][j]) for name in menu},
                fits=fits,
            )
        )
    return rows
