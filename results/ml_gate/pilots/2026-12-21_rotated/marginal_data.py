"""Ordinary targets and a separate test of learning a hidden quadratic coordinate."""

import math

import run_compose as t
import torch

g, u = t.g, t.u
FAMILIES = (*t.FAMILIES, "rings", "visible_rings")
FREQUENCY = 5.0
CHUNK = 4000
DIAGNOSTICS = ("oracle_r2", "index_r2", "quadratic_r2", "shuffle_r2", "index_alignment")


def radius(x):
    return (x.square().sum(1) - 3) / math.sqrt(6)


def shells(x):
    h = radius(x)
    wave = g.ACTS[2](FREQUENCY * h)
    return torch.stack((wave, h + wave), 1)


class Teachers(t.Teachers):
    def __init__(self, seed, pop, calibration):
        self.seed = seed
        super().__init__(pop, calibration)
        self.shell_means = shells(calibration).mean(0)

    def targets(self, x):
        return torch.cat((super().targets(x), shells(x) - self.shell_means), 1)


def prepare(seed):
    x, noise, _ = u.p.streams(seed, 3, u.N)
    pop = u.neurons.Population(seed)
    calibration = u.inputs(seed, "calibration", u.CAL)
    teacher = Teachers(seed, pop, calibration)
    rms = teacher.targets(calibration).square().mean(0).sqrt()
    noisy = teacher.targets(x) + u.p.NOISE * noise[:, None] * rms
    return x, noisy, g.initial(pop.parameters()), teacher, rms, calibration


def metadata(x, noisy, teacher, calibration, test, truth, j):
    extra = {"shell_means": teacher.shell_means} if j >= len(t.FAMILIES) else {}
    return u.metadata(
        x=x,
        y=noisy[:, j],
        calibration=calibration,
        test=test,
        truth=truth[:, j],
        hidden_weights=teacher.weight,
        hidden_scales=teacher.scale,
        link_means=teacher.mean,
        **teacher.pop.parameters(),
        **extra,
    )


def quadratics(x):
    # Three coordinate squares and three squared unit pair sums span every
    # homogeneous quadratic in 3D. No radius or teacher directions supplied.
    i, j = torch.triu_indices(3, 3, 1)
    return torch.cat((x.square(), ((x[:, i] + x[:, j]) / math.sqrt(2)).square()), 1)


def harmonics(z):
    # Two phases of cos_sin per frequency, equivalent to a sine/cosine pair.
    frequencies = 0.4 * torch.arange(1, 15, dtype=z.dtype)
    phase = z * frequencies[None, :, None]
    return torch.cat((phase.cos(), phase.sin()), 1)


def decode(train, test, y):
    """Fit and transform batched designs, with training-only standardization."""
    values, center, scale = g.standardize(train)
    readout = g.solve_from_normal_equations(
        values @ values.mT, values @ y[:, :, None], alpha=g.ALPHA
    )
    return readout.mT @ values, readout.mT @ ((test - center) / scale)


def references(seed, x, noisy, test):
    """Fit diagnostic models independently of the mutation contest."""
    bias, y = t.c.s.labels(noisy)

    def known(v):
        wave = g.ACTS[2](FREQUENCY * radius(v))
        return torch.cat((v.square(), wave[:, None]), 1).T.expand(len(y), -1, -1)

    _, oracle = decode(known(x), known(test), y)
    train_q, test_q = (quadratics(v).T.expand(len(y), -1, -1) for v in (x, test))

    def predict_index(labels):
        train_h, test_h = decode(train_q, test_q, labels)
        z, center, scale = g.standardize(train_h)
        train_features = torch.cat((train_q, harmonics(z)), 1)
        test_features = torch.cat((test_q, harmonics((test_h - center) / scale)), 1)
        _, index = decode(train_features, test_features, y)
        return test_h[:, 0], index[:, 0] + bias[:, None]

    h, index = predict_index(y)
    perm = torch.randperm(len(x), generator=u.p.subrng(seed, "rings_permute"))
    _, shuffled = predict_index(y[:, perm])
    return {
        "oracle_r2": oracle[:, 0] + bias[:, None],
        "index_r2": index,
        "quadratic_r2": h + bias[:, None],
        "shuffle_r2": shuffled,
    }


def alignment(h, test):
    centered = h - h.mean(1, keepdim=True)
    r = radius(test)
    return torch.nn.functional.cosine_similarity(centered, (r - r.mean())[None]).square()


def scores(pred, truth):
    return 1 - (pred.T - truth).square().sum(0) / (truth - truth.mean(0)).square().sum(0)


def evaluate(models, x, noisy, teacher):
    import addition

    test = u.inputs(teacher.seed, "test", u.TEST)
    truth = teacher.targets(test)
    results = [dict(fits={}) for _ in FAMILIES]
    for age, frozen in models.items():
        batches = [addition.predict(frozen, v) for v in test.split(CHUNK)]
        for row in results:
            row["fits"][str(age)] = {}
        for arm, model in frozen.items():
            pred = torch.cat([chunk[arm] for chunk in batches], 1)
            for j, score in enumerate(scores(pred, truth).tolist()):
                results[j]["fits"][str(age)][arm] = dict(
                    r2=score,
                    train_objective=float(model.objective[j]),
                    slot=int(model.slot[j]),
                    model_hash=model.digest(j),
                )
    refs = references(teacher.seed, x, noisy[:, -2:], test)
    for row, value in zip(
        results[-2:], alignment(refs["quadratic_r2"], test).tolist(), strict=True
    ):
        row["index_alignment"] = value
    for k, pred in refs.items():
        for row, score in zip(results[-2:], scores(pred, truth[:, -2:]).tolist(), strict=True):
            row[k] = score
    return results, test, truth
