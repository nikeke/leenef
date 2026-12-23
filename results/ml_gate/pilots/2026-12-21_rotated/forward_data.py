"""Hidden scalar tasks for choosing a prediction to pass forward."""

import time

import forward_fit as ff
import marginal_data as md
import torch
from torch.nn.functional import normalize

u, g = md.u, md.g
KINDS = ("linear", "ellipsoid", "saddle", "abs", "wave", "mixed", "turnedabs", "turnedwave")
LEVELS = ("v0", "v03", "v1")
LINKS = ("wave", "fold")
GRID = tuple(f"{kind}_{link}_{level}" for kind in KINDS for link in LINKS for level in LEVELS)
PRIMARY, TRANSFER = GRID[:36], GRID[36:]
FAMILIES = (*GRID, "rings", "visible_rings")
HASH_KEYS = {
    "x",
    "y",
    "test",
    "truth",
    "calibration",
    "axes",
    "directions",
    "rotation",
    "weights",
    "centers",
    "scales",
    "means",
    "hidden",
}


class Teachers:
    def __init__(self, seed, calibration):
        p = u.p

        def draw(name, *shape):
            return torch.randn(*shape, dtype=p.DTYPE, generator=p.subrng(seed, "forward_" + name))

        self.axes = p.orthogonal(3, 3, p.subrng(seed, "forward_axes"))
        self.rotation = p.orthogonal(3, 3, p.subrng(seed, "forward_rotation"))
        # Six absolute values, six waves, and fourteen flat Fourier pairs.
        self.directions = normalize(draw("directions", 3, 26), dim=0)
        self.weights = normalize(draw("weights", 2, 6), dim=1)
        raw = self.raw(calibration)
        scales, centers = torch.std_mean(raw, dim=0, correction=0)
        # The mixed coordinate combines four standardized components.
        mixed = self.mix((raw - centers) / scales)
        sd, mean = torch.std_mean(mixed, dim=0, correction=0)
        self.scales = torch.cat((scales, sd))
        self.centers = torch.cat((centers, mean))
        self.means = self.links(calibration, self.latents(calibration)).mean(0)

    def bank(self, x):
        a, w = (x @ self.directions[:, :12]).split(6, dim=1)
        return a.abs(), g.ACTS[2](w * x.new_tensor([1.25, 2.5] * 3))

    def features(self, x):
        phase = (x @ self.directions[:, 12:]) * (0.4 * torch.arange(1, 15, dtype=x.dtype))
        return torch.cat((x, md.quadratics(x), *self.bank(x), phase.cos(), phase.sin()), 1)

    def raw(self, x):
        v = x @ self.axes
        forms = v.square() @ x.new_tensor([[1, 1], [0.55, -0.8], [0.2, 0.2]])
        a, w = self.bank(x)
        ta, tw = self.bank(x @ self.rotation)
        wa, ww = self.weights
        return torch.stack((v[:, 0], *forms.T, a @ wa, w @ ww, ta @ wa, tw @ ww), 1)

    @staticmethod
    def mix(h):
        return h[:, [0, 1, 3, 4]].sum(1, keepdim=True) / 2

    def latents(self, x):
        h = (self.raw(x) - self.centers[:-1]) / self.scales[:-1]
        mixed = (self.mix(h) - self.centers[-1]) / self.scales[-1]
        return torch.cat((h[:, :5], mixed, h[:, 5:]), 1)

    @staticmethod
    def links(x, h):
        outer = torch.stack((g.ACTS[2](4.25 * h), h.abs()), 2)
        grid = outer[..., None] + h[:, :, None, None] * x.new_tensor([0, 0.3, 1])
        return torch.cat((grid.flatten(1), md.shells(x)), 1)

    def targets(self, x):
        h = self.latents(x)
        hidden = torch.cat((h.repeat_interleave(6, dim=1), md.radius(x)[:, None].expand(-1, 2)), 1)
        return self.links(x, h) - self.means, hidden


def prepare(seed):
    x, noise, _ = u.p.streams(seed, 3, u.N)
    calibration = u.inputs(seed, "calibration", u.CAL)
    teacher = Teachers(seed, calibration)
    rms = teacher.targets(calibration)[0].square().mean(0).sqrt()
    noisy = teacher.targets(x)[0] + u.p.NOISE * noise[:, None] * rms
    return x, noisy, teacher, rms, calibration


def metadata(x, noisy, teacher, calibration, test, truth, hidden, j):
    return u.metadata(
        x=x,
        y=noisy[:, j],
        calibration=calibration,
        test=test,
        truth=truth[:, j],
        axes=teacher.axes,
        rotation=teacher.rotation,
        directions=teacher.directions,
        weights=teacher.weights,
        centers=teacher.centers,
        scales=teacher.scales,
        means=teacher.means,
        hidden=hidden[:, j],
    )


def batch(seed, identity, outer):
    x, noisy, teacher, rms, calibration = prepare(seed)
    start = time.perf_counter()
    features = teacher.features(x)
    model = ff.fit(features, noisy, outer)
    perm = torch.randperm(ff.PREFIX, generator=u.p.subrng(seed, "forward_permute"))
    null = ff.fit(features, noisy, outer, first_labels=noisy[perm])
    seconds = time.perf_counter() - start
    test = u.inputs(seed, "test", u.TEST)
    truth, hidden = teacher.targets(test)
    test_features = teacher.features(test)
    first, second, flat = model.predict(test_features)
    total = (truth - truth.mean(0)).square().sum(0)

    def score(pred):
        return 1 - (pred - truth.T[:, None]).square().sum(2) / total[:, None]

    alignment = torch.nn.functional.cosine_similarity(
        first - first.mean(2, keepdim=True), (hidden - hidden.mean(0)).T[:, None], dim=2
    ).square()
    scores = dict(
        first=score(first),
        second=score(second),
        alignment=alignment,
        val_first=model.val_first,
        val_second=model.val_second,
    )
    flat_scores = md.scores(flat, truth)
    shuffled = null.predict_next(test_features)
    shuffle_scores = md.scores(shuffled, truth)
    return [
        dict(
            code_identity=identity,
            seed=seed,
            family=family,
            n=u.N,
            noise_sd=float(u.p.NOISE * rms[j]),
            batch_fit_seconds=seconds,
            dataset_metadata=metadata(x, noisy, teacher, calibration, test, truth, hidden, j),
            model_hash=model.digest(j),
            now=ff.GROUPS[model.now[j]],
            next=ff.GROUPS[model.next[j]],
            flat=float(flat_scores[j]),
            shuffle=float(shuffle_scores[j]),
            shuffle_next=ff.GROUPS[null.next[j]],
            shuffle_val=dict(zip(ff.GROUPS, null.val_second[j].tolist(), strict=True)),
            shuffle_hash=null.digest(j),
            fits={
                name: {k: float(v[j, i]) for k, v in scores.items()}
                for i, name in enumerate(ff.GROUPS)
            },
        )
        for j, family in enumerate(FAMILIES)
    ]
