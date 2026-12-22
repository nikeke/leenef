"""Post hoc reference for the latent probes. No learner or stage decisions here."""

import argparse
from pathlib import Path
from statistics import mean

import run_survivors as s
import torch

g, u = s.g, s.u


def probe(units, calibration, test, teacher):
    """The same initial bank serves all links, so fit six outputs at once."""

    def targets(x):
        return torch.cat((teacher.latents(x), teacher.latents(x @ teacher.rotation)), 1)

    values, center, scale = g.standardize(g.activities(units[None], calibration))
    z = values[0]
    y = targets(calibration)
    offset = y.mean(0)
    weights = g.solve_from_normal_equations(z @ z.T, z @ (y - offset), alpha=g.ALPHA)
    test_z = (g.activities(units, test) - center[0]) / scale[0]
    truth = targets(test)
    errors = (test_z.T @ weights + offset - truth).square().sum(0)
    total = (truth - truth.mean(0)).square().sum(0)
    scores = (1 - errors / total).reshape(2, 3)
    return torch.cat(
        (scores[:, :1].expand(-1, 3), scores[:, 1:].mean(1, keepdim=True)), 1
    ).flatten()


def references(seed, row):
    pop = u.neurons.Population(seed)
    calibration = u.inputs(seed, "calibration", u.CAL)
    test = u.inputs(seed, "test", u.TEST)
    teacher = s.t.Teachers(pop, calibration)
    for key, value in u.metadata(calibration=calibration, test=test, **pop.parameters()).items():
        if not value.items() <= row["dataset_metadata"][key].items():
            raise ValueError("archive data mismatch")
    base = g.initial(pop.parameters())[s.c.ORDER]
    return {
        name: probe(base[:k], calibration, test, teacher).tolist()
        for name, k in (("initial", g.WIDTH), ("even", s.c.CORE))
    }


def report(path):
    stage = path.stem
    rows = s.load(path, stage)["rows"]
    seeds, cores = s.STAGES[stage]
    if len(rows) != len(seeds) * len(s.t.FAMILIES):
        raise ValueError("incomplete stage")
    links = s.t.SHARED + s.t.ROTATED
    indexed = {(row["seed"], row["family"]): row for row in rows}
    observations = []
    for seed in seeds:
        ref = references(seed, indexed[seed, links[0]])
        for j, family in enumerate(links):
            latent = indexed[seed, family]["latent"]
            fits = {name: dict(r2=values[j]) for name, values in ref.items()}
            fits.update({name: dict(r2=value) for name, value in latent.items()})
            observations.append(dict(seed=seed, family=family, fits=fits))
    pairs = [("bank", "initial")]
    if 17 in cores:
        pairs.append(("core_17", "even"))
    for label, families in (("Shared", s.t.SHARED), ("Rotated", s.t.ROTATED)):
        subset = [r for r in observations if r["family"] in families]
        for learned, original in pairs:
            baseline = mean(r["fits"][original]["r2"] for r in subset)
            print(
                stage,
                label,
                original,
                baseline,
                learned,
                *s.paired(subset, families, learned, original),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="+")
    s.r.configure()
    for path in parser.parse_args().archive:
        report(path)
