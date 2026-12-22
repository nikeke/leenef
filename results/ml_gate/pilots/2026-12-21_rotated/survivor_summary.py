"""Report each eligible survivor stage separately, following the frozen decision tree."""

import argparse
from pathlib import Path
from statistics import mean

import run_survivors as s


def show(rows, name, families, cores):
    subset = [row for row in rows if row["family"] in families]
    if not subset:
        return
    print(
        name,
        len(subset),
        *(f"{mean(r['fits'][a]['r2'] for r in subset):.6f}" for a in s.learner.arms(cores)),
    )
    if subset[0]["latent"]:
        print(
            "latents",
            *(f"{a}={mean(r['latent'][a] for r in subset):.6f}" for a in subset[0]["latent"]),
        )


def report(rows, cores):
    print("family n", *s.learner.arms(cores))
    for family in s.t.FAMILIES:
        show(rows, family, [family], cores)
    for group, families in s.GROUPS.items():
        show(rows, group, families, cores)
        subset = [row for row in rows if row["family"] in families]

        def contrast(left, right):
            m, low, high, wins = s.paired(subset, families, left, right)
            print(f"{left}-{right} {m:+.6f} [{low:+.6f}, {high:+.6f}] wins {wins}")

        contrast("continue", "free")
        for k in cores:
            parts = f"parts_{k}"
            counts = [row["fits"][parts]["deep"] for row in subset]
            print(parts, "using routes", sum(n > 0 for n in counts), "mean", mean(counts))
            contrast(f"locked_{k}", "continue")
            for arm in (*s.comparisons(k), f"whole_{k}", f"plain_parts_{k}"):
                contrast(parts, arm)
        if len(cores) == 2:
            for arm in ("locked", "parts"):
                contrast(arm + "_4", arm + "_17")
            # Compare the paired routing effects, retaining the within-seed covariance.
            effects = [
                dict(
                    seed=r["seed"],
                    family=r["family"],
                    fits={
                        str(k): dict(
                            r2=r["fits"][f"parts_{k}"]["r2"] - r["fits"][f"locked_{k}"]["r2"]
                        )
                        for k in cores
                    },
                )
                for r in subset
            ]
            print("routing effect 4 minus 17", *s.paired(effects, families, "4", "17"))


def summarize(directory):
    stage = "first"
    while stage:
        path = directory / f"{stage}.json"
        if not path.exists():
            print(f"Awaiting {stage}")
            return
        rows = s.load(path, stage)["rows"]
        seeds, cores = s.STAGES[stage]
        print(stage, len(rows), "rows")
        if len(rows) != len(seeds) * len(s.t.FAMILIES):
            print("Incomplete, no decision")
            return
        report(rows, cores)
        print("Rotated passes", {k: s.passes(rows, k) for k in cores})
        stage = s.following(stage, rows)
    print("Protocol complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
