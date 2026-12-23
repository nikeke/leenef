"""Independent audit. From repo root invoke with ../leenef/venv/bin/python -u, OMP/MKL/OPENBLAS thread limits 1, PYTHONDONTWRITEBYTECODE=1 and ulimit -v 8000000. No model fitting. Re-run on a complete archive to resume."""

import json
import re
import subprocess
import sys
from collections import Counter
from hashlib import blake2b, sha256
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.special import stdtrit

assert __debug__
base = Path(__file__).resolve().parent.parent
root = base / "frozen"
freeze = "5e7c0ee2a86e37002a52c0da5311c38694d32993"
pilot = "results/ml_gate/pilots/2026-12-21_rotated/"
manifest = json.loads((root / "run.json").read_text())
p = manifest["protocol"]
identity = sha256(
    subprocess.check_output(
        ["git", "ls-tree", "-r", freeze, "--", "src", "benchmarks", "tests", "pyproject.toml"]
    )
).hexdigest()[:40]
assert identity == manifest["identity"] and manifest["environment"]["git_head"] == freeze
for key, expected in p["source_hashes"].items():
    path = key if "/" in key else pilot + key
    assert (
        sha256(subprocess.check_output(["git", "show", freeze + ":" + path])).hexdigest()
        == expected
    ), key
print(
    "Verified freeze",
    freeze,
    "identity",
    identity,
    len(p["source_hashes"]),
    "source hashes against Git",
)
print(
    "Audit Python",
    sys.version,
    "NumPy",
    np.__version__,
    "SciPy",
    scipy.__version__,
    "torch",
    torch.__version__,
)
stages = dict(
    first=range(2834, 2898),
    repeat=range(2898, 2962),
    transfer=range(2962, 3026),
    housing=range(3026, 3036),
)
assert p["stages"] == {s: list(seeds) for s, seeds in stages.items()}
assert json.loads((root / "done.json").read_text()) == dict(identity=identity, stages=list(stages))
assert {path.name for path in root.iterdir()} == set(stages) | {"done.json", "run.json"}
assert p["synthetic_rows"] == [2500, 750, 750, 32000] and p["housing_rows"] == [13512, 3000, 4128]
assert (
    p["outer"] == "fourier"
    and p["rank_steps"] == 3
    and p["trajectory_starts"] == p["trajectory_steps"] == 12
)
assert p["interval"] == 0.90 and p["mutation_restart"] == 4 and p["innovation_scale"] == 0.3
assert p["transfer_if_replicated"] == ["during_vs_post8", "joint_frozen_vs_frozen"]
assert p["housing_alphas"] == [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
assert p["housing_bank_width"] == 32 and p["housing_reference_width"] == 256
assert p["first_alpha"] == [1e-6, "trace"] and p["outer_alpha"] == p["feedback_alpha"] == [
    0.001,
    "trace",
]
assert p["direction_norm_cap"] == p["feedback_rms_cap"] == 0.25
banks = ("frozen", "post8", "during8", "post32")
checks = Counter()
summary = (base / "summary.log").read_text()
launch = (base / "frozen.log").read_text()


def valid_hash(x):
    return re.fullmatch("[0-9a-f]{64}", x)


def digest(x):
    return sha256(x.contiguous().numpy().tobytes()).hexdigest()


def gen(seed, name, *scope):
    key = ":".join(map(str, (seed, name, *scope))).encode()
    return torch.Generator().manual_seed(
        int.from_bytes(blake2b(key, digest_size=8).digest(), "little")
    )


def normal(seed, key, shape, *scope):
    return torch.randn(*shape, generator=gen(seed, key, *scope), dtype=torch.double)


def check_path(record, starts, synth, match=None):
    joint = match is not None
    loss = np.array(record["trajectory_val_mse" if joint else "val_mse"])
    assert loss.shape == (13, starts) and np.isfinite(loss).all() and loss.min() >= 0
    if joint:
        np.testing.assert_allclose(loss[0], match["val_mse"][0][:starts], atol=1e-12, rtol=1e-10)
        fits = {"joint": record}
    else:
        fits = record["fits"]
        assert set(fits) == {"ridge", "ridge_path", "guided"}
    winners = {}
    for key, fit in fits.items():
        k = (
            0
            if key == "ridge"
            else int(loss[:, 0].argmin()) * starts
            if key == "ridge_path"
            else int(loss.argmin())
        )
        assert (fit["step"], fit["start"]) == divmod(k, starts)
        assert fit["val_mse"] == loss.flat[k]
        score = fit["test_r2"]
        assert valid_hash(fit["model_hash"]) and np.isfinite(score) and score <= 1
        assert not synth or 0 <= fit["alignment"] <= 1 + 1e-12
        assert winners.setdefault(k, (score, fit["model_hash"])) == (score, fit["model_hash"])
        checks["validation choices"] += 1


def check_synthetic(seed, rows, kind):
    all_dirs = torch.nn.functional.normalize(normal(seed, "forward_directions", (3, 26)), dim=0)
    initial = all_dirs[:, 6:12].T if kind == "wave" else all_dirs[:, :6].T
    innovations = torch.cat(
        [
            normal(seed, "fitness_directions", (8, 6, 3)),
            normal(seed, "fitness_directions_extension", (24, 6, 3)),
        ]
    )
    original = rows[0]["dataset_metadata"]
    for name, size in [("x", 4000), ("test", 32000), ("calibration", 32000)]:
        x = (
            normal(seed, "rot_x", (size, 3), 3)
            if name == "x"
            else normal(seed, "ordinary_" + name, (size, 3))
        )
        assert original["raw_hashes"][name] == digest(x) and original["processed_hashes"][
            name
        ] == digest(x.float())
    assert digest(all_dirs) == original["raw_hashes"]["directions"]
    for row in rows:
        assert row["n"] == 4000 and row["innovations_hash"] == digest(innovations)
        assert row["bank_hashes"]["frozen"] == digest(initial)
        assert set(row["banks"]) == set(row["bank_hashes"]) == set(banks) and set(
            row["joint"]
        ) == set(banks[:2])
        assert np.isfinite(row["flat49_r2"]) and row["flat49_r2"] <= 1
        assert row["timing"] == rows[0]["timing"]
        for field, values in original.items():
            for key, val in values.items():
                if key not in ("y", "truth"):
                    assert row["dataset_metadata"][field][key] == val
        for bank, rec in row["banks"].items():
            check_path(rec, 12, True)
            if bank in row["joint"]:
                check_path(row["joint"][bank], 12, True, rec)
        assert set(row["paths"]) == {"post32", "during8"}
        for arm, count in [("post32", 32), ("during8", 8)]:
            assert len(row["paths"][arm]) == count
            parent = None
            current = initial.expand(6, -1, -1)
            for rnd, slate in enumerate(row["paths"][arm], 1):
                scores = np.array(slate["loss"])
                assert scores.shape == (7,) and np.isfinite(scores).all() and scores.min() >= 0
                assert parent is None or scores[0] == parent
                best = int(scores.argmin())
                assert best == slate["winner"]
                parent = scores[best]
                noise = innovations[rnd - 1]
                child = torch.nn.functional.normalize(
                    current + 0.3 * noise if rnd % 4 else noise, dim=-1
                ).expand_as(current)
                if rnd == 1:
                    assert digest(child[0]) == row["first_slate_hash"]
                current = torch.where((torch.arange(1, 7) == best).view(1, 6, 1), child, current)
                if rnd == 8 and arm == "post32":
                    assert digest(current[0]) == row["bank_hashes"]["post8"]
                checks["ranking slates"] += 1
            assert digest(current[0]) == row["bank_hashes"][arm]


def check_house(seed, r):
    meta = r["dataset_metadata"]
    assert r["n"] == [meta["n_fit"], meta["n_val"], meta["n_test"]] == [13512, 3000, 4128]
    assert (
        meta["raw_hashes"]["sklearn_cache"]
        == "740b911884b5405599c461cf5c9a620aad36c63a0d32494567de2ebee803a42f"
    )
    assert meta["preprocessing"] == "standardized_on_fit_rows"
    val = torch.randperm(16512, generator=gen(seed, "split", 16512))[:3000]
    fit = torch.arange(16512)[~torch.isin(torch.arange(16512), val)]
    assert digest(fit) == meta["fit_indices_hash"] and digest(val) == meta["val_indices_hash"]
    e = torch.nn.functional.normalize(normal(seed, "directions", (256, 8), 0, 256, 8), dim=1)
    g, c = [
        torch.rand(256, generator=gen(seed, k, 0, 256, 8), dtype=torch.double)
        for k in ["gains", "centers"]
    ]
    assert digest(torch.cat([e.flatten(), g * 1.5 + 0.5, c])) == r["shared_features_hash"]
    check_path(r["bank"], 12, False)
    check_path(r["joint"], 1, False, r["bank"])
    check_path(r["coordinates"], 1, False)
    assert set(r["baselines"]) == {"linear", "flat32", "flat256"}
    for rec in r["baselines"].values():
        loss = np.array(rec["losses"])
        assert len(loss) == 7 and np.isfinite(loss).all() and loss.min() >= 0
        assert p["housing_alphas"][loss.argmin()] == rec["alpha"] and loss.min() == rec["val_mse"]
        assert (
            np.isfinite(rec["test_r2"]) and rec["test_r2"] <= 1 and valid_hash(rec["model_hash"])
        )
        checks["baseline choices"] += 1


datasets = {}
treehash = sha256()
for stage, seeds in stages.items():
    n = 1 if stage == "housing" else 6
    kind = "abs" if stage == "transfer" else "wave"
    families = (
        ["housing"]
        if n == 1
        else [f"turned{kind}_{link}_{v}" for link in ["wave", "fold"] for v in ["v0", "v03", "v1"]]
    )
    assert families == p["families"][stage]
    directory = root / stage
    assert set(directory.iterdir()) == {directory / f"{s}.json" for s in seeds}
    assert sorted(
        int(s) for s in re.findall(rf"^{stage} seed (\d+) checkpointed", launch, re.M)
    ) == list(seeds)
    assert (
        f"{stage} {n * len(seeds)} rows passed identity, data and selection audit"
        in (base / "verify.log").read_text().splitlines()
    )
    assert (
        base / f"replay-{stage}-{seeds.start}.log"
    ).read_text().strip() == f"{stage} seed {seeds.start} matches every archived non-timing field"
    datasets[stage] = []
    for seed in seeds:
        raw = (directory / f"{seed}.json").read_bytes()
        treehash.update(raw)
        rows = json.loads(raw)["rows"]
        assert [r["family"] for r in rows] == families
        draws = normal(seed, "scalar_feedback_directions", (155, 6 if n == 6 else 32))[:11]
        for r in rows:
            assert (
                r["seed"] == seed
                and r["code_identity"] == identity
                and r["draws_hash"] == digest(draws)
            )
            assert set(r["dataset_metadata"]) >= {"raw_hashes", "processed_hashes"}
            for hashes in ["raw_hashes", "processed_hashes"]:
                assert all(valid_hash(v) for v in r["dataset_metadata"][hashes].values())
        if n == 6:
            check_synthetic(seed, rows, kind)
        else:
            check_house(seed, rows[0])
        datasets[stage].append(rows)
    print(
        stage,
        len(seeds),
        "checkpoints",
        len(seeds) * n,
        "rows verified; logs confirm verify and non-timing replay",
        seeds.start,
    )
print("Checkpoint bytes SHA256 concatenated in seed order", treehash.hexdigest())
print(dict(checks))
pairs = dict(
    during_vs_post8=("during8.guided", "post8.guided"),
    during_vs_post32=("during8.guided", "post32.guided"),
    joint_frozen_vs_frozen=("frozen.joint", "frozen.guided"),
    joint_post8_vs_post8=("post8.joint", "post8.guided"),
    joint_frozen_vs_post8=("frozen.joint", "post8.guided"),
)
assert p["contrasts"] == {k: list(v) for k, v in pairs.items()}
extras = dict(
    joint_post8_vs_joint_frozen=("post8.joint", "frozen.joint"),
    joint_frozen_vs_flat49=("frozen.joint", "flat49"),
    joint_post8_vs_flat49=("post8.joint", "flat49"),
)


def value(r, k):
    if k == "flat49":
        return r["flat49_r2"]
    bank, mode = k.split(".")
    record = r["joint"][bank] if mode == "joint" else r["banks"][bank]["fits"][mode]
    return record["test_r2"]


def effect(a):
    half = stdtrit(a.size - 1, 0.95) * a.std(ddof=1) / np.sqrt(a.size)
    return (a.mean(), a.mean() - half, a.mean() + half, int((a > 0).sum()))


def extended(a):
    m, lo, hi, w = effect(a)
    return f"{m:+.6f} [{lo:+.6f},{hi:+.6f}] {w:2d}"


lows = {}
print(
    "Each synthetic line shows paired R2 gap [marginal 90% Student limits] wins/64 for six-task seed averages, wave-v0 and fold-v0. Last three contrasts and transfer descriptive."
)
for stage in ["first", "repeat", "transfer"]:
    panel = datasets[stage]
    section = summary.split(stage + " 64/64 seeds")[1].split("Shared first-slate")[0]
    labels = p["families"][stage]
    arms = sorted({arm for pair in (pairs | extras).values() for arm in pair})
    scores = {arm: np.array([[value(r, arm) for r in rows] for rows in panel]) for arm in arms}
    print(stage, "mean R2", " ".join(f"{k}={v.mean():.6f}" for k, v in scores.items()))
    lows[stage] = {}
    for name, (left, right) in (pairs | extras).items():
        delta = scores[left] - scores[right]
        avg = delta.mean(axis=1)
        print(f"{name:29s}", extended(avg), extended(delta[:, 0]), extended(delta[:, 3]))
        if name in pairs:
            lows[stage][name] = effect(avg)[1]
            for family, values in [("all", avg), *zip(labels, delta.T)]:
                estimate, lower, upper, wins = effect(values)
                expected = (
                    f"{name:26s} {family:26s} {estimate:+.5f} [{lower:+.5f}, {upper:+.5f}]"
                    f"  {wins}/64"
                )
                assert expected in section
    timings = [x[0]["timing"] for x in panel]
    print(
        "Mean seconds per six-task batch",
        ", ".join(
            f"{k}.{b}={np.mean([t[k][b] for t in timings]):.3f}"
            for k in ["banking", "guided", "joint"]
            for b in timings[0][k]
        ),
    )
    print(
        "First round disagreements",
        sum(
            r["paths"]["post32"][0]["winner"] != r["paths"]["during8"][0]["winner"]
            for rows in panel
            for r in rows
        ),
        "/384",
    )
rep = {k: bool(lows["first"][k] > 0 and lows["repeat"][k] > 0) for k in pairs}
print("Wave replicated positive", rep)
assert "Replicated positive contrasts " + str(rep) in summary
assert rep["during_vs_post8"] or rep["joint_frozen_vs_frozen"]
print(
    "Transfer eligible. Overlapping Housing splits, descriptive only. Mean, median, range, paired wins and ties"
)
house = {}
for rows in datasets["housing"]:
    r = rows[0]
    items = (
        {"bank." + k: v for k, v in r["bank"]["fits"].items()}
        | {"joint": r["joint"], "coordinates.ridge_path": r["coordinates"]["fits"]["ridge_path"]}
        | r["baselines"]
    )
    for name, v in items.items():
        house.setdefault(name, []).append(v["test_r2"])
house = {name: np.array(vals) for name, vals in house.items()}
for name, a in house.items():
    vals = (a.mean(), np.median(a), a.min(), a.max())
    print(f"{name:24s}", *(f"{x:.6f}" for x in vals))
    assert f"{name:24s} {vals[0]: .5f} {vals[1]: .5f} [{vals[2]: .5f}, {vals[3]: .5f}]" in summary
for left in ("joint", "bank.guided"):
    for right in house:
        if right == left:
            continue
        d = house[left] - house[right]
        v = (d.mean(), np.median(d), d.min(), d.max())
        wins = int((d > 0).sum())
        ties = int((d == 0).sum())
        print(f"{left:12s} - {right:24s}", *(f"{x:+.6f}" for x in v), wins, ties)
        if right != "bank.ridge" and not (
            left == "bank.guided" and right in ("joint", "coordinates.ridge_path")
        ):
            assert (
                f"{left:19s} - {right:23s} {v[0]:+.5f} {v[1]:+.5f} [{v[2]:+.5f}, {v[3]:+.5f}] {wins}/10 {ties}"
                in summary
            )
print(
    "Housing mean elapsed fit seconds",
    {
        k: round(np.mean([r[0]["timing"][k] for r in datasets["housing"]]).item(), 4)
        for k in datasets["housing"][0][0]["timing"]
    },
)
print(
    "PASS. All 105 synthetic contrast summaries and 8 Housing methods and 10 registered Housing paired summaries match reported rounding. No fits rerun."
)
print(
    "During8 and Post8 compare 49 banks each. During8 uses 196 Fourier fits and 147 corrections vs 193 Fourier fits and zero corrections on Post32. Final 12-start choices each use 156 fits. Post32 time includes Post8. Times are component costs, not end-to-end."
)
print(
    "Joint changes design width and effective ridge. Joint Frozen versus Post8 Guided compares strategies using different ranking labels. Housing Joint vs bank Ridge path matches the 13-iterate budget. Housing splits overlap. Marginal intervals do not support simultaneous inference."
)
