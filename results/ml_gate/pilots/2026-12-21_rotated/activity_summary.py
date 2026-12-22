"""Paired high- and low-reference summaries of activity measurements."""

import argparse
import json
from pathlib import Path
from statistics import mean

import ordinary_summary as old
import run_activity as a

PICK = "activity/pick_v"
GENERIC = "generic/pick_v"
MATCHED = "matched/pick_v"
PROJECTED = "projected/pick_v"
ARMS = (
    GENERIC,
    MATCHED,
    "activity/full_g",
    "activity/full_v",
    "activity/pick_g",
    "activity/freeze",
    PICK,
    "ref_ridge",
    "ridge",
    "light",
)


def eligible(path):
    archive = json.loads(path.read_text())
    if archive["config"]["source_hashes"] != a.hashes():
        raise ValueError("source hashes differ")
    identity = a.gate_code_identity()
    rows = [r for r in archive["rows"] if r["code_identity"] == identity]
    keys = {(r["family"], r["seed"], r["n"]) for r in rows}
    expected = {(f, s, a.u.N) for f in a.u.neurons.FAMILIES for s in a.SEEDS}
    if not rows or not keys <= expected or len(rows) != len(keys):
        raise ValueError("empty, duplicate or unexpected cells")
    print(f"{len(rows)}/{len(expected)} eligible, {len(archive['rows']) - len(rows)} stale")
    return rows


def describe(rows, name, m):
    arms = (*ARMS, PROJECTED) if m == a.PRIMARY else ARMS

    def v(r, key):
        return old.value(r, m, key)

    print(name, len(rows), *(f"{mean(v(r, k) for r in rows):.7f}" for k in arms))
    changed = [
        r
        for r in rows
        if (sel := old.record(r, m)["banks"]["activity"]["selection"])["gram"] != sel["fitted"]
    ]
    print(
        "  activity changed",
        len(changed),
        "better",
        sum(v(r, PICK) > v(r, "activity/freeze") for r in changed),
        "negative generic, activity",
        *(sum(v(r, key) < 0 for r in rows) for key in (GENERIC, PICK)),
        "wins vs generic, ref ridge",
        *(sum(v(r, PICK) > v(r, key) for r in rows) for key in (GENERIC, "ref_ridge")),
    )
    if m == a.PRIMARY:
        print(
            "  projected fraction removed",
            mean(old.record(r, m)["banks"]["projected"]["residual_fraction"] for r in rows),
        )


def compare(rows):
    assert {r["seed"] for r in rows} == set(a.SEEDS)
    lower = {k: old.paired(rows, a.PRIMARY, PICK, k)[0] for k in ARMS if k != PICK}
    old.paired(rows, a.PRIMARY, "activity/freeze", "activity/pick_g")
    old.paired(rows, a.PRIMARY, "activity/full_v", "activity/full_g")
    old.paired(rows, a.PRIMARY, PROJECTED, GENERIC)
    print(
        "selection gain",
        min(lower["activity/freeze"], lower["activity/pick_g"]) > 0,
        "subset vs full",
        lower["activity/full_v"] > 0,
    )
    return lower


def summarize(rows):
    decisions = {}
    for m in a.u.REFS:
        print(m, *ARMS, *([PROJECTED] if m == a.PRIMARY else []))
        for name, group in (
            ("between", a.u.BETWEEN),
            ("aligned", a.u.ALIGNED),
            ("controls", a.u.CONTROLS),
        ):
            sub = [r for r in rows if r["family"] in group]
            if name != "controls" and sub:
                describe(sub, name, m)
                if m == a.PRIMARY and len(sub) == len(group) * len(a.SEEDS):
                    decisions[name] = compare(sub)
            for f in group:
                subset = [r for r in sub if r["family"] == f]
                if subset:
                    describe(subset, f, m)
    if len(decisions) == 2:
        b = decisions["between"]
        print(
            "activity screen",
            min(b[GENERIC], b[MATCHED]) > 0
            and min(b["ref_ridge"], decisions["aligned"][GENERIC]) > -0.01,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(eligible(parser.parse_args().path))
