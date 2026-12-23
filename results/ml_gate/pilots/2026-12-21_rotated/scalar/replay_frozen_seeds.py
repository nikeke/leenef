"""Validate archives and replay one frozen seed per completed panel."""

import gc
import hashlib
import json
from pathlib import Path

import run_scalar_feedback as run

ARCHIVE = Path(__file__).resolve().parent / "archive"
TIMING_KEYS = {"bank_seconds", "baseline_seconds", "fit_seconds"}
REPLAY_SEEDS = {"first": 2632, "repeat": 2696, "transfer": 2760, "housing": 2824}
EXPECTED_CACHE_SHA256 = "740b911884b5405599c461cf5c9a620aad36c63a0d32494567de2ebee803a42f"


def content(row):
    return {key: value for key, value in row.items() if key not in TIMING_KEYS}


def main() -> None:
    run.forward.WORKERS = 2
    run.forward.configure()
    identity = run.forward.r.gate_code_identity()
    panels = {}
    summaries = {}
    paths = sorted(ARCHIVE.glob("*.json"))
    assert {path.stem for path in paths} == set(REPLAY_SEEDS)

    for stage in ("first", "repeat", "transfer", "housing"):
        payload = run.load(ARCHIVE / f"{stage}.json", stage)
        rows = payload["rows"]
        expected_seeds = set(run.STAGES[stage][0])
        seeds = run.seed_blocks(rows, stage)
        assert seeds == expected_seeds
        assert len(rows) == len(expected_seeds) * len(run.families(stage))
        assert payload["config"]["workers"] == 2
        assert all(row["code_identity"] == identity for row in rows)
        panels[stage] = rows
        archive_sha256 = hashlib.sha256((ARCHIVE / f"{stage}.json").read_bytes()).hexdigest()
        summaries[stage] = {
            "seeds": len(seeds),
            "rows": len(rows),
            "archive_sha256": archive_sha256,
        }

    decision = run.following("repeat", panels)
    assert decision == "transfer"
    cache_hashes = {
        row["dataset_metadata"]["raw_hashes"]["sklearn_cache"] for row in panels["housing"]
    }
    assert cache_hashes == {EXPECTED_CACHE_SHA256}

    replayed = {}
    for stage, seed in REPLAY_SEEDS.items():
        archived = [row for row in panels[stage] if row["seed"] == seed]
        fresh = run.batch((stage, seed, identity))
        assert len(fresh) == len(archived)
        order = {family: index for index, family in enumerate(run.families(stage))}
        archived.sort(key=lambda row: order[row["family"]])
        fresh.sort(key=lambda row: order[row["family"]])
        for old, new in zip(archived, fresh, strict=True):
            assert content(old) == content(new), (stage, seed, old["family"])
        digest = hashlib.sha256(
            json.dumps(
                [content(row) for row in fresh], sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        replayed[stage] = {"seed": seed, "rows": len(fresh), "content_sha256": digest}
        del fresh, archived
        gc.collect()

    report = {
        "code_identity": identity,
        "workers": 2,
        "branch_after_repeat": decision,
        "cache_sha256": EXPECTED_CACHE_SHA256,
        "panels": summaries,
        "replays": replayed,
        "timing_fields_excluded": sorted(TIMING_KEYS),
    }
    destination = ARCHIVE.parent / "replay_validation.json"
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(destination)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
