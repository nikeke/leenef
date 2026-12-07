"""Watch CT-3's two lanes and validate the final summary, without scoring."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .turnover_panel3 import summarize

LANES = (("ecg", "henon"), ("mackey_glass", "lorenz", "rossler"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--identity", required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    started = time.time()
    while True:
        pending = []
        for phase, marker, journal in (
            ("prepare", "prepared.json", "preparation_rows.json"),
            ("evaluate", "complete.json", "rows.json"),
        ):
            if phase == "evaluate" and not (output / "frozen.json").exists():
                if not pending:
                    prepared = [
                        output / family / "prepared.json" for lane in LANES for family in lane
                    ]
                    latest = max(started, *(p.stat().st_mtime for p in prepared))
                    pending.append(("freeze", latest))
                break
            for lane in LANES:
                latest = started
                for family in lane:
                    target = output / family / marker
                    if target.is_file():
                        item = json.loads(target.read_bytes())
                        if (item["manifest"]["code_identity"], item["manifest"]["family"]) != (
                            args.identity,
                            family,
                        ) or (
                            phase == "evaluate"
                            and item["row_count"] != (260 if family == "ecg" else 250)
                        ):
                            raise SystemExit(f"Unexpected CT-3 completion record: {target}")
                        latest = max(latest, target.stat().st_mtime)
                        continue
                    for progress in (output / f"{phase}-{family}.log", target.with_name(journal)):
                        if progress.is_file():
                            latest = max(latest, progress.stat().st_mtime)
                    pending.append((f"{phase}/{family}", latest))
                    break
        if not pending:
            summary = summarize(output)
            if (
                summary["status"] != "complete"
                or summary["frozen"]["code_identity"] != args.identity
            ):
                raise SystemExit("CT-3 summary failed validation")
            if not (output / "summary.json").exists():
                # The driver may have stopped after the last journal commit.
                os.execv(
                    sys.executable,
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "benchmarks.compression.turnover_panel3",
                        "summarize",
                        "--out",
                        str(output),
                    ],
                )
            if json.loads((output / "summary.json").read_bytes()) != summary:
                raise SystemExit("Persisted CT-3 summary differs from verified journals")
            print("CT-3 complete: summary verified", flush=True)
            return 0
        for name, latest in pending:
            if time.time() - latest > 2700:
                raise SystemExit(f"CT-3 {name}: no persisted progress for 45 minutes")
        time.sleep(45)


if __name__ == "__main__":
    raise SystemExit(main())
