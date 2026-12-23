# Frozen joint-bank study run record

## Authorization and scope

- Protocol: final **Joint bank and scalar feedback** section of `docs/multilayer_rotated_axes.md`.
- Authorized freeze: `5e7c0ee2a86e37002a52c0da5311c38694d32993`.
- Worktree: `/home/amnesia/Persistent/src/leenef-multi-layer-resumed`; no tracked files were modified.
- Primary output: `.research-runs/joint/frozen/`.
- Execution is the frozen registered protocol. Exploratory smoke artifacts remain separate in this run root and are not gate evidence.

## Environment

- Interpreter: `../leenef/venv/bin/python`, Python 3.13.5.
- Runtime packages: torch 2.10.0+cu128, NumPy 2.4.2, SciPy 1.17.1, scikit-learn 1.8.0.
- Platform: Linux 6.12.122+deb13-amd64-x86_64, glibc 2.41.
- Expected benchmark code identity from the frozen tree: `722816f2433ab2fe9c5347d638cdaf72367580d5`.
- CPU settings: two spawned workers, one intra-op and one inter-op thread, with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`; `ulimit -v 8000000` is applied to the parent and inherited by workers.
- `PYTHONDONTWRITEBYTECODE=1`; `PYTHONPATH=$PWD/src:$PWD:$PWD/results/ml_gate/pilots/2026-12-21_rotated`.

## California Housing cache

The benchmark loader has downloads disabled. The only data alias is a symlink in this run root to the existing sibling-worktree cache. Source SHA-256 is `740b911884b5405599c461cf5c9a620aad36c63a0d32494567de2ebee803a42f`.

- `.research-runs/joint/cache/cal_housing.pkz` -> `../leenef/data/sklearn/cal_housing_py3.pkz`
- `.research-runs/joint/cache/cal_housing_py3.pkz` -> `../leenef/data/sklearn/cal_housing_py3.pkz`
- `SCIKIT_LEARN_DATA=$PWD/.research-runs/joint/cache`
- `SKLEARN_DATA=$PWD/../leenef/data/sklearn`

Both `readlink -f` checks resolved to `/home/amnesia/Persistent/src/leenef/data/sklearn/cal_housing_py3.pkz` before launch. The source cache is read-only during this run.

## Launch and recovery

The durable launcher is `run_frozen.sh`. It checks the freeze and refuses a duplicate runner. The initial run command is:

```bash
./.research-runs/joint/run_frozen.sh launch
```

It starts `setsid ../leenef/venv/bin/python -u results/ml_gate/pilots/2026-12-21_rotated/run_joint.py --out "$PWD/.research-runs/joint/frozen" --frozen-head 5e7c0ee2a86e37002a52c0da5311c38694d32993 </dev/null >>.research-runs/joint/frozen.log 2>&1`, records its parent PID in `frozen.parent.pid`, and checks the matching runner process.

If interrupted, first inspect `ps` and the checkpoint directory, and confirm no matching `run_joint.py --out .../frozen` writer is alive. Check `run.json` for the frozen identity/environment, inspect the `first/`, `repeat/`, `transfer/`, and `housing/` JSON checkpoint counts against expected seed blocks, and preserve all existing files. Then resume with the same freeze, environment, run directory and durable log:

```bash
./.research-runs/joint/run_frozen.sh resume
```

The runner validates saved seed blocks, dispatches only missing seeds, verifies each completed block's data and proposal fingerprints, and atomically writes checkpoints. Do not remove or overwrite prior attempts.

## Frozen stage logic

- `first`: seeds 2834–2897 (64 per seed block; six Wave task rows per seed).
- `repeat`: seeds 2898–2961 (same six Wave tasks), always after first passes integrity checks.
- `transfer`: seeds 2962–3025 on turned-Abs tasks, only if either registered trigger contrast replicates positive across first and repeat: During8 Guided minus Post8 Guided, or Joint Frozen minus Guided Frozen.
- `housing`: split seeds 3026–3035 (10 seeds), run regardless of the transfer outcome.
- `done.json` is written only after the eligible stage chain completes.

After completion, the protocol requires sequential `--verify`, `--summary`, then representative `--replay first 2834`, `--replay repeat 2898`, optional `--replay transfer 2962`, and `--replay housing 3026` commands. Their outputs must be captured under this run root.

## Launch record

The detached initial runner launched on 2026-12-23 at 14:11:39 UTC as PID 9926. The first post-launch check showed exactly one `run_joint.py` parent, exactly two `multiprocessing.spawn` workers, and one multiprocessing resource tracker. `run.json` was atomically created with the expected code identity; the durable log began with `first 0/64 checkpointed`. PID is also saved in `frozen.parent.pid`.

## Progress record

- 2026-12-23 14:22:41 UTC: all 64 `first/` seed checkpoints were present; the runner reported `repeat 0/64 checkpointed`, which follows its per-seed structural/dataset/proposal fingerprint audits. The single runner parent remains PID 9926; it has two newly spawned repeat workers. The repeat stage is in progress.
- 2026-12-23 14:33:13 UTC: all 64 `repeat/` seed checkpoints are present and the runner reported `transfer 0/64 checkpointed`. Its frozen conditional rule therefore found at least one of the two transfer triggers replicated positive over first and repeat. The runner still has one parent (PID 9926) and two workers; transfer is in progress. Exact trigger results will be captured by `--summary` after completion.
- 2026-12-23 14:43:50 UTC: the runner completed all eligible stages and wrote `frozen/done.json`: `first=64`, `repeat=64`, `transfer=64`, `housing=10` seed checkpoints. The log ends `housing complete and audited; next=None`; no writer PID remains. `done.json` records identity `722816f2433ab2fe9c5347d638cdaf72367580d5` and exactly those four stages.

## Post-run verification

- Sequential `--verify` passed: first 384 rows, repeat 384 rows, transfer 384 rows, and Housing 10 rows all passed identity, data and selection audits.
- Representative replay logs all passed exact non-timing-field comparison: first seed 2834, repeat seed 2898, transfer seed 2962, and Housing seed 3026.
- Sequential `--summary` passed; its unabridged output is `summary.log`. The independent derived table is `compact_report.txt`, generated by `compact_report.py` from verified checkpoints.
- No protocol deviations or resumed attempts. Final first/repeat panel contrasts met the transfer condition (`during_vs_post8` and `joint_frozen_vs_frozen` replicated positive); thus transfer ran, and Housing ran as required.
- All runner and audit processes have exited. No source, tracked ledger, driver, sibling worktree, staging area or commit was changed.

All run evidence remains under this durable `.research-runs/joint/` directory. No copy into `results/` was started; archive creation is deferred pending the lead's verdict and archive instructions.
