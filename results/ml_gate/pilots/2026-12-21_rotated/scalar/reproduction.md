# Scalar feedback recovery run

The diagnostic ran from frozen `HEAD=e1401fcacd4d32cbaeaabef9c7a3540d43e5b338`.
The recorded source identity is `722816f2433ab2fe9c5347d638cdaf72367580d5`.
The durable two-worker launcher is
`results/ml_gate/pilots/2026-12-21_rotated/scalar/run_scalar_feedback_2workers.py`.
It sets `run.forward.WORKERS = 2` before the frozen runner builds or validates
its configuration. The launcher and replay helper live below `scalar/`, outside
the frozen runner's `*.py` source-hash glob.

Run from the repository root. The example below uses a fresh output path to
preserve the archived evidence. The commands assume `../leenef/venv` and the
read-only California Housing cache are available, as in the archived run.
A local sklearn cache directory is needed
because sklearn's `_pkl_filepath` resolves `cal_housing.pkz` to
`cal_housing_py3.pkz` in this installed version. The first lookup stopped at
Housing after all three synthetic archives had completed. The resumed run
added the second alias, passed validation, and completed Housing. Both
temporary links were removed after the Housing replay; the source cache was
unchanged.

```bash
D=results/ml_gate/pilots/2026-12-21_rotated
scalar_output="$PWD/$D/scalar/archive-reproduced"
scalar_log="$PWD/$D/scalar-reproduced.log"
scalar_cache="$PWD/.research-runs/scalar-cache"
mkdir -p "$scalar_cache"
ln -s "$PWD/../leenef/data/sklearn/cal_housing_py3.pkz" \
  "$scalar_cache/cal_housing.pkz"
ln -s "$PWD/../leenef/data/sklearn/cal_housing_py3.pkz" \
  "$scalar_cache/cal_housing_py3.pkz"
ulimit -v 8000000
export PATH="$PWD/../leenef/venv/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD:$PWD/$D"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SKLEARN_DATA="$PWD/../leenef/data/sklearn"
export SCIKIT_LEARN_DATA="$scalar_cache"
setsid python -u "$PWD/$D/scalar/run_scalar_feedback_2workers.py" \
  --out "$scalar_output" < /dev/null >"$scalar_log" 2>&1 &
disown
pgrep -af '^[^ ]*python[^ ]* -u .*/run_scalar_feedback_2workers.py --out .*/archive-reproduced( |$)'
```

Resume with `--resume` and append stdout/stderr to the same log. Confirm one
runner parent and watch the seed counts as the log grows. Once Housing
completes, summarize the new output with the same two-worker wrapper.

```bash
python "$D/scalar/run_scalar_feedback_2workers.py" --out "$scalar_output" --summary
```

The archived version of that output is `summary.txt`. With the same
environment, the following commands verify the original saved evidence.

```bash
python "$D/scalar/replay_frozen_seeds.py"
python "$D/scalar/check_housing_linear.py"
```

The replay runs seeds 2632, 2696, 2760, and 2824 sequentially for first,
repeat, transfer, and Housing. It matched each archived row exactly after
excluding only `fit_seconds`, `bank_seconds`, and `baseline_seconds`.
The audit report and archive SHA-256 values are in `replay_validation.json`.
The post hoc linear check verified fit-only standardization and reproduced
the linear score on Housing split 2829. One held-out row contributed 70.2%
of the squared error. The sensitivity calculation evaluates the original
predictions with that row omitted from scoring. The archived results keep
the full test split.

The worktree cache aliases can stay in place for replays. To remove only
the links created above after verification, run the following commands.

```bash
unlink "$scalar_cache/cal_housing.pkz"
unlink "$scalar_cache/cal_housing_py3.pkz"
rmdir "$scalar_cache"
```

Every non-timing result from the three synthetic panel summaries and the
replication verdict matched the prior six-worker run's captured summary.
The two-worker synthetic archive hashes also matched before and after the
Housing resume. The prior run's captured summary ended before Housing had
results. Its completion log confirmed 10 Housing seeds.

The first attempt and resumed run used one runner parent with two spawned
workers. The 8,000,000 KB virtual-memory limit applied per process. Observed
RSS was about 0.6–0.75 GB per Python process, with over 23 GB available on the
host. Cgroup memory limit/current files were not exposed in this environment.
The source cache SHA-256 was
`740b911884b5405599c461cf5c9a620aad36c63a0d32494567de2ebee803a42f`.
