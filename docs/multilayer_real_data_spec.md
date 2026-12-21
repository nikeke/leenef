# Multi-layer gate G2 — metric learning on real data (spec)

Status: **run 2026-12-12; verdict NO-GO** (PASS-2x on 0 of 4 datasets;
results in [`multilayer_sweeps.md`](multilayer_sweeps.md), section G2).
Background:
[`multilayer_ideas.md`](multilayer_ideas.md) (Idea A),
[`multilayer_sweeps.md`](multilayer_sweeps.md) (gate G1).

## 1. Question and pre-registered verdict

On synthetic multi-index targets, a single leenef population whose
encoder directions follow the closed-form gradient outer product of its
own fit reached the oracle.  Does the same rule, unchanged, improve a
leenef layer on real data, and is the improvement worth more than simply
adding neurons?

Metric: test accuracy (classification) or test `R^2` (regression), 5
seeds (0–4), comparisons paired by seed with two-sided 95 % paired
t-intervals `[L, U]` on `Δ`.

| Criterion | Comparison | Rule |
|---|---|---|
| PASS-2x (per dataset) | `A-4000` vs `S-8000` | PASS if `L > 0`; FAIL if `U < 0`; else INCONCLUSIVE |
| NO-HARM (per dataset) | `A-n` vs `S-n`, `n ∈ {1000, 2000, 4000}` | PASS if `L > −m`, `m` = 0.1 pp accuracy or 0.005 `R^2` |

PASS-2x reads: at fixed width, metric learning is worth more than
doubling the width.  It needs no dataset-specific threshold.

Overall: GO if PASS-2x passes on at least three of the four datasets and
NO-HARM passes everywhere.  Reported, not part of pass/fail: `A-n` vs
`S-n` gains at each width; `A-4000` vs `C-4000` (is the gain due to the
task, or would any data-adapted metric do?); `A-8000` vs `S-8000`;
accepted-update counts; the references in §5.  Criteria are not changed
after rows exist.

## 2. Datasets and splits

| Dataset | Input | Train / test | Validation carved from train |
|---|---|---|---|
| MNIST | 784, `div255_flat` | 60000 / 10000 | 10000 |
| Fashion-MNIST | 784, `div255_flat` | 60000 / 10000 | 10000 |
| CIFAR-10 | 3072, `div255_flat` | 50000 / 10000 | 10000 |
| California housing | 8, fit-set standardization | 16512 / 4128 (seeded split of the existing housing loader) | 3000 |

Loaders: `benchmarks/sl_clean/datasets.py` (`load_mnist`,
`load_fashion_mnist`, `load_cifar10`, called with an explicit
`--data-root`; the image datasets live in the main worktree's `data/`
directory, `../leenef/data` from here) and
`_c7_housing_exp._load_california_housing`. G2 reuses the housing loader's
train/test split but fits the scaler only on the fit rows, then freezes
it for validation, test, and the final refit. This avoids using held-out
inputs to estimate the legacy loader's global scaler. Rows carry raw
and processed dataset hashes and fit/validation index hashes. The
validation rows are a seed-derived random subset of the training set
(`split` stream); the rest is the fit set. Targets: one-hot for
classification, the raw target for regression. Inputs are converted to
float64.

## 3. Method (the G1 primitives, unchanged)

Reuse `benchmarks/ml_gate/coupled.py`: `shared_features`, `encoders`,
`fit_layer`, `gradient_metric`, and the acceptance rule of the G1 spec
§3.2.  Layer: `a_i(x) = |g_i e_i · (x − d_i)|`, unit encoders
`e_i ∝ M^{1/2} v_i`, gains `U(0.5, 2)`, hinges at fit-set rows,
trace-policy ridge with alpha chosen from `{1e-6, …, 1}` by validation
MSE.  For `k` outputs the metric update is
`M = W^T [(S^T S / N) ∘ (D D^T)] W` with `D` of shape `n × k`.

Procedure for every arm:

1. fit on the fit set with the arm's initial metric; alpha by validation;
2. arms with metric learning: up to `T = 5` times {metric update from
   the accepted fit, refit, keep only if validation MSE is strictly
   lower, stop at the first rejection};
3. **final refit** on fit + validation rows with the accepted metric and
   its selected alpha frozen (hinge rows re-indexed over the full
   training set in original loader order by the same center uniforms).
   The headline is the test score of this refit; the pre-refit test
   score is recorded too. Test scores do not enter any fit decision.

Base directions, gains, and center uniforms depend only on
`(seed, n, d)`, so `S-n`, `A-n` and `C-n` share them and differ only in
the metric.

## 4. Arms

| Arm | Definition |
|---|---|
| `S-n`, `n ∈ {1000, 2000, 4000, 8000}` | identity metric, one fit |
| `A-n`, `n ∈ {1000, 2000, 4000, 8000}` | identity start, up to 5 accepted metric updates |
| `C-4000` | task-free control: metric = covariance of the fit-set inputs, one fit |

Recorded per fit: alpha; validation MSE and score; test score; accepted
flag; metric effective rank and top-eigenvalue share; the diagonal of
the metric (per-input-coordinate relevance; 8 to 3072 numbers); wall
time.

## 5. References (context only, different protocols)

From the single-layer supervised panels: hypersphere single layer at
5000 neurons 97.1 % / 87.8 % / 49.7 % (MNIST / Fashion / CIFAR-10); best
tuned MLP 98.1 % / 89.4 % / 53.7 %; MNIST width scaling 97.6 % at 10000
and 98.0 % at 20000 neurons; housing `R^2` 0.767 at 5000 neurons.  The
`S-n` arms should land near the corresponding single-layer numbers;
a large mismatch is a bug signal to resolve before reading anything
else.

## 6. Files, runner, tests

- `benchmarks/ml_gate/real_data.py` — loaders/splits, the procedure of
  §3, runner (`--datasets`, `--seeds`, `--arms`, `--data-root`, `--out`
  default `results/ml_gate/g2.json`, `--workers`, `--threads`,
  `--smoke`); dataset names are `mnist`, `fashion_mnist`, `cifar10`, and
  `housing`. One cell = one `(dataset, seed)` computing all arms; same
  single-writer atomic JSON, `code_identity`, and hardware fields as
  `run_gate.py`. Resume requires matching arm config and dataset
  metadata. Use a separate output for different data/config variants;
  analysis rejects duplicate registered keys. Smoke runs require an
  explicit output, use toy classification/regression data, and do not
  enter the verdict.
- `benchmarks/ml_gate/analyze_real.py` — per-dataset table (mean ± SE by
  arm) and the §1 verdicts, reusing the paired-interval code of
  `analyze_gate.py`.
- Tests — (1) multi-output metric update equals the autograd Jacobian
  outer product (existing G1 test); `tests/test_ml_gate_real.py` covers
  (2) split determinism and disjointness; (3) `S-n` and `A-n` share
  directions, gains and center uniforms; (4) acceptance: a harmful
  update is rejected and the refit uses the last accepted metric and
  alpha; (5) the final refit is fitted on fit + validation rows and
  never sees test rows; (6) smoke run determinism and resume;
  (7) analyzer verdict logic on hand-made rows.
- No change under `src/`.  Existing `benchmarks/ml_gate/` modules may be
  touched only to export helpers, with behavior unchanged and the G1
  tests still passing. The housing loader exposes a local-cache,
  unstandardized option; its C7 defaults are unchanged.

Adding files under `benchmarks/` changes the content-based code
identity, so the G1 analyzer will no longer treat the G1 rows as
current.  The G1 verdict is recorded in `multilayer_sweeps.md` and is
reproducible at commit `cc36a18`.

## 7. Cost and process

- Timing-only CIFAR-10 probe (seed 777, six threads): `S-8000` took 116 s
  and `A-4000` took 173 s. No scores were inspected. Plan for roughly
  2–5 hours for 20 registered cells with two six-thread workers;
  runtime depends on how many metric updates are attempted. Use at
  most two workers on this host to leave room for the 8000-wide
  solves and concurrent CIFAR-10 loads. Four hours is a planning
  reference, not a runtime limit.
- The image datasets are on disk in `../leenef/data`. Set
  `SCIKIT_LEARN_DATA="$(realpath ../leenef/data/sklearn)"` in the host
  launcher to use the verified California housing cache. The CLI
  sandbox and host do not share the default `~/scikit_learn_data`
  cache. Before launching, check with `fetch_california_housing(
  download_if_missing=False)` under that environment; workers will
  not download the data.
- The original G2 plan assigned implementation to GPT-6.2 Sol and
  review to Claude Opus. It called for scrutiny of the criteria above
  and omitted a separate science review because the sweep was cheap
  and used the already-reviewed G1 rule.
