# Multi-layer gate G1 — synthetic falsification spec

Status: **run on 2026-12-07 at `cc36a18` (Amendment 1 included).
Registered verdict: gate FAIL, unified rule FAIL**; results and reading
in [`multilayer_sweeps.md`](multilayer_sweeps.md).
Background and vocabulary:
[`multilayer_ideas.md`](multilayer_ideas.md).  This file is the single
source of truth for the implementer and the reviewers.  It incorporates
one science review (§10).

## 1. Question and pre-registered verdicts

Does an analytic composition rule let leenef learn targets that a single
fixed-feature layer learns badly at the same sample size, while keeping
"one ridge solve per fit, no gradient steps"?

| Mechanism | Arm | Target family built to need it |
|---|---|---|
| metric learning (A) | `A` | multi-index `y = g(Ux)` (T1) |
| decoded-belief stacking (B) | `B` | hierarchical `y = g(h(x))`, `h` an isotropic-gradient quadratic (T2) |
| both, unified rule | `AB` | hierarchical on a subspace (T3) |

Metric: test `R^2` on noiseless targets.  Primary sample sizes, fixed in
advance: T1 and T2 at `N = 4000`, T3 at `N = 8000`, 10 seeds (0–9).  All
other `N` are secondary (3 seeds, reported, never part of a verdict).

Every comparison is **paired by seed**: `Δ_s = R2_X(s) − R2_Y(s)`, mean
`Δ`, two-sided 95 % paired t-interval `[L, U]`.

- Superiority with threshold `τ`: PASS if `Δ ≥ τ` and `L > 0`; FAIL if
  `U < τ`; otherwise INCONCLUSIVE.
- Non-inferiority with margin `m`: PASS if `L > −m`; FAIL if `U < −m`;
  otherwise INCONCLUSIVE.

`S*` = the single-layer width with the best mean **validation** `R^2`
for that task and `N`.

| Criterion | Tasks | Comparison |
|---|---|---|
| PASS-A | T1a, T1b | `A` vs `S*`, superiority `τ = 0.10` |
| PASS-B | T2a, T2b | `B` vs `S*`, superiority `τ = 0.10` |
| PASS-U | T3 | `AB` vs each of `S*`, `A`, `B`, superiority `τ = 0.05` |
| PASS-U (no loss) | T1, T2 | `AB` vs the better of `A`, `B` by mean validation, non-inferiority `m = 0.02` |
| NO-HARM | all | each of `A`, `B`, `AB` vs `S-1000`, non-inferiority `m = 0.02` |

Reported, not part of pass/fail:

- attribution: `A` vs `B` on T1 and `B` vs `A` on T2 (superiority 0.05;
  a failure means the task did not isolate the mechanism); `AB` vs `A+B`
  on T3 (does the joint metric add anything over metric-then-stack);
- cross-fit: `B-loo` vs `B` and `AB-loo` vs `AB` (non-inferiority 0.02;
  does the cheap leave-one-out suffice);
- energy sensitivity: `B-e-lo`, `B-e-hi` vs `B`;
- belief smoothness: `B-smooth` vs `B`;
- references: `MLP` (a tuned reference, not a ceiling), `G`, oracles.

Overall: GO if PASS-A, PASS-B and NO-HARM all pass; PASS-U decides
whether the unified rule replaces A and B as the working design.
Criteria and task parameters are not changed after the gate rows exist.

## 2. Tasks

Inputs `x ~ N(0, I_d)`, float64.  Per seed, draw the task instance from
the `task` stream and the train (`N`), validation (2000) and test (10000)
sets from the `data` stream; smaller `N` are prefixes of the `N = 16000`
draw.  Standardize `y` with the mean and std of the noiseless target on
an **independent** 100000-sample draw (`norm` stream), never the test
set.  Add `N(0, 0.1^2)` noise to train and validation targets only.

`N ∈ {1000, 2000, 4000, 8000, 16000}`.

- `U`: `r × d`, orthonormal rows (QR of a Gaussian); `z = Ux`.
- `q_m(v) = v^T Q v` with `Q = O diag(c, …, c, −c, …, −c) O^T`, `m/2`
  entries of each sign, `c = 1/sqrt(2m)`, `O` random orthogonal.  Then
  `q` has mean 0, variance 1, and `E[∇q ∇q^T] = 4Q^2 ∝ I`.

| Task | d | Definition | Primary `N` |
|---|---|---|---|
| `t1a_poly` | 30 | `r=3`; `y = z1 z2 + z2 z3 + z3 z1 + z1 z2 z3` | 4000 |
| `t1b_smooth` | 30 | `r=3`; `y = cos(2 z1) + z2 · relu(z3)` | 4000 |
| `t2a_cubic` | 20 | `h = q_20(x)`; `y = h^3` | 4000 |
| `t2b_sin` | 20 | `h = q_20(x)`; `y = sin(1.5 h)` | 4000 |
| `t3_sub_sin` | 40 | `r=16`; `h = q_16(Ux)`; `y = sin(1.5 h)` | 8000 |

Rationale.  T1: the degree-2 part of each target has a rank-3 Hessian, so
the gradient outer product of a fit that captures it spans the subspace;
the rest is degree ≥ 3 and out of reach of fixed features at this `N`.
T2: the outer links are odd and `Q` is sign-balanced, so by symmetry the
degree-2 projection of `y` is proportional to `h` (roughly half of the
variance) and the population gradient metric is isotropic, so a metric
cannot help; the remainder is degree 6 in `x`.  T3: the subspace must be
found first (`r = 16` keeps the within-subspace degree-6 space far above
`N`), then the hierarchy.

### 2.1 Calibration before registration

Run once on design seeds 100 and 101 (never reused), primary `N` only,
arms `S-*` and the oracles.  Required headroom:

- T1: `R2(A-oracle) − R2(S*) ≥ 0.15`;
- T2: `R2(B-oracle) − R2(S*) ≥ 0.15`;
- T3: `R2(AB-oracle) − max(R2(S*), R2(A-oracle)) ≥ 0.15`;
- the oracle being tested reaches `R2 ≥ 0.7`: `A-oracle` on T1,
  `B-oracle` on T2, `AB-oracle` on T3 (`A-oracle` on T3 is a baseline and
  is expected to be low).

If headroom is missing for a task: multiply its `d` by 1.5 (T3: `r` and
`d`) and re-check once.  If an oracle is below 0.7: double the task's
primary `N` once.  If still violated, stop and report; do not improvise.
The frozen task table is recorded before any gate row is computed.

## 3. The leenef layer used by all leenef arms

Plain tensors, float64, no `NEFLayer` (custom encoder covariance).  For
input dimension `p`, width `n`, training inputs `u` (`N_fit` rows):

- base directions `V` (`n × p`): rows uniform on the unit sphere, from
  the `directions` stream;
- gains `g ~ U(0.5, 2.0)`, from the `gains` stream;
- center uniforms `c ∈ [0, 1)^n`, from the `centers` stream;
  `idx_i = floor(c_i · N_fit)` indexes the rows this model is fitted on;
- metric `M` (`p × p`, PSD): `E_i = M^{1/2} V_i / ‖M^{1/2} V_i‖`
  (`M^{1/2}` by `eigh`, negative eigenvalues clamped to 0; a zero row
  falls back to `V_i`; `M = None` means identity and returns `V`
  exactly).  Encoders stay unit vectors; `M` shapes only their
  directional distribution, so its scale is irrelevant;
- `W = diag(g) E`, `b_i = −W_i · u[idx_i]`, activities `A = |u W^T + b|`.

`V`, `g`, `c` depend only on `(seed, layer index, n, p)` — never on the
arm, pass, fold, or `M`.

Fit: accumulate `A^T A`, `A^T Y` in chunks; decoders by
`leenef.solvers.solve_regularized_normal_equations`, `alpha = (a,
"trace")`, with `a` chosen per fit from
`{1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1}` by validation MSE of that
fit's own prediction.  No raw `torch.linalg` solve/inverse/Cholesky
outside `solvers.py` (`eigh` and `qr` are fine).

### 3.1 Closed-form gradient outer product (metric update)

For a fit with decoders `D` (`n × k`) and `S = sign(u W^T + b)` on the
inputs it was fitted on:

    M_new = W^T [ (S^T S / N_fit) ∘ (D D^T) ] W

Production path: this sign-Gram form (chunked `S^T S`).  Test oracle: the
direct per-sample form (`J(u) = D^T diag(s(u)) W`, mean of `J^T J`).
For layers `l ≥ 2` the gradient is the ambient partial derivative with
respect to `(x, ŷ_{l−1})`, treating the belief as a free coordinate.

### 3.2 Composition

Layer 1 input is `x`.  Layer `l ≥ 2` input is `u_l = (x, ŷ_{l−1})`.
Each layer runs an initial fit with metric `M^{(0)}`, then up to `T`
times {metric update §3.1 from the layer's current accepted fit,
re-derive encoders and biases from the same `V, g, c`, refit}.

**Acceptance rule (one rule for every composition step).**  A step is
kept only if it lowers validation MSE (the fit's validation MSE at its
selected alpha, strict inequality); the first rejection stops.

- Metric update: the refit replaces the layer's accepted fit only if its
  validation MSE is lower; otherwise the layer keeps its accepted fit and
  attempts no further updates.  The layer's output is its accepted fit.
- Added layer: layer `l + 1` (its accepted fit) is kept only if its
  validation MSE is lower than layer `l`'s; otherwise the stack ends at
  layer `l`.  The stack's output is its last accepted layer.

Rejected fits are recorded with `accepted = false`.  The rule is part of
every model, including every fold model of §3.3: "the upstream prefix of
depth `l − 1`" means the output of the last accepted layer among its
first `l − 1` layers.

Initial metric: layer 1 uses `M^{(0)} = I`.  Layer `l ≥ 2` uses
`M^{(0)} = blockdiag(M_x, s · I_k)` where `M_x` is the `x`-block of
the metric **used by the previous layer's accepted fit** (arms with
metric learning; only validated metrics propagate) or `I_d` (arms
without), and `s > 0` is found by bisection on
`log s` so that the **realized** block energies of the resulting unit
encoders satisfy `energy_ŷ / energy_x = ρ`, with `ρ` the arm's energy
ratio (1 unless stated):

    energy_x = mean_i E_i[x] C_x E_i[x]^T,   energy_ŷ = mean_i E_i[ŷ] C_ŷ E_i[ŷ]^T

(`C` = training covariance of the block).  "A new represented variable
enters with the same pre-activation energy as the input": the NEF radius
convention, and the only inter-layer scaling rule.

### 3.3 What the next layer trains on (cross-fitting)

Validation and test inputs to layer `l` always come from the upstream
model fitted on the full training set.  Training inputs come from one of:

- **`kfold` (primary, exact):** nested 5-fold.  To obtain training
  inputs for layer `l` of a model fitted on index set `I`, split `I`
  into 5 folds (`folds` stream; a deterministic function of the seed and
  `|I|`), and for each fold fit the **entire upstream prefix** (layers
  `1 … l−1`, including all metric updates, acceptance decisions, alpha selection, and its own
  nested cross-fitting) on the other four folds and predict the held-out
  fold.  A held-out label never influences the prediction for its own
  row.
- **`loo` (comparison arms only):** per-level decoder leave-one-out from
  the full-data fit: `P = (A^T A + reg I)^{-1}` via
  `leenef.solvers.inverse_from_normal_equations` at the selected alpha,
  `h_i = a_i^T P a_i`, `ŷ_i^{loo} = (ŷ_i − h_i y_i) / (1 − h_i)`,
  `1 − h_i` clamped below at `1e-6`, regularizer treated as fixed.
  Exact for the decoders of a label-independent layer; approximate once
  a metric update or an upstream layer has seen the labels.

## 4. Arms

`n0 = 1000`; all stacked arms use `n0` per layer.

| Arm | Definition |
|---|---|
| `S-n`, `n ∈ {1000, 2000, 4000, 8000}` | one layer, `M = I`, one fit |
| `A` | one layer, `T = 3` |
| `B` | three layers, `T = 0`, `M_x = I`, `kfold` |
| `B-loo` | as `B` with `loo` |
| `B-e-lo`, `B-e-hi` | as `B` with `ρ = 1/16`, `ρ = 16` |
| `B-smooth` | as `B`, but the belief a layer forwards (train, validation, test, and in every fold model) is its prediction at `min(10 · a*, 1)`, one grid step smoother than its selected alpha `a*`; the layer's own output and acceptance still use `a*` |
| `A+B` | three layers, `kfold`; layer 1 `T = 2`; layers 2–3 `T = 0` with `M_x` from the previous layer |
| `AB` | three layers, `kfold`, `T = 2` in every layer |
| `AB-loo` | as `AB` with `loo` |
| `A-oracle` | one layer, one fit, `M = U^T U` (T1, T3) |
| `B-oracle` | two layers; layer 2 input is `(x, h(x))` with the true standardized `h`, `M_x = I`, `T = 0` (T2, T3) |
| `AB-oracle` | as `B-oracle` with `M = U^T U` in layer 1 and `M_x = U^T U` in layer 2 (T3) |
| `G` | batch gated-regression surrogate, §5 |
| `MLP` | gradient-trained reference, §6 |

Recorded after **every** fit of the full-data model (layer, pass):
selected alpha; validation and test `R^2`; for the accepted fit of a
layer that feeds a next layer, `R^2` of the cross-fitted training
prediction (the belief actually forwarded) against the noisy training
targets next to the validation `R^2` against noisy validation targets
(optimism check; `None` for every other fit, for the last layer, which
is never cross-fitted, and for layers followed by an oracle belief); the
two realized block energies; metric spectrum summary (effective rank
`exp(entropy of normalized eigenvalues)`, top-eigenvalue share);
where defined, subspace alignment `tr(U M_x U^T) / tr(M_x)` **and**
`r · λ_min(U M_x U^T) / tr(M_x)` (T1, T3), and the Pearson correlation
of the layer's test prediction with `h` (T2, T3), and whether the fit
was accepted.  The headline number (the row's `validation_r2` and
`test_r2`) is the stack's output: the accepted fit of its last accepted
layer.  `T` in the table above is the maximum number of metric updates.

## 5. Arm `G` — batch gated-regression surrogate

A batch, squared-loss surrogate of gated linear networks (Veness et al.
2021), not a reimplementation: every neuron predicts the target by a
local ridge solve, gated by fixed random half-spaces of the **raw
input**; layers pass neuron predictions forward.

- Layer sizes `[128, 128, 1]`; layer 0 "predictions" are `x`.
- Neuron `i` has 2 unit hyperplanes (`gln` stream) hinged at training
  points; context = the 2-bit code of
  `1[w_ij · (x − x[idx_ij]) > 0]` (4 contexts).
- Per neuron and context: ridge-regress `y` on
  `[previous layer predictions, 1]` over the training rows in that
  context; an empty context yields weights 0.
- Training inputs to layers ≥ 2: per-level 5-fold out-of-fold neuron
  predictions (not nested; recorded as a limitation).
- One trace-policy alpha for the whole network from
  `{1e-4, 1e-3, 1e-2, 1e-1}`, by validation MSE of the final output.
- Tensor-only: per-context Grams via chunked `gate_onehot^T @ (P ⊗ P)`,
  batched solve.  This requires `regularization_strength` and
  `regularized_normal_matrix` in `src/leenef/solvers.py` to accept
  batched `(..., m, m)` input with 2-D behavior bit-for-bit unchanged —
  the **only** permitted change under `src/`.

## 6. Arm `MLP`

Two hidden layers of 512 ReLU units, scalar output, MSE, Adam, batch 128,
`lr ∈ {1e-3, 3e-3}`, no weight decay, up to 300 epochs, early stopping on
validation MSE with patience 30 (restore best).  Explicit generators for
initialization (`mlp_init`) and batch order (`mlp_batch`); construct
modules with the global RNG state saved and restored; no dropout;
float32.  Report the learning rate with the better validation MSE.

## 7. Files

- `benchmarks/ml_gate/__init__.py`
- `benchmarks/ml_gate/tasks.py` — task table, generation, sub-RNG streams.
- `benchmarks/ml_gate/coupled.py` — §3 primitives, layer, stack,
  cross-fitting.
- `benchmarks/ml_gate/gln.py` — §5.
- `benchmarks/ml_gate/mlp_reg.py` — §6.
- `benchmarks/ml_gate/run_gate.py` — runner.
- `benchmarks/ml_gate/analyze_gate.py` — tables and the §1 verdicts.
- `tests/test_ml_gate.py`
- `src/leenef/solvers.py` — batched regularization only (§5).

Sub-RNG streams: explicit `torch.Generator`s seeded from
`(seed, stream name)` only, in the style of
`benchmarks/sl_clean/_phase_c_shared.py::_make_subrngs_phase_c`; streams
that are per layer / width / fold derive deterministically from the seed
and those integers.  Nothing draws from the global RNG.

Runner:

- unit of work = one `(task, N, seed)` cell computing all requested arms
  (data built once); one result row per `(task, N, seed, arm)`;
- `--plan calibration` (§2.1: design seeds, primary `N`, `S-*` and
  oracles), `--plan gate` (primary `N` × seeds 0–9, other `N` × seeds
  0–2, all arms), or explicit `--tasks/--n-train/--seeds/--arms`;
  `--out` (default `results/ml_gate/g1.json`); `--workers` (processes,
  `imap_unordered`); `--threads` (torch threads per worker); `--smoke`
  (tiny `d`, `N`, widths, 2 folds; all arms; under a minute);
- the parent is the only writer; the JSON is rewritten atomically after
  every finished cell; a rerun skips rows whose `code_identity` and
  config match;
- every row carries `code_identity` and hardware info (reuse
  `benchmarks/sl_clean/sl_repro.py`), the frozen task parameters, the
  full arm config, seed, wall time, and the per-fit records of §4;
- `python -u`, `flush=True` progress lines.

Analyzer: tolerant of partial JSON; uses only rows matching the current
`code_identity`; no dependencies beyond the package's declared ones;
refuses to proceed if one `(task, N, seed, arm)` has rows with different
configs; prints per-task tables (`R^2` mean ± SE by arm and `N`),
the calibration headroom check for `--plan calibration` output, and
evaluates §1 literally (paired intervals), printing PASS / FAIL /
INCONCLUSIVE / INCOMPLETE per criterion.

## 8. Tests (fast, deterministic, float64)

1. Metric update: sign-Gram form equals the direct per-sample form and
   an autograd Jacobian outer product (`k = 3`).
2. Leave-one-out equals brute-force refits with the regularizer frozen
   at the full-data value.
3. Encoders: `M = None` returns exactly the base directions; rows have
   unit norm; a rank-deficient `M` gives encoders in its range.
4. Shared streams: identical `V`, `g`, `c` across arms, passes and folds
   for one seed; different across seeds.
5. Initial block metric: the realized block-energy ratio equals `ρ` for
   `ρ ∈ {1/16, 1, 16}` (tolerance 1e-6 relative).
6. **No label leak under `kfold`:** perturbing the training labels of one
   fold leaves the cross-fitted layer-2 and layer-3 training inputs of
   that fold bit-identical, for `B` and for `AB`.
7. Gated surrogate: the batched solve equals an explicit per-neuron,
   per-context loop on a small case; with zero hyperplanes each neuron
   is a plain ridge fit and the network is a composition of ridge fits.
8. `solvers.py`: 2-D results unchanged; batched equals stacked 2-D.
9. Determinism: the smoke cell run twice gives identical rows (excluding
   timing fields).
10. Learning sanity: on a tiny single-index task (`d = 10`, `y = z^2`,
    `N = 500`, `n = 300`) two metric updates are accepted and the
    alignment after them exceeds both 0.5 and the alignment after zero.
11. Resume: a second run over an existing JSON recomputes nothing.
12. Analyzer: the paired-interval verdict logic on hand-made rows
    (one PASS, one FAIL, one INCONCLUSIVE, one INCOMPLETE).
13. Acceptance rule: with the metric update replaced by a harmful one
    (e.g. a random rank-1 metric), the update is rejected, recorded with
    `accepted = false`, no further update is attempted, and the layer's
    output and the row's headline equal the initial fit; with a harmful
    second layer (e.g. belief replaced by noise and `ρ` large) the stack
    output equals layer 1 and no third layer is fitted; the next layer's
    `M_x` is the metric used by the accepted fit, not a fresh update; a
    fold model that stops early forwards its last accepted layer's
    prediction.
14. `B-smooth`: the forwarded belief uses `min(10 · a*, 1)` in the full
    model and in fold models, while the layer's record uses `a*`.

## 9. Acceptance commands

    V=/home/amnesia/Persistent/src/leenef/venv/bin
    export PYTHONPATH=$PWD/src:$PWD
    $V/python -m pytest tests/test_ml_gate.py tests/test_core.py -q
    $V/ruff check src/leenef/ tests/ benchmarks/
    $V/ruff format --check src/leenef/ tests/ benchmarks/
    mkdir -p .research-runs
    $V/python -u -m benchmarks.ml_gate.run_gate --smoke --out .research-runs/ml_gate_smoke.json
    $V/python -m benchmarks.ml_gate.analyze_gate .research-runs/ml_gate_smoke.json

The calibration and the gate are **not** to be run by the implementer.

## 10. Science review record

One pre-implementation review (cross-family).  Adopted: sign-balanced
quadratic and odd outer links so T2 isolates stacking; nested k-fold over
the whole upstream prefix as the exact cross-fit, with decoder
leave-one-out demoted to comparison arms; `r = 16` in T3 and a
calibration step on design seeds; realized-energy balancing and logging
of block energies and metric spectrum; attribution contrasts and the
`A+B` control; validation-selected `S*`, independent normalization draw,
paired intervals with more seeds at the primary sizes and an explicit
INCONCLUSIVE outcome; cross-fitting and relabeling of arm `G`.  Not
adopted: replacing the sign-Gram production path by the per-sample
gradient form (the sign-Gram statistic is part of what is being
demonstrated and is cheap at `n0 = 1000`; the per-sample form is the
test oracle).

## 11. Timing probe (off-protocol, 2026-12-07)

Three cells were run once on seed 777 (neither a design nor a gate seed)
to measure wall time, at code `dd7d09f`, 3 threads per process, three
processes sharing a 12-thread machine.  Output was written to `/tmp` and
deleted; nothing below is gate evidence, and no criterion, task
parameter, or arm has been changed because of it.

| Cell | Arms | Wall time |
|---|---|---|
| `t1a_poly`, `N = 4000` | 15 | 165 s |
| `t2b_sin`, `N = 4000` | 15 | 161 s |
| `t3_sub_sin`, `N = 16000` | 17 | 316 s |

The largest per-arm costs are `S-8000` (31–57 s), `MLP` (15–64 s),
`AB` and `A+B` (22–45 s each), and `G` (15–20 s).

Because the probe also printed scores, they are recorded here so that the
peek is on file (test `R^2`, one seed):

| Arm | `t1a_poly` 4000 | `t2b_sin` 4000 | `t3_sub_sin` 16000 |
|---|---|---|---|
| best `S-n` | 0.707 | 0.438 | 0.359 |
| `A` | 0.979 | 0.319 | 0.313 |
| `B` | 0.653 | 0.560 | 0.384 |
| `B-loo` | 0.678 | 0.636 | 0.402 |
| `A+B` | 0.982 | 0.499 | 0.467 |
| `AB` | 0.990 | 0.463 | 0.458 |
| `AB-loo` | 0.991 | 0.547 | 0.518 |
| oracle (`A` / `B` / `AB`) | 0.988 | 0.989 | 0.993 |
| `G` | 0.592 | 0.302 | 0.196 |
| `MLP` | 0.946 | 0.436 | 0.933 |

Observations to keep in mind when reading the gate, not conclusions:
metric learning reached the oracle on the multi-index cell (alignment
0.10 → 0.58 → 0.90 → 0.98 over three updates); on the isotropic
hierarchical cell metric updates lowered accuracy pass by pass; stacking
gained over the best single layer but stayed far below the oracle, and
the correlation of the forwarded belief with `h` fell as the belief got
better at predicting `y` (0.87 at layer 1); layers 2–3 selected the
largest alpha in the grid.

## 12. Amendment 1 (2026-12-07, before any design-seed or gate-seed row)

Motivated by the off-protocol probe of §11 and one follow-up pilot on the
same seed (777).  No design seed (100, 101) and no gate seed (0–9) had
been run when this amendment was written.  The §1 criteria, tasks,
primary sizes and seeds are unchanged.

Changes:

1. **Acceptance rule (§3.2).**  Every composition step — a metric update
   or an added layer — is kept only if it lowers validation error; the
   first rejection stops.  Reason: in the probe, metric updates lowered
   accuracy pass by pass on the isotropic hierarchical cell (0.363 →
   0.319).  A rule that cannot decline a harmful step is not a usable
   composition rule, and "keep a step only if it helps" is the same
   validation-based selection already used for alpha.  NO-HARM stays a
   criterion: it now tests whether validation-based acceptance carries
   over to the test set.
2. **Only validated metrics propagate (§3.2).**  The next layer's `M_x`
   is the metric used by the previous layer's accepted fit, not a fresh,
   unvalidated update computed from it.
3. **Alpha grid extended to 1 (§3).**  Layers 2–3 selected the largest
   grid value in the probe.
4. **New reported arm `B-smooth` (§4)** and tests 13–14 (§8).

Considered and **not** adopted: forwarding a heavily regularized ("smooth")
decode as the belief.  The pilot contradicted its premise.  Seed 777,
`N = 4000`, width 1000, layer-1 alpha forced, layer 2 trained on the
leave-one-out belief:

| Layer-1 alpha | belief corr. with `h` (`t2b_sin`) | layer-2 test `R^2` (`t2b_sin`) | layer-2 test `R^2` (`t2a_cubic`) |
|---|---|---|---|
| 1e-3 | 0.820 | 0.556 | 0.333 |
| 1e-2 | 0.869 | 0.626 | 0.384 |
| 1e-1 | 0.889 | 0.680 | 0.447 |
| 1 | 0.801 | 0.557 | 0.351 |
| 10 | 0.553 | 0.347 | 0.222 |

Belief quality peaks within one grid step of the alpha that validation
selects anyway, and heavier smoothing destroys it.  `B-smooth` registers
the one-step effect cheaply instead of building a selection mechanism
around it.

What the pilot does suggest, recorded as a hypothesis for after the gate:
layer 2 is close to the best achievable given the belief it receives
(a belief correlated 0.89 with `h` supports roughly `R^2 ≈ 0.6` on
`sin(1.5 h)`), so stacking is limited by how well layer 1's decode
estimates the hidden feature, not by the reader.  Forwarding the
prediction of `y` cannot fix that; improving the hidden represented
variable itself would.
