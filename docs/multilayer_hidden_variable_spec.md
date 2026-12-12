# Multi-layer gate G3 — hidden represented variable by sensitivity feedback (draft spec)

Status: **draft for discussion; not reviewed, not implemented; one
off-protocol pilots (§9 synthetic, §10 real data).**  Background: [`multilayer_ideas.md`](multilayer_ideas.md) (Idea
E), [`multilayer_sweeps.md`](multilayer_sweeps.md) (gates G1, G2),
[`multilayer_paper_notes.md`](multilayer_paper_notes.md) (evidence
ledger).

## 1. Question

G1 showed that forwarding the prediction of `y` to a second population
helps on one hierarchical target, fails on the other, and saturates far
below the oracle that forwards the true hidden feature (ledger F3, F4).
The second population is not the problem; the forwarded variable is.

Can the first population's **decoder** be corrected, in closed form,
from what the second population reports back, so that the forwarded
variable becomes the one the second population needs — with encoders
fixed everywhere and every step a ridge solve on additive statistics?

## 2. The rule

Two fixed populations as in the G1 spec §3 (abs neurons, unit encoders,
gains `U(0.5, 2)`, hinges at training rows, trace-policy ridge with
alpha chosen from `{1e-6, …, 1}` by validation MSE).

- Population 1 (`n_1` neurons) sees `x` and decodes a represented
  variable `z = a_1(x) D_z` with `k` coordinates, `k` = number of
  outputs.
- Population 2 (`n_2` neurons) sees `(x, z)` with equal block energy
  (G1 spec §3.2, `ρ = 1`) and decodes `ŷ = a_2(x, z) D_2`.

**Step 0** is two-layer stacking with decoder leave-one-out (`B-loo`
truncated to two layers): `D_z = ridge(A_1, Y)`; population 2 is fitted
on the leave-one-out `z` of the training rows and reads the plain `z`
on validation and test rows.

**Feedback step.**  From the current accepted pair `(D_z, D_2)`:

1. per training row, population 2 reports its leave-one-out residual
   `r_i = (y_i − ŷ_i) / (1 − h_i^{(2)})` and its sensitivity to the
   represented variable `J_i = ∂ŷ/∂z = D_2^T diag(s_i) W_2[:, z]`
   (`s_i` = signs of population 2's pre-activations; the same
   per-sample gradient whose average outer product is the metric of
   Idea A, restricted to the `z` block);
2. population 1 solves one weighted ridge problem for a decoder
   correction, for `k = 1`:
   `ΔD = (B^T B + reg)^{-1} B^T r`, `B = diag(J) A_1`,
   with the regularizer from the same alpha grid and trace policy;
3. the corrected variable is forwarded — leave-one-out on training
   rows (closed form for the weighted problem:
   `δz_i^{loo} = (a_i ΔD − J_i (a_i^T P_B a_i) r_i) / (1 − h_i^{B})`,
   `h_i^{B} = J_i^2 a_i^T P_B a_i`), plain on validation and test rows —
   and population 2 is refitted from scratch on the new inputs (same
   base directions, gains, center uniforms; block scale recomputed);
4. the alpha of step 2 is the one whose refitted model has the lowest
   validation MSE; the step is kept only if that MSE is strictly lower
   than the current accepted model's (the G1 acceptance rule).  Up to
   `T = 5` steps, stop at the first rejection.

`B^T B` and `B^T r` are additive over samples for a fixed pair
`(D_z, D_2)`.  No encoder changes at any point.  The general form for
`k` coordinates and `m` outputs uses rows `J_i ⊗ a_i` (`J_i` is
`m × k`); G3 exercises only `k = m = 1`.

**Function-space variant (`E-tp`, comparison arm).**  Population 1
keeps a per-row target `T` (initially `Y`) and always holds
`D_z = ridge(A_1, T)` at its step-0 alpha.  A feedback step moves the
target: `T_i ← T_i + J_i r_i / (J_i^2 + μ)`, `μ = c · mean_i J_i^2`,
`c` from `{1e-2, …, 1e2}` by the validation rule of item 4.  No new
Gram matrix is needed (the factorization of `A_1^T A_1` is reused), and
the leave-one-out `z` is the ordinary closed form with target `T`.  It
scales to many coordinates and outputs
(`δz_i = J_i^T (J_i J_i^T + μ I)^{-1} r_i`), where the exact step needs
an `n_1 k × n_1 k` system.

### What this is, stated plainly

- It is a **Gauss–Newton step on the hidden decoder**, with the readout
  re-solved exactly after each step (variable projection).  A
  `k`-dimensional error signal crosses one layer.  "No gradient flow
  between layers" (P2) therefore becomes "no gradient *steps*, no
  learning rate, encoders fixed, every update a ridge solve".  The paper
  has to say this in these words.
- Related families that a literature check must position it against
  before any novelty claim (citations from memory, to be verified by
  that check): the method of auxiliary coordinates
  (Carreira-Perpiñán & Wang 2014), Gauss–Newton readings of target
  propagation (Meulemans et al. 2020; Bengio 2020), variable projection
  (Golub & Pereyra), alternating least squares for multi-layer random
  feature networks, and NEF error-modulated decoder learning (PES).
- NEF reading: population 1 computes a function across a connection;
  the correction is the batch least-squares form of PES driven by the
  downstream error scaled by the downstream population's local gain.
  This is target propagation aimed at the low-dimensional *represented
  variable*, which is why it needs neither an inverse of `abs` nor
  encoder updates — the two things the earlier target-propagation
  attempts (ledger F0c, F0d) depended on.

### What it costs (principles)

| Property | Status under E |
|---|---|
| P1 encoders fixed | yes, never redrawn (unlike Idea A) |
| P2 analytic solves | yes; one sensitivity signal per step crosses one layer |
| P3 additive statistics | within a step; population 2's statistics are stale after each accepted step (one data pass per step) |
| P4 task only via targets | `Y`, plus `J` and `r`, which depend on `Y` through `D_2` |
| P6 exact no-forgetting | only above a frozen `D_z` |

## 3. Tasks

The G1 hierarchical tasks, unchanged (`benchmarks/ml_gate/tasks.py`):
`x ~ N(0, I_{20})`, `h = q_{20}(x)` a sign-balanced quadratic, noise
`0.1` on training and validation targets, validation 2000, test 10000.

| Task | Link | Role |
|---|---|---|
| `t2a_cubic` | `y = h^3` | verdict (stacking failed here in G1) |
| `t2b_sin` | `y = sin(1.5 h)` | verdict (stacking passed and saturated here) |
| `t2c_even` | `y = cos(1.5 h)` | reported limit case, see below |

`t2c_even` is new.  With an even link the degree-2 part of `y` carries
no information about the sign of `h`, so step 0 gives the feedback
almost nothing to refine.  The expected outcome is **no gain**; it is
registered as a reported scope test ("the rule refines a foothold, it
does not create one"), not as part of the verdict.

Primary `N = 4000`, seeds 0–9.  Secondary `N ∈ {1000, 2000, 8000,
16000}`, seeds 0–2, reported only.

## 4. Arms

`n_2 = 1000` throughout.

| Arm | Definition |
|---|---|
| `S-n`, `n ∈ {1000, 2000, 4000, 8000}` | single layer (as G1) |
| `B2-n_1`, `n_1 ∈ {1000, 4000}` | step 0 only |
| `E-n_1`, `n_1 ∈ {1000, 4000}` | step 0 plus up to 5 feedback steps |
| `E-tp-4000` | function-space variant |
| `E-in-4000` | as `E-4000` with the in-sample residual and in-sample corrected `z` (no leave-one-out in the feedback) |
| `R-oracle-n_1`, `n_1 ∈ {1000, 4000}` | population 2 reads population 1's leave-one-out ridge fit of the **true** `h`: the best any decoder rule can do with this fixed population |
| `B-oracle` | population 2 reads the true `h` (as G1) |
| `MLP` | tuned gradient reference (as G1) |

The primary arm is `E-4000`: the population that must represent `h`
gets the capacity, and the total (5000 neurons, statistics of 4000²
and 1000²) stays below `S-8000`.  `E-1000` covers the widths of the
off-protocol pilot so that no pilot number is needed later.

Recorded per fit and step: alphas, validation and test `R^2`, accepted
flag, correlation and `R^2` of `z` against `h` on test, mean `J^2`,
norm of `ΔD`, residual variance, wall time.

## 5. Pre-registered verdict

Paired by seed, two-sided 95 % paired t-intervals `[L, U]`, G1
definitions of superiority and non-inferiority.  `S*` = single-layer
width with the best mean validation `R^2`.

| Criterion | Tasks | Comparison |
|---|---|---|
| PASS-E | `t2a_cubic`, `t2b_sin` | `E-4000` vs `S*`, superiority `τ = 0.10` |
| PASS-FB | `t2a_cubic`, `t2b_sin` | `E-4000` vs `B2-4000`, superiority `τ = 0.05` |
| NO-HARM | all three | `E-n_1` vs `B2-n_1` and vs `S-1000`, non-inferiority `m = 0.02` |

GO if PASS-E and PASS-FB pass on both verdict tasks and NO-HARM passes
everywhere.  A split outcome is reported per task, not rounded up.

Reported, not part of pass/fail: `E-tp-4000` vs `E-4000`
(non-inferiority 0.02: may the scalable form replace the exact step?);
`E-in-4000` vs `E-4000` (is cross-fitting needed in the feedback?);
`E-1000` vs `B2-1000`; the gap decomposition
`B2 → E → R-oracle → B-oracle` (how much of the representable ceiling
the rule reaches, and how much is lost to the fixed population);
accepted steps; `t2c_even`; `MLP`; secondary `N`.

Calibration on design seeds 100–101 before registration (arms `S-n`,
`B2`, oracles only): require `R-oracle-4000 − B2-4000 ≥ 0.10` on both
verdict tasks, otherwise PASS-FB is unreachable by construction; if
missing, use `n_1 = 8000` for the primary arm once, else stop and
report.

## 6. Known limits (to be stated in the paper whatever the outcome)

- `k` equals the number of outputs and the variable starts at the
  prediction of `y`.  A hidden variable with more coordinates than
  outputs, or one that step 0 cannot see (`t2c_even`), is out of scope
  of this rule.
- Two layers.  Deeper stacks and the weight-tied (recurrent) form are
  not tested here.
- Synthetic only.  G1 → G2 showed that a decisive synthetic result can
  shrink to a width factor on real data.  If G3 passes, the next gate
  is real data at the 2000 + 2000 budget of the earlier multilayer
  panels (greedy 95.4 / 46.1 %, gradient target propagation 98.5 /
  50.6 %, end-to-end 98.6 / 59.2 % on MNIST / CIFAR-10), where the
  function-space variant is the only affordable form for ten outputs.
- Decoder leave-one-out ignores that `J`, `r` and the acceptance
  decisions depend on the left-out label.  This affects quality, not
  the validity of test scores; G1 found decoder leave-one-out at least
  as good as exact nested cross-fitting.

## 7. Process (proposed)

1. Discuss this draft; settle the open choices of §8.
2. Literature check for §2 (delegated, bounded).
3. Science review of the design by GPT-6.3 Astra.
4. Implementation by GPT-6.2 Sol in `benchmarks/ml_gate/` (new module
   and arms; existing G1 behavior unchanged), review by Claude Opus.
   Changing `benchmarks/` changes the content-based code identity; the
   G2 verdict is recorded and reproducible at `e189ef0`.
5. Calibration, registration, run, analysis, ledger update.

Expected cost: minutes per cell (the largest solves are 4000-wide);
`S-8000` and `MLP` dominate as in G1.

## 8. Open choices for discussion

1. Primary arm `E-4000` versus the pilot's `E-1000`.
2. Whether the alpha of the feedback step is selected by a full refit
   of population 2 (proposed: exact, seven refits per step) or by the
   validation error of the linearized correction (one refit per step).
3. Whether to authorize an off-protocol seed-777 pilot of exactly this
   rule before paying for review and implementation (script and output
   kept under `results/ml_gate/pilots/`).
4. Whether `t2c_even` and the two ablation arms are worth their
   implementation and review cost.

## 9. Pilot of this draft (off-protocol, 2026-12-12)

Seed 777, `N = 4000`, one run; script, log and JSON in
`results/ml_gate/pilots/2026-12-12_e_feedback/`.  `t2c_even` was
emulated from the standardized `h` of `t2b_sin`.  Not gate evidence; no
criterion above was changed because of it.  Open choices 1–4 of §8 were
settled before it ran (primary `E-4000`, full-refit selection, all three
extras kept).

Test `R^2` (accepted feedback steps in parentheses):

| Arm | `t2b_sin` | `t2a_cubic` | `t2c_even` |
|---|---|---|---|
| best `S-n` | 0.438 | 0.376 | 0.094 |
| `B2-1000` → `E-1000` | 0.626 → 0.737 (4) | 0.447 → 0.447 (0) | 0.100 → 0.100 (0) |
| `B2-4000` → `E-4000` | 0.784 → 0.869 (3) | 0.500 → 0.500 (0) | 0.097 → 0.097 (0) |
| `E-in-4000` | 0.871 (5) | 0.488 (1) | 0.097 (0) |
| `E-tp-4000` | 0.862 (4) | 0.500 (0) | 0.097 (0) |
| `R-oracle-1000` / `-4000` | 0.803 / 0.926 | 0.630 / 0.756 | 0.744 / 0.904 |
| `B-oracle` | 0.989 | 0.888 | 0.983 |

Correlation of `z` with `h` on test, `E-4000`: `t2b_sin` 0.934 → 0.971
(representable ceiling 0.986); `t2a_cubic` 0.909, unchanged.

Observations, not conclusions:

- On `t2b_sin` the feedback adds +0.09 to +0.11 and reaches about 60 %
  of the way from step 0 to the representable ceiling; most of it comes
  from the first step.  The in-sample and function-space variants are
  within 0.01 of the exact step.
- On `t2a_cubic` every candidate step lowers validation `R^2`, and the
  best candidate is always the most heavily regularized one (the grid
  edge), so the acceptance rule keeps step 0.  A possible reason: with
  `y = h^3` the output is insensitive to `h` near zero, so the
  sensitivity-weighted problem rests on a few tail rows.  The effective
  sample size `(Σ J_i^2)^2 / Σ J_i^4` should be recorded in the gate.
- On `t2c_even` nothing happens, as predicted.
- The width of population 1 moves the result more than the feedback
  does (step 0: 0.626 → 0.784 on `t2b_sin`, 0.447 → 0.500 on
  `t2a_cubic`), and the representable ceilings (0.93, 0.76) are well
  below the true-`h` oracle (0.99, 0.89): the fixed population's
  capacity for the hidden variable is the larger limit.
- Under the draft criteria of §5 this pilot would read: PASS-E plausible
  on both tasks, PASS-FB on `t2b_sin` only — a split, hence NO-GO.

## 10. Real-data pilot (off-protocol, 2026-12-12)

Seed 777, one run; script, log and JSON in
`results/ml_gate/pilots/2026-12-12_e_real/`.  G2 loaders and split; the
test set was never touched: the 10000 validation rows were halved into
val-A (every alpha, step and acceptance decision) and val-B (reported
below, 5000 rows, so about ±0.3 to ±0.7 pp per entry).  Function-space
variant with `k = 10` class beliefs, up to 3 steps, both a hypersphere
and a 5×5 receptive-field family for the directions on `x`.  Not gate
evidence.

Val-B accuracy (%):

| Dataset / family | `S-4000` | `S-8000` | stack 2000 + 2000 (step 0) | with feedback |
|---|---|---|---|---|
| MNIST / hypersphere | 96.38 | 97.18 | 96.62 | 96.92 |
| MNIST / receptive field | 97.04 | 97.64 | 97.42 | 97.50 |
| Fashion-MNIST / hypersphere | 88.08 | 88.88 | 88.10 | 88.58 |
| Fashion-MNIST / receptive field | 89.08 | 89.52 | 88.52 | 88.70 |
| CIFAR-10 / hypersphere | 49.14 | 50.58 | 49.10 | 49.06 |
| CIFAR-10 / receptive field | 54.22 | 55.66 | 55.30 | 55.36 |

Observations, not conclusions:

- At an equal neuron budget the stack is within about ±1 pp of the
  single layer (−0.6 to +1.1), the feedback adds 0.0 to +0.5 pp, and no
  cell reaches the 8000-neuron single layer.  The end-to-end yardsticks
  (98.6 % MNIST, 59.2 % CIFAR-10 at 2000 + 2000) are out of reach.
- Validation **MSE** drops sharply with stacking (MNIST 0.0151 → 0.0103,
  below the 8000-neuron layer's 0.0126; CIFAR-10 receptive field 0.0682
  → 0.0610 against 0.0663) while accuracy barely moves: the second
  population sharpens the belief toward the one-hot code without
  changing its ranking.  MSE-based acceptance is therefore a weak proxy
  for accuracy here (almost every step was accepted).
- A reading that connects to the neuron-selection work (its ledger item
  N17: regressing a strong teacher's logits does not help a fixed-feature
  layer): on these datasets the fixed population is **feature-limited,
  not target-limited**.  The feedback rule improves the hidden *target*;
  on the synthetic hierarchies the target was the limit by construction,
  on real classification data it is not.

Consequence for this draft: a real-data gate for this rule is not worth
registering as a headline test.  Whether the synthetic gate of §§3–5 is
still run, to make the positive (`t2b_sin`) and negative (`t2a_cubic`,
even link, real data) findings citable, is an open decision.
