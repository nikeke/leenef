# Multi-layer sweep log

Chronological execution log for the multi-layer effort.  Designs live in
[`multilayer_ideas.md`](multilayer_ideas.md) and the per-gate specs.

## G1 — synthetic falsification gate (2026-12-07)

- Spec: [`multilayer_gate_spec.md`](multilayer_gate_spec.md), including
  Amendment 1.  Code: `benchmarks/ml_gate/` at `cc36a18`.
- Result: `results/ml_gate/g1.json` (1858 rows, one `code_identity`
  `dd88afa9…`), log `results/ml_gate/g1.log`.  Calibration (design seeds
  100–101) passed in round 1 with the task table unchanged; the gate ran
  110 cells in about two hours at 4 workers × 3 threads.
- Reproduce the tables and verdicts:
  `python -m benchmarks.ml_gate.analyze_gate results/ml_gate/g1.json`.

### Registered verdict

**Gate: FAIL.  Unified rule: FAIL.**  Criteria were not adjusted.

| Criterion | Task | Contrast | Δ test `R^2` [95 % paired CI] | Status |
|---|---|---|---|---|
| PASS-A | `t1a_poly` | `A` − `S-8000` | +0.272 [+0.266, +0.278] | PASS |
| PASS-A | `t1b_smooth` | `A` − `S-8000` | +0.472 [+0.463, +0.480] | PASS |
| PASS-B | `t2a_cubic` | `B` − `S-8000` | +0.033 [−0.019, +0.084] | **FAIL** |
| PASS-B | `t2b_sin` | `B` − `S-8000` | +0.266 [+0.248, +0.283] | PASS |
| PASS-U | `t3_sub_sin` | `AB` − `S-8000` | +0.009 [−0.019, +0.037] | **FAIL** |
| PASS-U | `t3_sub_sin` | `AB` − `A` | +0.103 [+0.083, +0.123] | PASS |
| PASS-U | `t3_sub_sin` | `AB` − `B` | +0.054 [+0.030, +0.078] | PASS |
| PASS-U (no loss) | T1, T2 | `AB` − better of `A`, `B` | −0.003 … +0.012 | PASS (4/4) |
| NO-HARM | all | `A`, `B`, `AB` − `S-1000` | ≥ 0.000 | PASS (15/15) |

`S*` was `S-8000` on every task.

### Test `R^2` at the primary sample size (mean of 10 seeds)

| Arm | `t1a_poly` | `t1b_smooth` | `t2a_cubic` | `t2b_sin` | `t3_sub_sin` |
|---|---|---|---|---|---|
| `S-1000` | 0.523 | 0.406 | 0.356 | 0.367 | 0.186 |
| `S-8000` | 0.709 | 0.505 | 0.409 | 0.409 | 0.339 |
| `A` | 0.981 | 0.977 | 0.356 | 0.367 | 0.245 |
| `B` | 0.639 | 0.529 | 0.442 | 0.675 | 0.294 |
| `B-loo` | 0.661 | 0.540 | 0.496 | 0.693 | 0.315 |
| `A+B` | 0.965 | 0.941 | 0.437 | 0.675 | 0.342 |
| `AB` | 0.988 | 0.988 | 0.438 | 0.674 | 0.348 |
| `AB-loo` | 0.989 | 0.989 | 0.496 | 0.694 | 0.390 |
| oracle (`A` / `A` / `B` / `B` / `AB`) | 0.992 | 0.991 | 0.881 | 0.988 | 0.991 |
| `G` | 0.575 | 0.458 | 0.161 | 0.266 | 0.137 |
| `MLP` | 0.948 | 0.937 | 0.527 | 0.437 | 0.432 |

Standard errors are 0.001–0.005 except on `t2a_cubic` (0.013–0.026) and
the T3 composite arms (0.011–0.016); see the analyzer output.

### Reading

1. **Metric learning works, decisively.**  One population of 1000
   neurons with up to three accepted metric updates reaches 0.98 against
   an oracle of 0.99 at `N = 4000`, and is above the
   tuned MLP at every `N` on both multi-index tasks (at `N = 1000`: 0.91
   vs 0.83 and 0.83 vs 0.65).  All three updates were accepted on all 20
   primary cells; final subspace alignment 0.97–0.98.  Summed over the
   whole gate, arm `A` used 0.06 h of wall time, `S-8000` 1.5 h, the MLP
   1.8 h.
2. **The acceptance rule does its job.**  On the isotropic hierarchical
   tasks every metric update was rejected, so `A` equals `S-1000` to the
   last digit, and NO-HARM passes 15/15: validation-based acceptance
   carried over to the test set everywhere.
3. **Stacking a prediction of `y` is real but insufficient.**  On
   `t2b_sin` it adds +0.27 over the best single layer and is well above
   the MLP at `N ≤ 4000` (0.675 vs 0.437); on `t2a_cubic` the gain
   (+0.03) is inside the noise.  Even where it works it saturates far
   below the oracle (0.77 at `N = 16000` against 0.99), while the MLP
   crosses over at larger `N` (0.95 at 16000).  The layer-1 belief
   correlates 0.88–0.89 with the hidden feature and later layers do not
   improve that (the final prediction correlates 0.72–0.78).  This is the
   hidden-variable limit predicted in spec §12: the reader is fine (the
   oracle belief gives 0.99), the forwarded variable is not.
4. **The unified rule never loses to its parts, and its gain on T3 is
   too small.**  On T3 it beats `A` and `B` but only ties an 8000-neuron
   single layer; the subspace is only partly found (alignment 0.74–0.79
   from a 0.40 baseline, minimum-direction alignment 0.14–0.19), and the
   stacking stage inherits limit 3.  `AB` vs `A+B` on T3 is +0.006
   (interval includes 0): the joint metric adds nothing measurable over
   metric-then-stack there.  On T1 the extra accuracy of `AB` over `A`
   (+0.007, +0.012) comes from further metric updates in layers 2–3
   (`A+B`, with two updates and none after layer 1, is below `A`), not
   from stacking.
5. **Closed-form leave-one-out is at least as good as nested 5-fold**
   everywhere (+0.00 to +0.06, all non-inferiority tests pass, several
   intervals exclude 0) at roughly a sixth to an eighth of the cost.
   Fold models see 80 % of the data, so their beliefs are noisier than
   the full-data leave-one-out belief; the theoretical leak through
   upstream labels does not show up as harm.
6. **Reported arms.**  `B-smooth` is worse than `B` on all five tasks
   (−0.02 to −0.11): drop.  Equal block energy is a sound default:
   `ρ = 16` is worse on four tasks and no better on the fifth, `ρ = 1/16` helps on one task (+0.06 on
   `t1a_poly`) and costs 0.16 on `t2b_sin`.  The gated-regression
   surrogate `G` is below the best single layer on all five tasks and
   below the 1000-neuron layer on three: parked.

### Consequences (proposed, pending discussion)

- Keep: the closed-form gradient-outer-product metric with validation
  acceptance, and leave-one-out as the cross-fit.
- Do not pursue further in this form: forwarding the prediction of `y`
  as the only hidden variable, `B-smooth`, the gated surrogate.
- Open: a hidden represented variable learned by sensitivity feedback
  (Idea E), and the metric rule on real data.

## G2 — metric learning on real data (2026-12-12)

- Spec: [`multilayer_real_data_spec.md`](multilayer_real_data_spec.md).
  Code: `benchmarks/ml_gate/real_data.py` at `e189ef0`.
- Result: `results/ml_gate/g2.json` (180 rows = 4 datasets × 5 seeds × 9
  arms, one `code_identity` `722816f2…`), log `results/ml_gate/g2.log`.
  Two workers × six threads on the host.
- Incident: the first launch stopped after 14 cells when the first
  housing cell failed
  (`OSError: Data not found and download_if_missing is False`) because
  the host and the CLI sandbox have different default scikit-learn cache
  directories.  The verified cache was copied to
  `../leenef/data/sklearn/` and the run resumed with
  `SCIKIT_LEARN_DATA` set; the 14 finished cells were skipped, not
  refitted.  The traceback in the log is from the first launch.
- Reproduce the tables and verdicts:
  `python -m benchmarks.ml_gate.analyze_real results/ml_gate/g2.json`.

### Registered verdict

**G2: NO-GO.**  PASS-2x passed on 0 of 4 datasets (3 needed).  Criteria
were not adjusted.

| Criterion | Dataset | Contrast | Δ [95 % paired CI] | Status |
|---|---|---|---|---|
| PASS-2x | MNIST | `A-4000` − `S-8000` | −0.04 pp [−0.15, +0.07] | INCONCLUSIVE |
| PASS-2x | Fashion-MNIST | `A-4000` − `S-8000` | −0.06 pp [−0.33, +0.20] | INCONCLUSIVE |
| PASS-2x | CIFAR-10 | `A-4000` − `S-8000` | −1.41 pp [−1.66, −1.16] | **FAIL** |
| PASS-2x | housing | `A-4000` − `S-8000` | −0.019 `R^2` [−0.139, +0.100] | INCONCLUSIVE |
| NO-HARM | images | `A-n` − `S-n`, `n` ≤ 4000 | +0.39 … +1.56 pp, all lower bounds > 0 | PASS (9/9) |
| NO-HARM | housing | `A-1000` − `S-1000` | +0.015 `R^2` [−0.021, +0.050] | INCONCLUSIVE |
| NO-HARM | housing | `A-2000`, `A-4000` − `S-n` | +0.062, +0.029 `R^2` | PASS (2/2) |

### Test score (mean of 5 seeds; accuracy in %, housing `R^2`)

| Arm | MNIST | Fashion-MNIST | CIFAR-10 | housing |
|---|---|---|---|---|
| `S-1000` | 94.47 | 84.76 | 45.99 | 0.760 |
| `S-2000` | 95.77 | 85.87 | 47.59 | 0.731 |
| `S-4000` | 96.62 | 87.14 | 49.43 | 0.704 |
| `S-8000` | 97.31 | 87.96 | 51.23 | 0.753 |
| `A-1000` | 95.34 | 85.58 | 46.99 | 0.775 |
| `A-2000` | 96.44 | 86.85 | 49.15 | 0.793 |
| `A-4000` | 97.27 | 87.90 | 49.82 | 0.734 |
| `A-8000` | 97.81 | 88.25 | 51.54 | 0.804 |
| `C-4000` | 97.54 | 86.80 | 46.70 | 0.735 |

Standard errors are 0.03–0.14 pp on the image datasets and 0.006–0.065
on housing; see the analyzer output.

Reported contrasts (not part of the verdict):

| Contrast | MNIST | Fashion-MNIST | CIFAR-10 | housing |
|---|---|---|---|---|
| `A-8000` − `S-8000` | +0.50 [+0.33, +0.67] | +0.28 [+0.04, +0.52] | +0.32 [−0.12, +0.75] | +0.051 [−0.013, +0.114] |
| `A-4000` − `C-4000` | −0.28 [−0.43, −0.12] | +1.10 [+0.84, +1.37] | +3.12 [+2.79, +3.44] | −0.001 [−0.117, +0.115] |

Mean wall-clock seconds per arm on (MNIST, Fashion-MNIST, CIFAR-10):
`S-8000` 182 / 175 / 191; `A-4000` 270 / 177 / 224.

### Reading

1. **Sanity.**  The `S-n` arms are in line with the single-layer panels
   (97.1 / 87.8 / 49.7 % at 5000 neurons, housing 0.767) given the
   different protocols; no bug signal.
2. **The metric update helps at every width on every image dataset, and
   is worth at most a doubling of the width.**  Matched-width gains are
   +0.3 to +1.6 pp with intervals excluding 0 in 11 of 12 image cells.
   `A-4000` ties `S-8000` on MNIST and Fashion-MNIST and reaches only
   about 1.16× width on CIFAR-10 (log-width interpolation between
   `S-4000` and `S-8000`).  It does not save wall-clock time either;
   what it saves is the size of the accumulated statistics (4×).
3. **The gain shrinks with width** on Fashion-MNIST and CIFAR-10 (+0.28
   and +0.32 pp at 8000).  The first update supplies at least half of
   the gain in 11 of 12 image cells (pre-refit test scores); later
   updates mostly sharpen the spectrum (effective rank 784 → about 300
   → about 60 on MNIST, 3072 → about 350 → about 50 on CIFAR-10) until
   validation rejects them.
4. **Contrast with G1.**  On the synthetic multi-index tasks the target
   depended on a few linear directions and the rule reached the oracle.
   Flattened images have no such low-dimensional linear subspace: a
   single global linear metric on pixel space is the wrong hypothesis
   class, so the rule finds a useful reweighting and then runs out of
   things to express.  The remaining gap is real.  Gradient-trained
   references under other protocols: tuned MLP 98.1 / 89.4 / 53.7 %;
   end-to-end trained 2000 + 2000 leenef network 98.6 % on MNIST and
   59.2 % on CIFAR-10 (5 seeds, panels C4 and C4.1 of
   `sl_clean_sweeps.md`), against 97.8 % and 51.5 % for `A-8000`.
5. **The task-free covariance metric is not a safe substitute.**
   `C-4000` beats `A-4000` and even `S-8000` on MNIST (the covariance
   removes the dead border pixels), but is 0.35 pp below `S-4000` on
   Fashion-MNIST and 2.7 pp below it on CIFAR-10, where `A-4000` is 1.1
   and 3.1 pp above it.  The task metric is the only one of the two that
   never hurt; the MNIST result also shows it is not the best
   Mahalanobis metric there.
6. **Housing is dominated by heavy-tailed rows.**  On seed 4 the final
   refit at width 4000 drops `S`, `A` and `C` together (0.73 → 0.48,
   0.78 → 0.48, 0.78 → 0.64; the three arms share hinge rows), and the
   `S-n` curve is not monotone in `n`.  Post hoc and not part of the
   verdict: on seeds 0–3 `A-4000` − `S-8000` is positive on every seed
   (+0.023 [+0.005, +0.042]).  Housing alone could not have changed the
   verdict.

### Consequences (proposed, pending discussion)

- The metric rule on flat inputs is a safe, cheap option worth up to
  about 2× width.  It is not the composition result and should not be
  presented as one.
- A global linear input metric does not close the gap to end-to-end
  training on flat inputs (CIFAR-10: 51.5 % against 59.2 % with half
  the neurons).  Whatever closes it has to come from a hidden layer
  that receives task information.  The C4 / C4.1 panels (greedy 95.4 /
  46.1 %, gradient target propagation 98.5 / 50.6 %, end-to-end 98.6 /
  59.2 % at 2000 + 2000) are the matched-budget yardstick for any
  analytic composition rule on real data.
- The `A` − `C` contrast is the transferable finding: where covariance
  directions are not the task's directions, the task metric is worth
  +1 to +3 pp over the covariance metric.  The convolutional pipeline's
  filters are the covariance choice at patch level (patch PCA), and its
  second stage failed for lack of a supervised signal (Idea C).
- Open: patch-level metric inside a pooled local hierarchy (Ideas A
  and C combined), the hidden represented variable (Idea E), recursion
  (Idea D).

## Idea F: quadratic identification (2026-12-19, off protocol)

Exploratory, not G3 or a change to any gate. At `4db5dfe`, run
`mkdir -p .research-runs && PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_quadratic/pilot.py --out .research-runs/quad-new.json`
with an unused output path. The adjacent `pilot.json` and `pilot.log`
retain 27 cells, gate source identity `722816f2…` plus the script SHA-256.
CPU float64, seeds 777–779; **medians** over seeds, not intervals.

Same G1 draws for cubic and sine. Cosine uses raw $h$, with an independent
normalization draw for all links. Fit the index on the first 75% of
training examples, then fit a separate `abs` reader on the remaining
25% using either the scalar alone (128 units) or $x$ and the scalar
(1000 units, equal block energy). Select ridge on noisy validation,
score on 10000 clean test examples. Fixed quadratic features span the
209 traceless coordinates; the experiment uses products directly, not
a timing or neuron-budget comparison of `square` versus `abs`.

Each entry is **absolute test correlation with $h$ / scalar-reader
test $R^2$**. Last column is test $R^2$ for the joint reader using
quadratic ridge on the odd links and the bottom eigenvector on cosine.
These are distinct mechanisms, not a fitted selector.

| Link | N | First moment | Quadratic ridge | Bottom eigenvector | Joint |
|---|---:|---:|---:|---:|---:|
| Cubic | 4000 | .853 / .441 | .925 / .551 | .144 / .006 | .524 |
| Cubic | 16000 | .961 / .706 | .982 / .757 | .136 / .018 | .789 |
| Sine | 4000 | .924 / .699 | .944 / .775 | .043 / .013 | .772 |
| Sine | 16000 | .977 / .894 | .984 / .921 | .031 / .037 | .932 |
| Cosine | 4000 | .019 / .010 | .042 / .010 | .833 / .393 | .400 |
| Cosine | 16000 | .052 / .016 | .052 / .017 | .966 / .823 | .860 |

At 4000, full-training-set controls in cubic / sine / cosine order:
`S-1000` .316 / .361 / .095, `B-loo` .428 / .692 / .103, direct
quadratic ridge .441 / .360 / −.017, degree-four kernel ridge .403 /
.339 / .040. The last is degree-limited: cubic needs degree six and
neither trigonometric link is polynomial. No claim of a sample advantage
over an unrestricted polynomial fit. At 16000 cosine, the top direction
gave .007 scalar-reader $R^2$, the bottom .793–.841, and the true index
.986 median. This is recovery up to sign, not mere prediction of $y$.

Stress cells at 4000 (bottom correlation / scalar $R^2$): unequal
paired eigenvalues .809 / .362; random signs instead of Gaussian
inputs .937 / .702; gap-canceling cosine mixture .094 / −.003 even
though the true-index reader reached .990. For signs, all diagonal
contrasts vanish: full coefficient alignment is capped at .974, .976,
.946 by seed. Use prediction correlation, not full alignment, across
input laws. The mixture cancels the anisotropic part of the population
weighted Gram; a finite sample gap alone is not evidence of recovery.
The index statistics are additive; fitting a reader on **its own**
examples is not an all-layer joint-versus-incremental identity.

## Idea F: additive tree reconstruction (2026-12-19, off protocol)

Design and assumptions: [Idea F](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer).
From a clean checkout at `4db5dfe` (the tree rows use the full commit
SHA, not the gate fingerprint), run
`PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_tree/pilot.py`
with stdout outside the checkout. `--check` instead runs an in-memory
population and smoke check. Adjacent `results.json` and `pilot.log`
retain 24 cells. CPU float64, seeds 777–779, nested training sizes,
4000 noisy validation and 32000 clean test examples. The topology and
informative probe coordinate are supplied, but no hidden labels or
transition coefficients enter the fits. Bilinear terms are evaluated
as products, algebraically equivalent to polarized squares.

**Median test $R^2$**. Tree: fixed trace ridge $10^{-5}$ on averaged
leaf systems and on each side of the transition systems. Crossed:
same fitted leaves, interleaved grouping and corresponding internal
contexts. Replay: standardize those same learned leaves and fit all
multi-affine products, including the constant, on the training data
again. Raw: all cross-root coordinate products or an equally wide
`abs` layer. Flat controls select ridge on validation.

| Leaves | N | Tree | Crossed | Replay | Raw products | Raw abs |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1000 | .6347 | −.3728 | .7005 | .3612 | .0337 |
| 4 | 4000 | .9100 | .3748 | .9637 | .4267 | .0865 |
| 4 | 16000 | .9840 | .4882 | .9877 | .4375 | .1025 |
| 4 | 64000 | .9971 | .5384 | .9981 | .4437 | .1171 |
| 8 | 1000 | .1981 | −6.6097 | .2171 | .0617 | −.0080 |
| 8 | 4000 | .5917 | −.1470 | .6383 | .1284 | .0117 |
| 8 | 16000 | .8474 | .3553 | .9128 | .1746 | .0351 |
| 8 | 64000 | .9553 | .4004 | .9726 | .1964 | .0448 |

- **Additivity through depth.** Summing three uneven shards and
  reconstructing from their moments, with no examples retained by
  the estimator, changed fitted parameters by at most $1.13\times10^{-13}$
  and predictions at any level by at most $2.19\times10^{-12}$ versus a
  joint reconstruction. This is the same estimator on the union, not
  equivalence to a joint nonlinear least-squares optimum.
- **Identification.** At eight leaves and 64000 examples, median
  within-level mean absolute correlations with true hidden states were
  .9965, .9948 and .9927. Correct grouping beat crossed in all 24
  cells. Replacing the context with independent noise gave negative
  $R^2$ throughout, as low as −2.19 million: near-singular moment
  inversions can be catastrophic. A useful probe is a substantial prior.
- **Storage, not a sample-efficiency win.** The tree stores 277 / 565
  dense scalars including the count. Matched raw controls (width 16 /
  23, 273 / 553 scalars) each lost in 23 of 24 cells. The larger raw
  controls in the table have widths 100 / 400; pairwise products omit
  the higher degrees. Replay beat the tree in 21 of 24 cells and on
  every median. Its dense readout alone uses 273 / 65793 scalars,
  excluding leaf learning, standardization and replay. These are
  moment counts, not peak memory or a lower bound on flat methods.
- **Post hoc failure diagnosis.** At eight leaves, seed 779 fell
  from .209 at 4000 to .099 at 16000 before reaching .955 at 64000.
  Reconstructing the unchanged fit at 16000, one training label
  contributed 39.4% of $\sum y^2$. Test correlation was still .898,
  but the prediction/target standard deviation ratio was 1.740.
  With correlation $r$ and ratio $s$, the loss $1-R^2$ splits into
  $1-r^2$, $(s-r)^2$ and squared mean error divided by target variance.
  The three contributions
  were .193, .708 and .0004. This locates the error mostly in scale;
  it does not establish which sample caused it. No recalibration was
  fitted. Seed 777 also gave −2.693 at 1000; medians hide instability.

## Idea F: scale and learned context directions (2026-12-19, off protocol)

Paired follow-up, **not independent confirmation**. At `b4bfb67` run
`mkdir -p .research-runs && PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_tree/bank.py --out .research-runs/bank-new.json`
with a new output path, or use `--check` instead of `--out` for the
population fixtures and seed-999 smoke cells. Adjacent `bank.json` and
`bank.log` retain 24 cells (gate identity `722816f2…` and both script
hashes). All split hashes and original raw scores, including nuisance,
match the previous pilot exactly.

[Derivation](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer).
The bank collects all cross-root second-degree and two-against-one
third-degree input products weighted by the final label. A leading
singular pair of the former chooses context directions after accumulation.
The tree uses centered unit states, a product root and known independent
isotropic leaf inputs. It still knows the blocks and tree, and needs
linear signal along each path. The fixed arm changes only the probe
choice in this reconstruction, not the other assumptions.

**Median clean test $R^2$ over seeds 777–779.** RMS matches predicted
output RMS under the input law to noisy training-label RMS. Original,
fixed and rotated fixed columns use RMS. Rotation means a separate
orthogonal basis change per leaf, applied consistently to train and
test. Flat reads the same moment bank as polynomial coefficients.
Replay fits all products on the **bank's** learned leaves with a second
pass, so it differs from replay in the previous table.

| Leaves | N | Original + RMS | Fixed + RMS | Rotated fixed + RMS | Learned raw | Learned + RMS | Flat | Replay |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1000 | .720 | .716 | −.222 | .667 | .735 | −.386 | .725 |
| 4 | 4000 | .946 | .952 | .016 | .954 | .956 | .570 | .969 |
| 4 | 16000 | .985 | .986 | .049 | .990 | .990 | .812 | .992 |
| 4 | 64000 | .997 | .997 | .660 | .998 | .998 | .865 | .998 |
| 8 | 1000 | .357 | .337 | −.476 | −.126 | .259 | −6.093 | .243 |
| 8 | 4000 | .634 | .609 | .006 | .518 | .609 | −1.264 | .491 |
| 8 | 16000 | .877 | .899 | .364 | .895 | .907 | .019 | .921 |
| 8 | 64000 | .963 | .967 | .858 | .968 | .970 | .375 | .973 |

- **Scale is a separate problem.** Multiplying only the original root
  output improved 23/24 cells. For seed 779 at eight leaves and 16000,
  the fitted RMS was 1.730, training-label RMS 1.262 and factor .729:
  $R^2$ went from .099 to .670 without changing correlation (.898).
  The outlier still affects the scale estimate. Nuisance remained
  negative throughout (−1.378 to −.459); a bounded score after scaling
  does not mean the state became observable. RMS improved the learned
  bank in 21/24 cells, not uniformly.
- **Basis independence, not a second dataset.** Rotating the inputs
  changed learned root predictions by at most $6.12\times10^{-13}$,
  as required by the algebra. The original privileged direction can
  be competitive, especially at small N, but is fragile to this change.
  Summing three shards instead of a joint pass changed learned raw
  predictions across levels by at most $4.16\times10^{-13}$.
- **Reconstruction matters.** At eight leaves the flat population
  projection explains only $128/243$ of the variance; the tree uses
  the same moments to infer higher-order terms. Both raw and RMS
  learned trees beat that empirical flat reader in every cell. This
  does not bound other nonlinear estimators of the same statistics.
- **Cost and limits.** Removing the favored direction raises storage
  from 277 / 565 to 602 / 6402 scalars including the label square sum.
  The bank grows cubically in leaf count. Matched raw controls (width
  24 / 79) lost to the RMS bank throughout. Replay won 19/24 paired
  comparisons against it, including every cell at 16000 and 64000.
  Its dense readout alone uses 273 / 65793 scalars. No established
  sample-efficiency advantage, topology recovery or real-data result.

## Idea F: blind wiring on eight blocks (2026-12-19, off protocol)

At `4e56b1c`, run
`mkdir -p .research-runs && PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_tree/wiring.py --out .research-runs/wiring-new.json`
with an unused output path, or use `--check` instead of `--out` for
population and smoke cases. Adjacent `wiring.json` and `wiring.log`
contain 132 cells, gate identity `722816f2…` plus three script hashes.
The 12 symmetric replications on seeds 777–779 reproduce the prior
known-tree bank's RMS scores within $3.4\times10^{-16}$. They are
excluded below.

**Ten fresh seeds 780–789**, not a registered gate. Within seed the
three tasks share inputs, leaf directions, training noise and an
independent shuffle of the eight five-coordinate blocks. Sizes are
nested, not independent trials. No validation or test labels enter
discovery. Each fit sees the blocks, balanced shape and product-root
assumption but neither the root split nor the sibling assignments.
See [the wiring derivation](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer).
Root selection and both pairings use the same 7702 sums as the fit,
versus 6402 with known wiring. The diagnostic also recomputes the
known-tree bank directly to check indexing, not as a fitting step.

**Counts out of ten.** Root: correct unordered split (chance 1/35).
Pairs and magnitude: both halves correct **given the true root**
(chance 1/9), by the common-ratio residual or by the sum of absolute
within-pair interactions. Exact: all connections correct without the
root supplied (chance 1/315). Ties within $10^{-12}$ do not earn
credit. Last three columns: median clean test $R^2$ on 32000 examples
with root RMS matching, for the blind fit, supplied true tree and
deliberately different pairings in both true halves.

| Task | N | Root | Pairs | Magnitude | Exact | Blind | Supplied | Regrouped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Symmetric | 1000 | 8 | 2 | 6 | 2 | .011 | .061 | .035 |
| Symmetric | 4000 | 10 | 5 | 9 | 5 | .670 | .677 | .657 |
| Symmetric | 16000 | 10 | 10 | 10 | 10 | .886 | .886 | .840 |
| Symmetric | 64000 | 10 | 10 | 10 | 10 | .971 | .971 | .908 |
| Asymmetric | 1000 | 8 | 5 | 0 | 4 | .067 | .067 | −.022 |
| Asymmetric | 4000 | 10 | 8 | 0 | 8 | .690 | .727 | .521 |
| Asymmetric | 16000 | 10 | 10 | 0 | 10 | .909 | .909 | .638 |
| Asymmetric | 64000 | 10 | 10 | 0 | 10 | .983 | .983 | .770 |
| Exchangeable | 1000 | 5 | — | — | — | −.516 | −.515 | −.533 |
| Exchangeable | 4000 | 9 | — | — | — | .227 | .241 | .251 |
| Exchangeable | 16000 | 10 | — | — | — | .692 | .706 | .693 |
| Exchangeable | 64000 | 10 | — | — | — | .906 | .908 | .909 |

- **Identifiable tasks.** The blind fit recovered the exact tree on
  every fresh seed at both larger sizes. Whenever exact, its score
  matched the supplied fit within $2.8\times10^{-15}$. At 4000, among
  incorrectly wired fits the median paired loss against supplied
  wiring was .002 on symmetric (five seeds) and .168 on asymmetric
  (two seeds). The magnitude shortcut was better at small N on the
  symmetric task but failed on the asymmetric task even at 64000.
- **Identifiability is not prediction.** The exchangeable control
  has no true sibling grouping. All three choices tie in population,
  yet none tied numerically on the fresh samples. At 64000 their
  selection counts given the root were 6, 5 and 9 across 20 halves.
  The median residual margin between first and second fell from .00298
  at 1000 to .00011 at 64000. A unique empirical choice is not proof
  of physical wiring.
- **Scale and tails remain problems.** At 4000, symmetric seed 787
  scored −3.739 blind and −3.737 even with the tree supplied. One
  example contributed 77.3% of training label energy. At 16000 the
  wiring was exact but the score still only .349. No seeds excluded.
- **Additivity includes discovery.** Three uneven shards gave the same
  discrete decisions throughout; RMS predictions differed from joint
  fitting by at most $6.22\times10^{-13}$ across all arms. Near ties,
  floating-point perturbations could still change a discrete choice.
  Searching 35 root cuts here is not a scalable general tree learner.

## Idea F: discovering shape and depth (2026-12-19, off protocol)

At `64b090b` run
`mkdir -p .research-runs && PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_tree/shape.py --out .research-runs/shape-new.json`
with a new output path, or use `--check` instead of `--out` for
population fixtures and a seed-999 smoke run. Adjacent `shape.json`
and `shape.log` contain 280 cells (gate identity `722816f2…`, four
script hashes). [Population argument](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer).

**No supplied depth, balance or root partition.** The two extreme
eigenvectors of the pair matrix identify the sides of the product
root. Within each side, merge clusters with the closest external
interaction profiles. The learner does not enumerate cuts or trees.
It still knows the eight leaf blocks, independent isotropic input law,
binary model family and product root. Same 7702 accumulated scalars as
the balanced wiring pilot. A chain here is a nested feedforward tree,
not a fitted recurrent network with shared transitions.

**Fresh panel.** Seeds 790–809. For each seed, randomly prioritize
the seven gaps between leaves, recursively splitting at the highest
priority gap (*irregular*), or append one leaf at a time (*chain*,
`comb` in the data). Shuffle blocks after generating the target.
Irregular draws gave 13 distinct unlabeled shapes: 12 trees of height
4, five of height 5 and three of height 6. The chain has height 7
and a 7:1 root split. Height counts edges. Both tasks use equal-weight
non-root links and share inputs, noise and shuffle within seed. Sizes
are nested prefixes, not independent trials. Training noise SD .1;
no validation selection; 32000 clean test examples per task and seed.

Counts out of 20. Shape ignores leaf identities and left/right order;
exact requires the correct groups of **named** leaves throughout.
Subtrees: mean fraction of the six nontrivial non-root leaf groups
recovered. Last three columns: median test $R^2$ with inferred tree,
supplied true tree and a fixed balanced tree pairing adjacent shuffled
blocks. The fixed control changes both wiring and shape.

| Task | N | Root | Shape | Exact | Subtrees | Inferred | Supplied | Fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Irregular | 4000 | 16 | 9 | 3 | 65.0% | .679 | .704 | −.138 |
| Irregular | 16000 | 20 | 16 | 13 | 92.5% | .895 | .903 | .067 |
| Irregular | 64000 | 20 | 20 | 19 | 99.2% | .974 | .975 | .145 |
| Irregular | 256000 | 20 | 20 | 20 | 100.0% | .995 | .995 | .151 |
| Chain | 4000 | 2 | 0 | 0 | 5.8% | .694 | .714 | .030 |
| Chain | 16000 | 12 | 7 | 1 | 40.0% | .859 | .872 | .021 |
| Chain | 64000 | 20 | 18 | 8 | 87.5% | .963 | .963 | .141 |
| Chain | 256000 | 20 | 20 | 19 | 99.2% | .990 | .990 | .220 |

- **Structure is harder than prediction.** At 64000 the chain fits
  missed 15 of 120 subtrees: 11 deepest pairs and four triples, no
  larger groups. Among the 12 incorrectly wired fits, median paired
  loss versus supplied wiring was only .00075. At 256000 the single
  remaining error (seed 806) joined leaves 1 and 2 instead of 0 and 1
  in the original numbering. All larger groups were correct. The
  deepest pair has population linear moment norm $(1/\sqrt3)^6=1/27$
  per leaf, consistent with weak visibility; this is not a measured
  sample-complexity law.
- **Controls.** Supplying just the root gave exact counts 4/13/19/20
  for irregular trees and 0/1/8/19 for chains in increasing N order.
  Unweighted clustering with unchanged reconstruction gave 6/15/19/20
  and 0/1/4/14. Weighting helped the deep chain at larger N but was
  not uniformly better.
- **Paired prior tasks.** All 120 cells on seeds 780–789 matched the
  prior input and target hashes; supplied-tree scores agreed within
  $1.4\times10^{-14}$. At 1000/4000/16000/64000 exact counts out of
  ten were 0/3/9/10 symmetric and 0/7/10/10 asymmetric. The balanced
  search had 2/5/10/10 and 4/8/10/10: removing shape information cost
  some recoveries. Exchangeable root counts were 2/8/10/10. No
  within-side shape credit: different shapes can represent exactly
  the same population function.
- **Additivity.** Three uneven shards gave the same decisions as
  joint accumulation in all 280 cells. Maximum prediction difference
  across arms was $6.76\times10^{-13}$. This is equivalence of this
  moment estimator, not joint nonlinear ridge optimality. Discrete
  decisions near ties need not be numerically stable in general.

## Idea F: one merge from two label moments (2026-12-19, off protocol)

At `f3ff136`, run
`mkdir -p .research-runs && PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_tree/uniform.py --out .research-runs/uniform-new.json`
with an unused output path. `--check` instead checks conditional means
at every node by sign cubature, associative regrouping, a product-root
counterexample and seed-999 smoke cells. Adjacent `uniform.json` and
`uniform.log` retain 400 cells (gate identity `722816f2…` plus five
script hashes). [Derivation and assumptions](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer).

**Protocol.** Eight shuffled independent isotropic five-coordinate
blocks. Accumulate count, 40 label-weighted coordinates and 700
label-weighted products across distinct blocks. The primary estimator
uses these 741 scalars for topology, leaf decoders and all seven merges.
There is no spectral cut, final solve or calibration. Three uneven
shards gave the same trees throughout and maximum raw prediction
difference $1.28\times10^{-11}$ or less versus joint fitting.

- Seeds 790–809 reuse the shape panel's inputs, noise, shuffle and
  targets' **trees**, but the root now uses the same equal-weight
  sum-plus-product as other nodes. Labels changed. This is **not** a
  cost or accuracy comparison on the previous product-root problem.
- Fresh seeds 810–829: irregular trees, independent random signs and
  magnitudes uniform on [0.7, 1.3] normalized to unit length per
  coefficient triple, then global output multiplier −1.7. Two
  paired controls replace only the root magnitudes by
  $(0.1,0.1,\sqrt{0.98})$ or $(0,0,1)$, keeping signs. The learner
  never sees the multiplier, coefficients or teacher architecture.
- Training noise SD .1, nested prefixes, no validation selection,
  32000 clean test examples. Each table entry is a median over 20
  seeds, except recovery counts. **Exact** requires every labeled
  subtree. **Full** is the uncalibrated inferred model; **given**
  supplies the tree only. **Truncated** removes terms above degree
  two from the same inferred polynomial, retaining its directions,
  topology and pooling. **Direct** reads the moment bank as linear
  and quadratic coefficients. **RMS** rescales Full using one extra
  training-label square sum; it is not the two-moment result.

| Task | N | Exact | Full R² | Given | Truncated | Direct | RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Irregular | 4000 | 6 | .859 | .869 | .609 | .426 | .870 |
| Irregular | 16000 | 17 | .963 | .966 | .639 | .592 | .965 |
| Irregular | 64000 | 20 | .990 | .990 | .645 | .631 | .991 |
| Irregular | 256000 | 20 | .998 | .998 | .647 | .643 | .998 |
| Chain | 4000 | 0 | .819 | .815 | .707 | .559 | .820 |
| Chain | 16000 | 0 | .913 | .914 | .736 | .692 | .912 |
| Chain | 64000 | 2 | .965 | .969 | .748 | .737 | .965 |
| Chain | 256000 | 17 | .993 | .993 | .750 | .748 | .993 |
| Signed | 4000 | 9 | .866 | .880 | .605 | .418 | .862 |
| Signed | 16000 | 12 | .962 | .963 | .633 | .593 | .963 |
| Signed | 64000 | 17 | .992 | .992 | .647 | .635 | .992 |
| Signed | 256000 | 18 | .998 | .998 | .649 | .646 | .998 |
| Weak | 4000 | 0 | −.094 | .047 | .092 | .087 | −.324 |
| Weak | 16000 | 0 | .085 | .304 | .199 | .274 | −.040 |
| Weak | 64000 | 3 | .627 | .695 | .294 | .314 | .608 |
| Weak | 256000 | 5 | .822 | .914 | .320 | .324 | .818 |
| Product | 4000 | — | −.047 | −.023 | −.013 | .072 | −.897 |
| Product | 16000 | — | −.122 | −.005 | .013 | .263 | −.919 |
| Product | 64000 | — | −.266 | −.001 | .017 | .304 | −.989 |
| Product | 256000 | — | −.182 | −.0001 | .009 | .314 | −1.019 |

**Attribution.** In the signed panel at 256000 the full model beat its
own truncation on all 20 seeds (median paired gain .349). Unpooled
rank-one quadratic prediction also scored .649, and a forced balanced
tree in shuffled order scored .505. The median population projection
ceiling through degree two is .641 for these teachers. As an independent
post hoc check, expand the fitted and true functions in products of
unit leaf projections. Distinct subsets are orthogonal; matching subsets
have overlap equal to the product of their leaf cosines. Integrating
the archived fits this way gives median population R² .998, .993 and
.998 at 256000 for irregular, chain and signed. The higher-degree
terms come from the assumed compositional structure, not from measuring
arbitrary high-order correlations.

**Limits.** All 20 signed shapes, but only 18 labeled trees, were
correct at 256000. On the chain, .965 at 64000 coexisted with only
2/20 exact trees. For weak roots, 12/20 scores were negative at
4000 and none at 256000. For pure products the first moments are
zero in population. The same two moments can describe different
functions, so no structure credit is assigned. Finite-sample noise
still produces nonzero denominators: 76/80 raw scores were negative,
the worst −8316.9 (seed 821, 256000). Rescaling that model gave −1.113,
not recovery. A direct quadratic predictor retains some information
there. This failure rules out treating the two-moment rule as a safe
replacement for context probes when marginal signals vanish.

## Idea F: from individual coordinates (2026-12-19, off protocol)

At `3ac9728`, run
`mkdir -p .research-runs && PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_tree/coordinates.py --out .research-runs/coordinates-new.json`
with an unused path. `--check` runs exact sign cubature on interleaved
groups with a null and a singleton, zero-moment rejections and three
smoke cells. Adjacent `coordinates.json` and `coordinates.log` retain
240 cells (gate identity `722816f2…` and six script hashes).
[Population argument and variance recursion](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer).

**Protocol.** Shuffle all 40 independent standard normal coordinates.
The learner gets no grouping, support, number of groups, widths, wiring
or depth. It uses count, 40 first and 780 distinct-coordinate pair
sums weighted by the label. The raw predictor uses every fitted merge,
including those inside linear groups. No empirical first moment was
exactly zero, so all 40 coordinates participated throughout. Three
uneven shards reproduced every tree and diagnostic partition; maximum
absolute raw prediction discrepancy $7.28\times10^{-11}$.

- Chain 790–809 and signed 810–829 have the preceding uniform panel's
  inputs in a different order and identical labels. Each of eight
  groups has one null coordinate, a loading .8 and three potentially
  weak loadings. All 160 supplied-block control scores agreed with the
  preceding inferred scores within $2.3\times10^{-16}$.
- Fresh signed 830–849 use widths 2, 3, 4, 5, 5, 6, 7, 8 and independent
  fair signs divided by the square root of group width. All coordinates
  matter. These are different teachers, not a paired ablation of nulls.
  Training noise SD .1, nested prefixes, 32000 clean test examples, no
  validation selection throughout.

**Prediction.** Median test R² over 20 seeds. Negative counts are for
the raw model. Truncated keeps that model's polynomial through degree
two. Direct reads off first and pair coefficients. Supplied fits wiring
from the same bank with the correct blocks; it also imposes zero
within-block interactions, so the gap is not purely a wiring effect.

| Task | N | Raw | Negative | Truncated | Direct | Supplied |
|---|---:|---:|---:|---:|---:|---:|
| Chain | 4000 | −22.093 | 18 | .673 | .535 | .819 |
| Chain | 16000 | .124 | 10 | .729 | .687 | .913 |
| Chain | 64000 | .865 | 2 | .746 | .735 | .965 |
| Chain | 256000 | .970 | 0 | .750 | .747 | .993 |
| Signed | 4000 | .107 | 9 | .572 | .391 | .866 |
| Signed | 16000 | .801 | 1 | .627 | .588 | .962 |
| Signed | 64000 | .955 | 0 | .645 | .633 | .992 |
| Signed | 256000 | .990 | 0 | .649 | .646 | .998 |
| Full support | 4000 | .466 | 7 | .584 | .390 | .872 |
| Full support | 16000 | .905 | 0 | .658 | .611 | .968 |
| Full support | 64000 | .974 | 0 | .668 | .655 | .992 |
| Full support | 256000 | .995 | 0 | .669 | .666 | .998 |

**Structure.** Restrict to the true nonzero support for scoring only.
Group and internal columns count recovered subtrees out of 160 linear
groups and 120 proper nonlinear subtrees. All counts seeds containing
all 14 required subtrees, ignoring order inside sums. This is not the
same as *identifying which* subtrees are linear. Cut counts exact
partitions from the maximal-weak-subtree heuristic; F1 is median
pairwise co-membership F1. Neither the cut nor F1 enters prediction.

| Task | N | Group | Internal | All /20 | Cut /20 | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Chain | 64000 | 29 | 11 | 0 | 0 | .460 |
| Chain | 256000 | 63 | 41 | 0 | 0 | .701 |
| Signed | 64000 | 60 | 19 | 1 | 0 | .675 |
| Signed | 256000 | 98 | 48 | 3 | 0 | .759 |
| Full support | 64000 | 146 | 110 | 11 | 4 | .901 |
| Full support | 256000 | 157 | 118 | 18 | 10 | .978 |

At 256000 the ten incorrect full-support cuts all split groups; none
mixed different groups. All 60 raw models beat their own truncations.
The chain shows why accuracy alone cannot establish architecture
recovery. The population result concerns disjoint supports in the
observed basis, not rotated subspaces or dependent neural activities.

**Post hoc failure analysis.** The worst test R² was −81219.5 (chain
807, 4000). Even with no null coordinates, seed 832 at 4000 scored
−4357.1. On that fit, one merge's squared quadratic strength .0164
was multiplied by child variance-to-linear-variance ratios of about
216235 and 2.01, adding 7122 units of variance. Relative to teacher
variance, the degree-two prediction variance was .526 and the full
variance 6132. This failure is not just a rare test draw.

To integrate the saved fits under the input law, propagate variance
as in the memo. For the cross-moment with the teacher, keep one
coefficient per subset of the eight unit teacher projections. Initialize
coordinate $i$ with $\hat m_i e_{gi}$ on singleton $g$. Add child
coefficients and, for the interaction, convolve over disjoint subsets
with multiplier $\hat r$. Disjointness follows by expanding each
linear projection over its coordinates; the two fitted branches use
disjoint variables. Dot the result with the teacher's multilinear
coefficients to get $\mathbb E[\hat y y]$. Median population R² at
256000 was .965, .990 and .995 for chain, signed and full support.
For a separate error decomposition, set null inputs to zero and
repeat the variance recursion. The variance difference is entirely
error, by orthogonality. On the remaining coordinates, propagate
squared coefficients by subset with multiplier $\hat r^2$ and discard
overlapping group subsets. The lost variance is error from products
using a true linear group more than once. At 4000, null-containing
terms accounted for a median 89% of chain population squared error;
on full support, repeated-group terms accounted for a median 59%.
These diagnostics use teacher information, not available to the fit.

## Idea F: evidence and variance in scalar trees (2026-12-19, off protocol)

At `a77eea6`, run
`mkdir -p .research-runs && PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_tree/variance.py --out .research-runs/variance-new.json`
with an unused path. `--check` covers sign cubature for all arms,
binding, slack and infeasible budgets, signed rescaling, the archived
seed-832 failure and smoke cells. Adjacent `variance.json` and
`variance.log` retain 560 cells (gate identity `722816f2…`, seven
source hashes). [Derivation and alternatives](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer).

**Protocol.** Fix the 40-coordinate tree, linear terms and original
merge estimates from the previous pilot. There is no new search for
wiring. Raw uses all 39 interactions. Cut independently zeros products
below or at the previous group diagnostic threshold; it does not
require the subtree to be linear. These fits use 821 additive scalars.
With one more sum, set $B=\sum y^2/n$. Output only scales down the
final output when its predicted variance exceeds $B$. Budget instead
multiplies every interaction ratio by the largest common $t\le1$ for
which the root variance is at most $B$ (60 bisections if binding).
Combined applies Cut then Budget. The linear-only fallback was never
needed. Given supplies only the true blocks, as before.

Replay covers the 240 cells motivating the change. The raw, two
degree-two and supplied-block test scores matched the archive exactly.
Fresh seeds 850–869 share inputs, permutation and noise across the
three preceding families and a fourth control replacing only the signed
teacher's root by a pure product. Each seed uses nested training sizes,
noise SD .1 and 32000 clean test examples. These are paired comparisons,
not independent replications across tasks or sizes. No validation
selection. Report **population R²** by integrating each saved fit over
the known independent input law (preceding section), with teacher
information only for scoring. This avoids making a rare test draw the
arbiter of the high-degree tails. Test is the finite-test R² of Combined.

**Fresh observable tasks.** Medians over 20 seeds. The final column is
the median combined contraction factor *after* the cut. A rounded 1.000
does not imply that no individual fit was contracted.

| Task | N | Raw | Output | Budget | Cut | Combined | Given | Test | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chain | 4000 | −21.795 | −.647 | .462 | .544 | .658 | .792 | .659 | .908 |
| Chain | 16000 | .516 | .607 | .743 | .825 | .838 | .911 | .832 | .994 |
| Chain | 64000 | .829 | .838 | .869 | .928 | .929 | .973 | .924 | 1.000 |
| Chain | 256000 | .967 | .967 | .969 | .982 | .982 | .992 | .979 | 1.000 |
| Signed | 4000 | −.660 | .126 | .510 | .595 | .679 | .847 | .675 | .953 |
| Signed | 16000 | .779 | .793 | .833 | .865 | .886 | .960 | .889 | .997 |
| Signed | 64000 | .955 | .956 | .957 | .974 | .974 | .990 | .973 | 1.000 |
| Signed | 256000 | .990 | .990 | .990 | .995 | .995 | .997 | .995 | 1.000 |
| Full support | 4000 | .420 | .445 | .560 | .597 | .633 | .853 | .639 | 1.000 |
| Full support | 16000 | .873 | .873 | .874 | .905 | .905 | .961 | .906 | 1.000 |
| Full support | 64000 | .974 | .975 | .975 | .985 | .986 | .989 | .987 | 1.000 |
| Full support | 256000 | .995 | .995 | .995 | .997 | .997 | .997 | .997 | 1.000 |

**Attribution.** Of 240 fresh observable cells, raw had 39 negative
population scores, Output 29, Cut seven, Budget and Combined none.
When the raw budget bound was active, Budget beat Output in 187/188
cells at equal variance: preserving low orders improved target
covariance. Combined beat Budget in 238/240. Adding the bound to Cut
helped in 114 of the 115 cases where it changed the fit. Combined
beat raw on 239/240 population scores and 237/240 test scores. The
population exception (full support 862, 16000) went from .86346 to
.85920 with $t=1$: the cut can discard useful information.

**Did useful higher orders survive?** Compare Combined to the
teacher's population projection ceiling through degree two, not just
to an estimated quadratic. The ceiling is the stored
`population_degree2_projection_fraction` for each teacher. Combined
exceeded it in only 24/60 fresh observable cells at 4000 (2 chain,
11 signed, 11 full support), but all 180/180 at 16000 and above.
The smallest margin in those 180 was .0397. As a post hoc matched
check, expand the combined prediction through degree two: keep each
$\hat m_i$ and give pair $i,j$ coefficient
$t\,\hat m_i\hat m_j\hat r_{\mathrm{LCA}(i,j)}$ for retained merges,
zero otherwise. The population score is twice the coefficient dot
product with the teacher minus the fitted squared norm, divided by
teacher variance. Combined beat its own truncation on 37/60 at
4000; the chain median paired difference was **−.023**. At 16000
the median differences were +.105, +.258 and +.266 respectively.
These contrasts address polynomial degree, not advantage over
arbitrary shallow nonlinear learners.

**Failures and limits.** On replay, negative population scores fell
from 49/240 to 1/240. Full-support seed 832 at 4000 improved from
−6131.05 to −.086, still below zero. Two replay test scores remained
negative. For fresh pure products, Combined was negative on **80/80**
population scores, with medians −.792, −.920, −.961 and −.974 as
size increased. At 256000, direct degree-two decoding scored .247.
The guard can give an uninformative prediction nearly the entire label
energy. It cannot manufacture observability. The bound depends on the
input law and does not control individual predictions.

**Additivity.** Three uneven shards reproduced every tree and evidence
mask. Maximum Combined prediction difference was below
$6.54\times10^{-13}$. One joint-versus-sharded comparison failed the
recorded tolerance: **raw** pure product 851 at 256000, maximum absolute
difference .00616. The combined prediction there agreed within
$1.55\times10^{-13}$. No cells were excluded.

## Idea F: independent replicate agreement (2026-12-19, off protocol)

At `56860a2`, run
`mkdir -p .research-runs && PYTHONPATH="$PWD/src:$PWD" python -u results/ml_gate/pilots/2026-12-19_tree/confidence.py --out .research-runs/confidence-new.json`
with an unused path. `--check` exercises sign cubature of raw and
capped increment Grams, independence at fixed topology, signed
rescaling, control teachers, reference fits and shard merging.
Adjacent `confidence.json` and `confidence.log` retain 400 cells
(gate identity `722816f2…` and eight script hashes).
[Derivation and caveats](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer).

**Protocol.** Seeds 870–889, shared inputs, shuffle and noise across
the prior four families and a paired linear control (set all signed
teacher product coefficients to zero and renormalize the two linear
coefficients at each node). Nested sizes, training noise SD .1,
32000 clean test examples. Five additive banks of 822 scalars each
instead of one. Even original example IDs propose the tree; each odd
residue modulo eight gives an independent replicate on that fixed
tree. Preserve IDs across shards. Refit the coefficients on all
examples. No validation selection. All shard decisions matched;
largest prediction difference below $2.37\times10^{-12}$.

**Arms.** Pooled is the previous combined estimator, including discovery
on all examples. All remaining columns use the **same half-sample
topology**, pooled coefficients and final variance budget. Base has
no other filtering. Cut uses the preceding hard evidence threshold.
Q and Full instead weight each interaction by agreement across the
four replicates, measured on the quadratic or full recursive increment
respectively. Both still **predict with the full tree**. Cut+Q and
Cut+Full apply both filters before the budget. The archive also
contains direct quadratic decoding.

**Observable nonlinear tasks.** Median exact population R² over 20
seeds. Scores on reused seeds and prefixes are not independent trials.

| Task | N | Pooled | Base | Cut | Q | Full | Cut+Q | Cut+Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chain | 4000 | .6319 | .5649 | .7140 | .7487 | .6527 | .7518 | .6539 |
| Chain | 16000 | .8266 | .8193 | .8406 | .8601 | .7978 | .8613 | .7955 |
| Chain | 64000 | .9404 | .9143 | .9321 | .9307 | .9036 | .9308 | .9034 |
| Chain | 256000 | .9847 | .9706 | .9759 | .9741 | .9665 | .9743 | .9666 |
| Signed | 4000 | .7097 | .5848 | .6670 | .6724 | .5847 | .6741 | .5863 |
| Signed | 16000 | .9188 | .8664 | .9016 | .8956 | .8519 | .8966 | .8520 |
| Signed | 64000 | .9810 | .9720 | .9773 | .9774 | .9727 | .9780 | .9736 |
| Signed | 256000 | .9958 | .9930 | .9961 | .9959 | .9952 | .9961 | .9954 |
| Full support | 4000 | .7167 | .6021 | .6453 | .6486 | .5946 | .6464 | .5935 |
| Full support | 16000 | .9435 | .8639 | .8813 | .8942 | .8760 | .8973 | .8789 |
| Full support | 64000 | .9897 | .9722 | .9806 | .9766 | .9709 | .9783 | .9731 |
| Full support | 256000 | .9976 | .9958 | .9975 | .9971 | .9968 | .9977 | .9975 |

**Decision.** Keep the single-bank baseline. Q beat Base in 221/240
and Full in 229/240 (also 229/240 on clean test R²), but beat Cut on
the same tree in only 110/240 and Pooled in 85/240. Cut+Q beat Pooled
in 102/240. On chains at 4000 Q beat Pooled in 17/20, yet this is
not evidence for replacing the general rule at five times the
storage. Q exceeded the population degree-two ceiling in 26/60 at
4000 and 180/180 at larger sizes. Q and Full had no negative scores
on these 240 population comparisons.

**Where the difference arose.** The measurement norm cap bound on
0/37440 quadratic and 182/37440 full replicate increments. The final
budget contracted Q in 12 cells and Full in one, never either at 4000
or 16000. As a post hoc check, reconstitute proposal ratios from the
archive, multiply by the respective weights without the budget and
integrate as in the previous section. Q still beats Full in 227/240.
For each final fit subtract linear and pair power from total prediction
variance to isolate degree three and above. Full had less such power
in **all 240** cases. At 16000, median higher-order power divided by
teacher variance was .072 for Full versus .166 for Q. The median
paired R² advantage of Q was .0089 through degree two and .0327 in
the higher orders (subtract the matched truncation's score). These
observations are consistent with repeated attenuation down a path;
they do not separate that explanation from the bias of small-fold fits.

**Negative controls.** On linear teachers, Q still assigned positive
weights to 14.6 of 39 interactions on average at 256000, including
1.9 above .9. Its median population R² was .9998, but the weights
do not identify true products. The linear variance alone exceeded the
budget in 35/80 linear cells, invoking the scaled linear fallback.
On pure products at 256000, median population R² was −.9641 for
Pooled, −.5366 for Q, −.0001 for Full and .2660 for direct quadratic
decoding. Full's worst pure-product score was −.992. Suppressing an
unreliable prediction toward zero is neither a reliable abstention
rule nor evidence of recovering a hidden product.

## Idea F: rotated-axis algebra (2026-12-19, no sweep)

See [the population derivation and exact examples](multilayer_rotated_axes.md).
For the dense three-axis example, start only with the displayed rational
$m,H$. Form the adjugate polynomial, isolate its real roots, normalize
each candidate axis and diagonalize the complementary compression.
The two reconstructed second moments differed from the input by less
than $8\times10^{-15}$ in Frobenius norm. Using exact clean label
energy 219 selected the generating axes up to sign and permutation.
Maximum absolute prediction discrepancy on $\{-1,0,1,2\}^3$ was
below $5\times10^{-14}$. These are deterministic algebra checks,
not sampled training or test results.

For the reflection pair, direct Gaussian integration of the expanded
polynomials gives squared distance $1093680/1331$ (odd moments zero,
even moment of order $2j$ equal to $(2j-1)!!$). The rotated-axis note
also records polynomial certificates for generic three-axis energy
separation and a cyclic three-axis exception. The six-dimensional
example checks cyclicity by the displayed resultant. The finite-sample
comparison follows below.

## Idea F rotated-axis pilot (2026-12-21, off-protocol)

[Design and commands](multilayer_rotated_axes.md#finite-sample-pilot-design-2026-12-21-off-protocol)
at `039d0dd`. Archive in
[`results/ml_gate/pilots/2026-12-21_rotated/`](../results/ml_gate/pilots/2026-12-21_rotated/).
Use `summarize.py` on `pilot.json`. CPU float64, four threads, 640/640
eligible rows. No panel deviations. Both source hashes matched.
Replaying seeds 890 and 909 reproduced all metrics, candidate records,
selections and data hashes exactly apart from timing. Checks included
Gaussian quadrature, three uneven shards, known population collisions
and a near-symmetric case requiring root refinement. Every empirical
list contained two or four candidates. No real roots were rejected.
Median enumeration time was 1.73 ms per list on a Ryzen 5 PRO 5650U.

**Finding.** Four fixed probes usually selected a good continuation
when one was present. At 4000 examples, estimating the candidate list
was the main obstacle. Directly estimating the cubic was more accurate
than even the best available tree in 114 of 140 three-dimensional
comparisons there. This small-dimensional control can store the full
symmetric third moment in ten additional scalars. The four-probe
selector uses four additional scalars. There is no demonstrated
prediction advantage for the tree construction here.

### Estimation and selection

A hit means cubic squared error at most 10% of true cubic power.
“List” counts rows containing a hit. The next seven columns count
hits selected from those lists. Energy uses the raw training
mean of $y^2$, Corrected divides by 1.01, Clean supplies the true
energy, and P denotes the number of mixed sine/cosine probes.
Direct estimates the cubic without selecting a tree and has all
140 rows as its denominator.

| Examples | List / 140 | Energy | Corrected | Clean | P1 | P4 | P10 | P32 | Direct / 140 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4000 | 69 | 48 | 48 | 44 | 56 | 67 | 66 | 69 | 135 |
| 16000 | 124 | 88 | 85 | 87 | 102 | 124 | 124 | 124 | 140 |
| 64000 | 137 | 93 | 97 | 93 | 124 | 137 | 137 | 137 | 140 |
| 256000 | 140 | 96 | 98 | 87 | 133 | 140 | 140 | 140 | 140 |

These cross-family counts and the following pooled comparisons are
**post hoc**, excluding the misspecified four-dimensional control.
The panel has 20 independent seeds per family. The seven families
share draws within seed and the sample sizes are nested. Treat counts
as descriptive. The difference between four and ten probes at 4000
does not establish an optimal width.

At 4000, P4 picked the minimum-error tree in 132/140 cases, yet eight
of its predictions had negative population $R^2$. Even the oracle
choosing the best tree had eight negative scores. By 256000, P4 met
the cubic threshold on all 140 and picked the exact list minimum on
139. The median minimum normalized probe gap at 4000 was .0185 for
P1 and .0567 for P4. The smallest P1 gap was only .0000057. The gap
is between the closest candidates, which can both be poor fits.

### Family checks

Counts below have denominator 20 in each family. Each pair of
numbers gives results at 4000 and 256000 examples, respectively.
Axis recovery requires a matching with every absolute cosine at
least .99. Supplied P4 is a separate choice between the two known
functions in each collision. The two branches are scored separately.

| Teacher | List cubic | P4 cubic | Energy cubic | List axes | P4 axes | Supplied P4 |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 9 → 20 | 9 → 20 | 9 → 20 | 13 → 20 | 13 → 20 | — |
| Generic | 10 → 20 | 10 → 20 | 10 → 20 | 12 → 20 | 12 → 20 | — |
| Tie A | 15 → 20 | 14 → 20 | 4 → 6 | 17 → 20 | 16 → 20 | 20 → 20 |
| Tie B | 18 → 20 | 17 → 20 | 8 → 14 | 18 → 20 | 17 → 20 | 20 → 20 |
| Near | 4 → 20 | 4 → 20 | 4 → 11 | 12 → 20 | 12 → 20 | — |
| Reflection A | 4 → 20 | 4 → 20 | 4 → 12 | 12 → 20 | 12 → 20 | 20 → 20 |
| Reflection B | 9 → 20 | 9 → 20 | 9 → 13 | 11 → 20 | 10 → 20 | 20 → 20 |

On the supplied collision pairs, one probe chose correctly in
65/80 cases at 4000. Four chose correctly in 80/80 at every size.
The reflection example is noncyclic at population moments. Its
[local two-root explanation](multilayer_rotated_axes.md#why-the-reflection-pair-can-survive-sampling-post-hoc)
is specific to that collision. The tuned tie agrees in energy to
about $4\times10^{-12}$ relative in float64. The energy choices here
are between empirically perturbed trees.

### Clean prediction

Post hoc medians of exact population $R^2$ over the same 140 rows.
Best selects the minimum population error on each empirical list.
Tensor selects the candidate closest to the measured harmonic cubic.
The last column counts paired wins for Direct over Best.

| Examples | Quadratic | Best | Energy | P1 | P4 | P10 | Tensor | Direct | Wins |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4000 | .3263 | .9219 | .8686 | .9003 | .9201 | .9219 | .9219 | .9767 | 114 |
| 16000 | .3390 | .9853 | .9664 | .9805 | .9853 | .9850 | .9853 | .9946 | 113 |
| 64000 | .3416 | .9957 | .9889 | .9948 | .9954 | .9955 | .9957 | .9986 | 115 |
| 256000 | .3423 | .9989 | .9963 | .9985 | .9988 | .9989 | .9989 | .9996 | 109 |

**Hidden direction.** At 256000 the four-leaf teacher yielded four
candidates on every seed. Median $R^2$ was .0562 for the fitted
quadratic, .0869 for P4, .1231 for Best and .3031 for Direct with
an ambient cubic. No cubic can exceed $4027/13243\simeq .3041$ here.
A nonempty list gives no assurance that the assumed dimension is
adequate.

**Decision.** Keep fixed probes as a selection mechanism. Before
scaling enumeration, investigate whether the information that
disambiguates candidates can also correct errors in their axes or
coefficients. Keep direct estimation as a prediction control wherever
the full cubic fits in memory. This pilot addresses independent
Gaussian coordinates and three-axis fits only.

## Idea F joint probe correction (2026-12-21, off-protocol)

The [design](multilayer_rotated_axes.md#can-probes-improve-prediction-after-selection-off-protocol-design)
and fit code were frozen at `daf2578`. Run `refine_summary.py refine.json`
in the [pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/)
with the repository and its `src` directory on `PYTHONPATH`. The
archive includes all 640 fresh rows, seeds 910–929, four CPU threads
and float64 arithmetic. There were 378 lists of two and 262 of four.
No empty lists or protocol deviations. Replaying the first and last
seeds reproduced all 64 rows exactly except for timing. Input and
probe hashes matched within seed, dimension and prefix. Checks
covered analytic derivatives, Gaussian quadrature of the covariance
and risks, shard merging, and independence from energy and direct
cubic sums.

### Does adding neurons help?

**Yes for the joint correction.** The primary score is mean population
$R^2$ at 4000 examples on the seven 3D families. Each method sees
the same original first and second moments and its own prefix of
fixed probes. Select chooses a tree. Tangent makes one linear
correction to its prediction using coefficient and rotation
directions. Tree puts the correction back into a three-leaf tree.
Free fits all 15 harmonic coefficients, using the selected tree to
estimate the measurement covariance. Direct uses separate cubic sums.
The best original candidate, selected with knowledge of the true
function, averaged .82691. Corrections can move beyond that list.

| Probes | Select | Tangent | Tree | Free | Tangent wins vs Select / 140 | Paired Tangent gain ± SE |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | .80170 | .88656 | .88539 | −1.47685 | 111 | .08486 ± .01735 |
| 7 | .82457 | .93756 | .93128 | −241.94850 | 124 | .11299 ± .01906 |
| 10 | .82462 | .94939 | .93707 | .70829 | 132 | .12477 ± .01833 |
| 32 | .82612 | .96463 | .94584 | .99015 | 138 | .13851 ± .02043 |

Going from four to 32 probes raised mean $R^2$ by .02442 ± .01834
for Select, .07807 ± .03162 for Tangent and .06045 ± .02704 for
Tree. Tangent improved on 132/140 paired cases. Standard errors use
the 20 independent seed means of within-family paired differences.
The seven teachers share draws, and sizes are nested. All comparisons
are descriptive. We did not tune a width per example or family.

At 32 probes the unweighted joint correction averaged .95778.
Restricting the weighted correction to coefficient changes alone
averaged .89838. Adding the three rotation directions improved
130/140 predictions against that restriction. The step back into
a tree took the full correction in 130 cases and half in ten.

### Prediction and representation

The 4000-example distribution shows why a typical score can tell a
different story from the mean. Counts are out of 140.

| Method | Median | Minimum | At least .95 | Negative |
|---|---:|---:|---:|---:|
| Select, 4 | .92789 | −1.19542 | 64 | 6 |
| Tangent, 4 | .96766 | −1.93122 | 90 | 2 |
| Tangent, 10 | .98323 | .18773 | 119 | 0 |
| Select, 32 | .93299 | −1.04314 | 65 | 4 |
| Tangent, 32 | .99299 | .05529 | 127 | 0 |
| Tree, 32 | .99169 | .09436 | 122 | 0 |
| Plain, 32 | .98160 | .94274 | 137 | 0 |
| Free, 32 | .99112 | .96810 | 140 | 0 |
| Direct | .97712 | .92586 | 131 | 0 |

**Post hoc comparisons.** Free at 32 probes beat Direct in 135/140
cases, a paired mean gain of .01507 ± .00186. It beat Tree in only
70/140, yet gained .04432 ± .01492 on average because some tree
fits had large errors. In 47 cases the initial selected axes failed
the .99 matching criterion. Free still achieved mean .98922 and
minimum .96810 on those cases. This tests prediction after an
inaccurate initialization. Free has no final tree whose axes need
to match the teacher.

Plain uses the same probes without covariance weighting. At 32
probes it averaged .97873. Free improved on Plain in 133/140
comparisons, gaining .01142 ± .00139. In the full-rank 3D fit,
the tree supplies a working noise model for measurements. The final
coefficients are unrestricted within the harmonic space. We have
not shown that a tree is required to estimate useful weights.

**Instability at low width.** With seven probes, Free exactly
interpolates 15 observed moments in 15 unknowns. At 4000 examples
all 140 systems had full rank, but the maximum whitened condition
number was about 3087. Median $R^2$ was −.42947, the minimum was
−6398.76 and 80 scores were negative. Four probes left three
unmeasured directions. Preserving the chosen tree in those directions
raised median $R^2$ from .65301 to .86886, still with ten negative
scores. At 32 probes the maximum condition number was 9.35. More
measurements and a well-conditioned fit matter here. The inverse
used only a numerical rank cutoff.

### Other sample sizes and limits

Mean clean $R^2$ on the same seven 3D families at each prefix.

| Examples | Tangent, 10 | Tangent, 32 | Tree, 32 | Free, 32 | Direct |
|---:|---:|---:|---:|---:|---:|
| 4000 | .94939 | .96463 | .94584 | .99015 | .97509 |
| 16000 | .99447 | .99776 | .99661 | .99776 | .99410 |
| 64000 | .99899 | .99964 | .99958 | .99949 | .99855 |
| 256000 | .99977 | .99993 | .99993 | .99987 | .99961 |

Free and Anchored tied for the highest mean at the smallest size.
Every 32-probe system in 3D had full column rank, so the two rules
give the same solution up to rounding. The local correction had the
higher mean at 64000 and 256000. At 4000, Direct still led
all methods using ten probes or fewer by mean $R^2$. Free with 32
uses 32 additional sums, versus ten distinct entries for Direct
(compressible to seven harmonic sums). The dense covariance and
15-dimensional solve add work. These results establish neither an
equal-storage advantage nor scaling to higher dimensions.

**Hidden fourth axis.** At 256000 mean $R^2$ was .06033 for Free,
.12688 for Tangent and .14135 for Tree at 32 probes. Direct reached
.30313 with an ambient cubic. All three probe fits were confined to
a fitted three-dimensional subspace. Their measurement models omit
the quartic, and the working covariance is misspecified.

**Decision.** Keep the local correction for limited measurements
and the unrestricted fit as a reference when probes are plentiful.
Evaluate future designs by function error and failure rates. Exact
architecture recovery remains a diagnostic. A useful next control
would estimate the covariance without enumerating trees, keeping
probe draws, storage and the final solve fixed.

## Idea F measurement weighting without a tree (2026-12-21, off-protocol)

The [design and commands](multilayer_rotated_axes.md#estimating-the-weights-without-a-tree-off-protocol-design)
were frozen at `3bed8f2`. The [pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/)
contains `weight.json`, `weight.log` and `weight_summary.py`. All 800
rows were eligible, with no protocol deviations or empty tree lists.
Seeds 930–949, CPU float64, four threads. All 80 rows for seeds 930
and 949 reproduced exactly except for timing. Shared inputs and
probe hashes matched across 3D families. Checks covered Gaussian
quadrature, the earlier tree-weighted solve in a different coordinate
frame, merging three uneven shards, and running with tree enumeration
disabled and control sums altered.

**Decision.** Use two polynomial solves as the reference for
unrestricted prediction with 32 probes in this Gaussian setting.
The preliminary fit can supply the covariance weights without
discovering latent axes. The same sums serve both solves. The tree
comparison remains useful for testing the effect of structural
constraints when measurements are scarce.

### Primary comparison

Mean clean population $R^2$ at 4000 examples and 32 probes. The
seven three-dimensional tree families have equal weight. Each family
has 20 seeds and each row contributes to all methods.

| Source of weights | Mean | Median | Minimum | At least .95 / 140 |
|---|---:|---:|---:|---:|
| Plain, no weighting | .977572 | .979943 | .944756 | 136 |
| Gram, feature second moments only | .974444 | .978144 | .914859 | 127 |
| Selected tree, previous Free estimator | .989592 | .991994 | .937651 | 139 |
| Poly, preliminary unweighted polynomial | .991182 | .992432 | .973982 | 140 |
| Gram→Poly, preliminary Gram fit | .991248 | .992360 | .976443 | 140 |
| Direct cubic, separate sums | .973425 | .976905 | .912104 | 130 |

Poly exceeded tree weighting in 83/140 cases. Its paired mean
difference was +.001590, with a 90% Student interval of
[+.000562, +.002618]. The lower endpoint exceeded the planned
−.001 tolerance. Omitting each seed in turn gave mean differences
from +.001204 to +.001686. Poly also exceeded Plain by .013609 and
Direct by .017757 on average, winning 133/140 against each. Both
parts of the exploratory screen passed. The interval uses 20 seed
means after averaging the seven family contrasts within seed.
Related families and nested prefixes do not multiply the number
of independent draws.

Feature correlations alone did not explain the gain. Gram trailed
Plain by .003128 on average, and Poly beat Gram in 135/140 cases.
The preliminary model enters through the expectation of squared
labels times feature products and the subtraction of the fitted
mean outer product. Starting from Gram instead of Plain in this
calculation yielded a difference of +.000066 ± .000084 SE for
Gram→Poly against Poly. We retain the planned Plain initialization.

### Width and sample size

The following means use the same primary families at 4000 examples.
Negative counts and maximum condition numbers refer to Poly's final
weighted design.

| Probes | Plain | Tree-weighted | Poly | Negative / 140 | Max condition |
|---:|---:|---:|---:|---:|---:|
| 4 | .556616 | .556616 | .556616 | 7 | 163.8 |
| 7 | −1.238354 | −1.238354 | −1.238354 | 64 | 407.8 |
| 10 | .718718 | .801455 | .812764 | 2 | 102.5 |
| 16 | .940433 | .968676 | .969579 | 0 | 15.4 |
| 32 | .977572 | .989592 | .991182 | 0 | 9.5 |

At four and seven probes every primary system had full row rank.
The unrestricted minimum-norm solution interpolates the observations
at those widths, leaving weighting unable to change it. At seven,
median $R^2$ was .10022 and the worst was −22.58. These controls
are unrestricted fits, distinct from the earlier four-probe tree
selector. Poly at 32 beat Poly at 16 in 133/140 paired comparisons.
Direct still had the higher mean at 16 or fewer probes. It uses ten
distinct cubic sums in 3D, compressible to seven harmonic components,
versus 32 extra sums for the primary comparison.

| Examples | Plain, 32 | Tree-weighted, 32 | Poly, 32 | Direct |
|---:|---:|---:|---:|---:|
| 4000 | .977572 | .989592 | .991182 | .973425 |
| 16000 | .995490 | .997776 | .997853 | .994855 |
| 64000 | .998738 | .999391 | .999392 | .998592 |
| 256000 | .999615 | .999834 | .999834 | .999592 |

The difference between Poly and tree weighting was below .000001
at both largest sample sizes. The final fit assumes a Gaussian
input law and a 15-dimensional harmonic output space. Removing the
tree search does not remove the dense covariance calculation or
establish a wall-clock or equal-storage advantage.

### Separate controls

Each entry is a mean over 20 seeds at 4000 examples and 32 probes
for the weighted fits.

| Teacher | Tree-weighted | Poly | Direct |
|---|---:|---:|---:|
| Weak interactions | .993001 | .992886 | .989640 |
| Random harmonic polynomial | .983509 | .988767 | .979604 |
| Hidden fourth axis | .061399 | .092483 | .239277 |

The weak-interaction difference was −.000116 ± .000239 SE.
On harmonic targets generated without imposing a tree, Poly won
18/20 against tree weighting. The hidden quartic still failed.
Even at 256000 examples Poly averaged .091790 against .303163
for Direct with an ambient cubic. A better weighting of the
available measurements did not recover the omitted direction.

## Idea F choosing polynomial components (2026-12-22, off-protocol)

The [design](multilayer_rotated_axes.md#choosing-polynomial-components-off-protocol-design)
and implementation were frozen at `872b740`. The [pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/)
contains `space.json`, `space.log` and `space_summary.py`. All 720
rows from seeds 950–969 were eligible. Inputs and probes matched
across paired 3D families. The 72 rows for seeds 950 and 969
reproduced exactly except for timing. Checks covered Gaussian
integration, polynomial projections, the previous predictor,
merging shards, rescaling labels and the profile likelihood.
All experiments here used CPU float64 and four threads.

The same 32 probes and low moments support a choice among 127
subsets of seven polynomial blocks. Pick G chooses and fits using
feature correlations alone. Freeze keeps that choice and refits
with uncertainty from a preliminary full prediction. Pick V uses
that uncertainty for both choice and fit. Comparing Pick V to
Freeze measures the effect of changing the subset under the same
final fitting rule. Changing the number of coefficients also changes
shrinkage per coefficient.

### First sample

Mean clean population $R^2$ across eight Varied and seven Original
families, each weighted equally within its group. Direct measures
all 34 coefficients separately in 3D, using 35 sums including count
versus 42 for the probe bank. It differs from the earlier direct
harmonic cubic. Poly is the earlier two-solve harmonic predictor.

| Method | Varied 4000 | Varied 64000 | Original 4000 | Original 64000 |
|---|---:|---:|---:|---:|
| Plain | .17774 | .94770 | .12881 | .92779 |
| Weighted | .65326 | .98088 | .78832 | .98556 |
| Full I | .86830 | .97443 | .87366 | .97476 |
| Full G | .78679 | .97511 | .85520 | .98385 |
| Full V | .90058 | .98661 | .91719 | .99139 |
| Pick G | .90954 | .98025 | .95504 | .99851 |
| Freeze | .94508 | .98524 | .97027 | .99941 |
| Pick V | .96639 | .99681 | .98890 | .99941 |
| Poly | .22952 | .24483 | .99061 | .99941 |
| Direct | .82736 | .98968 | .87328 | .99358 |

At 4000 examples the raw full design reached condition number 339.
Plain yielded 33 negative scores on Varied. Shrinkage alone (Full I)
removed all 33. Pick V reached .95 in 126/160 cases and had minimum
.66485. The intervals below use the 20 seed means of the paired
differences, including unchanged choices. They are two-sided 90%
Student intervals.

| Group at 4000 | Contrast | Mean difference | Interval |
|---|---|---:|---:|
| Varied | Pick V minus Full V | +.06582 | [+.05734, +.07429] |
| Varied | Pick V minus Pick G | +.05686 | [+.03316, +.08055] |
| Varied | Freeze minus Pick G | +.03555 | [+.02630, +.04479] |
| Varied | Pick V minus Freeze | +.02131 | [−.00348, +.04610] |
| Original | Pick V minus Freeze | +.01863 | [+.01265, +.02461] |
| Original | Pick V minus Poly | −.00171 | [−.00305, −.00036] |

The first screen favored selecting a subset over retaining all
components. Refitting alone accounted for a substantial gain.
The planned test of improving selection itself was inconclusive.
On Varied, changing subsets helped 25 times, hurt 11 times and made
no difference 124 times. Seeds 953 and 967 contributed unusually
large gains of .26565 and .11118 averaged over the eight families.
On Original the lower endpoint against Poly missed the −.001
tolerance. Keep Poly as the reference when its assumptions hold.

### Where the first fit changed the prediction

Scores below use 4000 examples unless specified. Exact counts
are out of 20 and compare the selected blocks to the generating
blocks. A true block with tiny power can be expensive to estimate.

| Family | Full V | Freeze | Pick V | Exact G → V | Pick V at 64000 |
|---|---:|---:|---:|---:|---:|
| Linear | .95823 | .99945 | .99945 | 20 → 20 | .99998 |
| Quadratic | .94839 | .99799 | .99799 | 18 → 18 | .99987 |
| Trace cubic | .90561 | .99844 | .99847 | 19 → 20 | .99992 |
| Cubic | .90622 | .97468 | .99068 | 17 → 20 | .99936 |
| Quadratic + cubic | .92605 | .96315 | .98671 | 11 → 17 | .99930 |
| Linear + quartic | .88133 | .92759 | .95026 | 13 → 19 | .99568 |
| Quartic | .77702 | .88243 | .94398 | 11 → 18 | .99515 |
| All degrees | .90176 | .81694 | .86362 | 15 → 9 | .98523 |
| Dense tree | .91666 | .98055 | .99037 | 14 → 20 | .99949 |
| Generic | .92786 | .98630 | .98737 | 18 → 19 | .99949 |
| Tie A | .93763 | .98620 | .99255 | 17 → 20 | .99955 |
| Tie B | .93161 | .98177 | .99270 | 16 → 20 | .99951 |
| Near | .90297 | .95293 | .98740 | 6 → 20 | .99927 |
| Reflection A | .90300 | .95250 | .98740 | 6 → 20 | .99927 |
| Reflection B | .90058 | .95162 | .98451 | 8 → 19 | .99926 |
| Weak | .95821 | .99567 | .99620 | 0 → 0 | .99936 |
| Random harmonic | .92033 | .98187 | .98427 | 17 → 19 | .99941 |
| Hidden 4D | .36004 | .40502 | .35208 | 4 → 1 | .59514 |

Across Varied, G → V changed exact matches from 124 to 141 of
160, mean omitted power from .02442 to .00418 of the total,
and excess dimensions from .581 to .031. At 64000 the counts
were 146 → 157. Across Original, the corresponding values at
4000 were 85 → 138 of 140, .00498 → zero and 1.607 → .050.
At 64000 the counts were 138 → 139.

- **A useful omission.** On Weak, all 20 Pick V fits retained
  the linear and harmonic quadratic terms and omitted the true
  cubic. It carried .00126 of total power on average. Pick V
  beat Poly in 18/20 cases (.99620 versus .99366). At 64000
  examples Poly led .99958 to .99936.
- **A costly omission.** When every block mattered, Pick V lost
  to Full V in 10/20 cases and tied in nine. On seed 965 it
  removed both harmonic cubic and harmonic quartic terms, reducing
  the score from .87281 to .66485.
- **Missing information.** In 4D the true 54-dimensional support
  had measurement rank 45 on every seed. The teacher component
  orthogonal to the measured rows on that support carried .22434
  of the power on average. Even at 64000, Pick V averaged .59514,
  Freeze .60304 and Poly .06833. Direct attained .97780 with 70
  stored scalars versus 47. A stronger structural assumption could
  still predict parts invisible to this linear measurement map.

### Independent repeat

The [repeat plan](multilayer_rotated_axes.md#independent-repeat-of-the-selection-comparison)
and `repeat_space.py` were frozen at `2cbc35c`. Before launch the
runner reproduced all 24 Varied cells at 4000 for seeds 950,
953 and 969 except for timing. The repeat uses only seeds 1000–1159
and the same eight Varied families, with no pooling of the first
sample. See `repeat.json` and `repeat.log`.

All 1280 rows were eligible. The 16 rows for the first and last
seed reproduced exactly except for timing. Training inputs and
frequencies matched across families. Whenever the chosen subsets
agreed, Freeze and Pick V had identical scores and errors.
There were no protocol deviations in either sample.

| Method at 4000 | Mean $R^2$ | Pick V minus method, 90% interval | Median paired difference | Positive / tied seeds | Range of means omitting one seed |
|---|---:|---:|---:|---:|---:|
| Full V | .90267 | +.06129 [+.05864, +.06394] | +.05979 | 160 / 0 | +.06092 to +.06162 |
| Pick G | .89706 | +.06691 [+.05666, +.07715] | +.04397 | 152 / 0 | +.06401 to +.06747 |
| Freeze | .95020 | +.01377 [+.00836, +.01917] | +.00063 | 91 / 24 | +.01227 to +.01417 |
| Pick V | .96396 | | | | |

The remaining means were −.36163 for Plain, .64545 for Weighted,
.86960 for Full I, .77819 for Full G, .21227 for Poly and .83878
for Direct. Selection with the fitted covariance changed 327/1280
decisions, improving prediction in 222 of those cases. Exact block
matches increased from 973 to 1123. Mean omitted power fell from
.01532 to .00493 and mean excess dimensions from .809 to .047.

| Family | Full V | Freeze | Pick V | Exact G → V out of 160 |
|---|---:|---:|---:|---:|
| Linear | .96257 | .99948 | .99939 | 158 → 156 |
| Quadratic | .94511 | .99648 | .99735 | 134 → 150 |
| Trace cubic | .89598 | .99871 | .99869 | 158 → 158 |
| Cubic | .89906 | .98148 | .98975 | 129 → 155 |
| Quadratic + cubic | .92371 | .97346 | .98664 | 98 → 139 |
| Linear + quartic | .89120 | .90350 | .94065 | 93 → 143 |
| Quartic | .79659 | .88758 | .92594 | 84 → 147 |
| All degrees | .90717 | .86091 | .87331 | 119 → 75 |

**Decision.** Both lower endpoints in the independent selection
test exceeded zero. The preliminary prediction helped choose the
components for the next fit on average, given this dictionary,
working likelihood and mix of targets. Of the mean .06691 gain
over Pick G, .05314 came from refitting and .01377 from changing
the subset. The latter contrast had a much smaller median. The
largest mean gains from changing the subset came on the two
families with quartics and no quadratic or cubic terms.

Keep both research directions open. Pick V is a useful reference
when the order is unknown. Full V still led when all blocks mattered,
and the supplied Poly space retained an edge on the original trees.
The 4D control gives a reason to study whether compositional structure
can constrain unseen coefficients. All selection here occurs during
fitting. The deployed predictor is one polynomial. The experiment
does not demonstrate learned neural depth, scalability of subset
enumeration or generalization beyond Gaussian polynomial tasks.

## Idea F prediction-guided neuron selection (2026-12-22, off-protocol)

The [design and commands](multilayer_rotated_axes.md#prediction-guided-selection-of-ordinary-neurons-off-protocol-design)
were frozen at `5d8a738`. The [pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/)
contains `ordinary.json`, `ordinary.log`, `ordinary_summary.py` and
`check_ordinary.py`. The numerical checks covered the empirical
covariance, agreement with the analytical solver given exact moments,
activation formulas, label shard merging and unchanged coefficients
when the test inputs change.

Use 4000 labeled examples and 64000 independent unlabeled inputs,
with a 4000-input reference prefix as a stress test. Keep the earlier
nine low moments and 32 Fourier probes for both stages. Only the
polynomial control uses exact integrations. Ordinary neurons use
reference estimates of the measurement map, activation means and
scales, and measurement covariance. Reference inputs and computations
are extra costs. The recorded timings cover the probe fit alone and
support no end-to-end comparison.

For the probe fits, Full V keeps all 34 features. Pick G chooses
groups and fits using the probe correlations. Freeze keeps that
choice and refits using uncertainty estimated from the first full
prediction. Pick V also uses the fitted uncertainty to choose groups.
All four use 42 labeled statistics including count. Ref ridge uses
35 with a reference Gram. Ridge and Light use the training Gram and
630 statistics, including count, with trace-scaled regularization
of .01 and .000001, respectively.

All 1152 rows were eligible with no deviations. The 36 rows for
seeds 1160 and 1223 reproduced exactly except for timing. Stored
hashes verified shared input and frequency draws within seed.
Freeze and Pick V scores agreed in every unchanged case. Intervals
are two-sided 90% Student intervals on 64 paired seed means,
averaging equally across the relevant families within seed.

### Substituting unlabeled inputs for integration

The exact-map Pick V mean was .96587 on the eight Varied polynomial
families. Relative matrix errors below use Frobenius norms. For
the covariance error both calculations use the analytical Full G
coefficients, normalized under their respective input laws.

| Reference inputs | Map error | Gram error | Covariance error | Pick V | Difference from exact, 90% interval | Mean absolute cell change |
|---:|---:|---:|---:|---:|---:|---:|
| 4000 | .16376 | .05365 | .57571 | .90098 | −.06489 [−.07804, −.05174] | .06842 |
| 64000 | .04174 | .01338 | .20974 | .96159 | −.00428 [−.00623, −.00233] | .00910 |

The primary interval lay inside the planned ±.01 band. The empirical
substitution incurred a measurable loss even though it passed the
mean tolerance. A reference sample the size of the labeled stream
performed considerably worse. At 64000 the direct reference decoder
scored .84137 and the training-Gram Ridge and Light scored .99976
and .99990. These results concern the eight polynomial families.

### Ordinary activities on held-out inputs

Mean clean test $R^2$ on 32000 independent inputs. Aligned averages
absolute value, wave, bump and mixed. Between averages the three
intermediate settings using the same axes. The last three rows
are separate controls. All use 64000 reference inputs.

| Family | Full V | Pick G | Freeze | Pick V | Ref ridge | Ridge | Light |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Aligned** | .97179 | .99203 | .99371 | .99443 | .98976 | .99903 | .99989 |
| Absolute value | .97568 | .99176 | .99489 | .99628 | .98669 | .99863 | .99989 |
| Wave | .97318 | .99233 | .99376 | .99383 | .99079 | .99929 | .99989 |
| Bump | .96271 | .99475 | .99559 | .99592 | .99111 | .99885 | .99989 |
| Mixed | .97558 | .98928 | .99062 | .99171 | .99046 | .99936 | .99989 |
| **Between** | .68201 | .68964 | .66428 | .66579 | .83919 | .84632 | .85171 |
| Bend at zero | .84163 | .85901 | .85179 | .85418 | .88837 | .90018 | .90196 |
| Intermediate frequency | .92042 | .89515 | .88805 | .88993 | .96462 | .97130 | .97325 |
| Peak at zero | .28398 | .31476 | .25301 | .25326 | .66458 | .66748 | .67991 |
| Square | .96499 | .99414 | .99847 | .99847 | .97580 | .99843 | .99989 |
| Dense | .96816 | .94530 | .95639 | .95777 | .98451 | .99889 | .99989 |
| Rotated | .50566 | .46842 | .44217 | .45395 | .70796 | .71297 | .71841 |

With only 4000 reference inputs, Pick V scored .98493 on Aligned
and .65673 on Between. Ref ridge scored .98038 and .82871. More
unlabeled data alone did little to close the gap on Between.

### Paired contrasts at 64000 reference inputs

The range in the last column omits one seed at a time.

| Group | Contrast | Mean, 90% interval | Median | Omission range |
|---|---|---:|---:|---:|
| Aligned | Pick V minus Full V | +.02265 [+.02044, +.02485] | +.02080 | +.02193 to +.02291 |
| Aligned | Pick V minus Pick G | +.00241 [+.00167, +.00315] | +.00164 | +.00210 to +.00248 |
| Aligned | Freeze minus Pick G | +.00169 [+.00119, +.00218] | +.00132 | +.00148 to +.00173 |
| Aligned | Pick V minus Freeze | +.00072 [+.00031, +.00113] | .00000 | +.00058 to +.00075 |
| Aligned | Pick V minus Ref ridge | +.00467 [+.00417, +.00517] | +.00466 | +.00459 to +.00475 |
| Between | Pick V minus Full V | −.01622 [−.03141, −.00104] | −.02691 | −.02087 to −.01366 |
| Between | Pick V minus Pick G | −.02385 [−.04089, −.00681] | −.02188 | −.02697 to −.01766 |
| Between | Freeze minus Pick G | −.02536 [−.03019, −.02052] | −.02493 | −.02655 to −.02423 |
| Between | Pick V minus Freeze | +.00151 [−.01501, +.01803] | .00000 | −.00135 to +.00789 |
| Between | Pick V minus Ref ridge | −.17340 [−.18927, −.15753] | −.16828 | −.17526 to −.16826 |

**Decision.** Both planned screens passed on Aligned. Changing
the selected groups improved 13 of the 15 changed predictions.
The other 241 choices stayed fixed. A post hoc check against the
generating groups gave 240/256 exact matches for Pick G and
251/256 for Pick V. Light beat Pick V in all 256 cases.

Neither screen passed on Between. Changing groups helped in 31
of 51 changes, with an uncertain mean effect. The loss against
Pick G was already present with the choices frozen. Ref ridge
beat Pick V in 191/192 cases with fewer labeled sums. The peak
at zero accounted for all 12 negative Pick V scores on Between.
Even Light reached only .67991 on those peaks, yet the same
candidate set supported substantially better predictions than
the probe fit achieved.

**Interpretation.** Let $c_*$ minimize population prediction error
in the supplied span and $r=y-\phi^\top c_*$. Least squares gives
$\mathbb E[\phi r]=0$. The generic probes instead see

$$
\mathbb E[g y] = A c_* + \mathbb E[g r].
$$

When the span misses part of the target, the last term can persist
even with perfect integration. A fit that treats it as sampling
noise can sacrifice prediction accuracy to match probes. This is
one possible mechanism. These comparisons also change regularization
and the measurement map, so they do not isolate that term. A direct
test could use neuron activities themselves as the probes and hold
the remaining rule fixed.

The result establishes a limited transfer to nonpolynomial outputs
on Gaussian inputs. The low measurements still include quadratics.
The experiment supplies the neurons, their groups and the measurement
bank. It learns no new centers, directions or layers.

## Idea F activity measurements (2026-12-22, off-protocol)

The [design and commands](multilayer_rotated_axes.md#neuron-activities-as-measurements-off-protocol-design)
were frozen at `d1d6e96`. See `activity.json`, `activity.log`,
`activity_summary.py` and `check_activity.py` in the
[pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/).
This keeps the 34 ordinary neurons, seven groups, 127 choices and
fitting rule fixed. Generic uses the previous 41 measurements.
Matched uses the first 34. Activity measures the 34 standardized
candidate activities themselves. Including count, these cost 42,
35 and 35 labeled scalars. Ref ridge also costs 35. Ridge and
Light use the actual training Gram and 630 statistics.
The reference data and calculations are additional costs.

Each seed has 4000 training examples, 64000 independent reference
inputs with a 4000 prefix, and 32000 separate clean evaluation
inputs. Calibration of the label noise uses a fourth stream.
The three Between families place a bend, wave or peak between
the supplied parameters on the same directions. Aligned averages
four families using settings present in the bank. The remaining
three families are controls. Decisions use the full reference set.
All intervals are two-sided 90% Student intervals over 64 paired
seed means, with equal family weights within group.

All 640 rows were eligible with no deviations. Both boundary seeds
reproduced all 20 rows exactly apart from timing. Hashes matched
across families for shared draws. Freeze and Pick V scores were
identical on every unchanged choice. Checks also covered merging
uneven shards, the first-stage ridge identity and an independent
QR projection for the residual diagnostic.

### Predictions with 64000 reference inputs

Mean clean test $R^2$. Generic and Matched show Pick V. The middle
three columns use Activity. Full G fits all neurons using the reference
Gram. Full V reweights that fit with predicted uncertainty. Pick V
also selects a subset. Ref ridge uses the same activity sums as
Activity. Its trace multiplier is .01 against .008585 for Full G.

| Target | Generic | Matched | Full G | Full V | Pick V | Ref ridge | Ridge | Light |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Between** | .63601 | .62712 | .82957 | .82252 | .76195 | .82898 | .83616 | .84222 |
| Bend at zero | .86331 | .86238 | .89575 | .89638 | .87946 | .89587 | .90794 | .90980 |
| Intermediate frequency | .87941 | .86274 | .96402 | .96276 | .94487 | .96376 | .97042 | .97271 |
| Peak at zero | .16531 | .15623 | .62893 | .60842 | .46153 | .62731 | .63012 | .64413 |
| **Aligned** | .99303 | .99126 | .99044 | .99079 | .99714 | .99048 | .99897 | .99990 |
| Absolute value | .99625 | .99547 | .98735 | .98801 | .99722 | .98742 | .99831 | .99990 |
| Wave | .99269 | .98959 | .99162 | .99181 | .99746 | .99167 | .99928 | .99990 |
| Bump | .99506 | .99321 | .99192 | .99189 | .99788 | .99186 | .99899 | .99990 |
| Mixed | .98811 | .98677 | .99086 | .99145 | .99598 | .99096 | .99932 | .99990 |
| Square | .99858 | .99836 | .97820 | .97507 | .99746 | .97863 | .99854 | .99990 |
| Dense | .96420 | .94943 | .98582 | .98541 | .98149 | .98603 | .99888 | .99990 |
| Rotated | .44632 | .38172 | .68653 | .67886 | .65699 | .68591 | .69167 | .69720 |

With 4000 reference inputs, Generic, Activity Full G and Activity
Pick V scored .63495, .81999 and .74929 on Between, and .98436,
.98146 and .99438 on Aligned. At each reference size Generic had
16 negative scores on Between, all for peaks. Activity Pick V had
none across the ten families at either size.

### Decisions and mechanism

Contrasts below use Activity unless another measurement is named.
The last column gives the range of means after omitting each seed.

| Group | Contrast | Mean difference, 90% interval | Median | Omission range |
|---|---|---:|---:|---:|
| Between | Pick V minus Generic Pick V | +.12595 [+.10832, +.14357] | +.12518 | +.12250 to +.12862 |
| Between | Pick V minus Matched Pick V | +.13483 [+.11645, +.15322] | +.13233 | +.13073 to +.13730 |
| Between | Pick V minus Ref ridge | −.06703 [−.07745, −.05660] | −.05805 | −.06812 to −.06495 |
| Between | Full V minus Full G | −.00705 [−.00867, −.00543] | −.00454 | −.00722 to −.00654 |
| Between | Pick V minus Full V | −.06057 [−.07072, −.05041] | −.04988 | −.06150 to −.05845 |
| Between | Pick V minus Pick G | −.01265 [−.02282, −.00247] | −.01015 | −.01517 to −.00998 |
| Between | Freeze minus Pick G | −.01019 [−.01217, −.00821] | −.00732 | −.01038 to −.00971 |
| Between | Pick V minus Freeze | −.00246 [−.01260, +.00768] | −.00049 | −.00505 to +.00028 |
| Aligned | Pick V minus Generic Pick V | +.00411 [+.00333, +.00489] | +.00317 | +.00385 to +.00417 |
| Aligned | Pick V minus Full V | +.00634 [+.00600, +.00669] | +.00596 | +.00626 to +.00638 |
| Aligned | Pick V minus Pick G | +.00056 [+.00039, +.00072] | +.00032 | +.00051 to +.00058 |
| Aligned | Freeze minus Pick G | +.00049 [+.00034, +.00063] | +.00031 | +.00044 to +.00051 |
| Aligned | Pick V minus Freeze | +.000068 [+.000011, +.000125] | .00000 | +.000046 to +.000069 |

**The overall screen failed.** Activity Pick V beat Generic in
174/192 Between cases, but beat Ref ridge in only 13. Its lower
endpoint against Ref ridge missed the −.01 tolerance. The three
other primary conditions passed. Keeping the full activity bank
gives a stronger approximation baseline here. Of the .06762 loss
from Full G to Pick V, .00705 arose on reweighting the full fit
and .06057 on switching to a subset under that weighting. The
latter step changes both the included groups and shrinkage per
coefficient.

Between failed both selection checks. Refitting the first choice
reduced the mean from .77460 to .76441. Changing groups helped
30 of 74 changed cases. Aligned passed both checks. Refitting
raised the mean from .99658 to .99707. Just four choices changed,
all on the absolute value task, all improving the score. Treat
that small incremental gain cautiously. Light outscored Activity
Pick V in every Aligned and Between case.

**Residual diagnostic.** Removing only the clean training residual
orthogonal to the activity columns raised Generic Pick V on Between
from .63601 to .77007, a gain of .13407 [+.11940, +.14873].
On peaks the mean rose from .16531 to .51223. On Aligned the
change was +.000003 [−.000015, +.000020]. The mean fraction of
clean training power removed was .15167 on Between and .000014
on Aligned. The original noise and test targets stayed fixed.
This demonstrates sensitivity to that empirical residual. It does
not attribute the entire difference between measurement systems to
one cause. The diagnostic used clean labels and the training design
and is unavailable from Generic sums alone.

## Idea F fixed-width neuron turnover (2026-12-22, off-protocol)

The [design and commands](multilayer_rotated_axes.md#fixed-width-neuron-turnover-off-protocol-design)
were frozen at `777964a`. The [pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/)
contains `growth.json`, `growth.log`, `growth_summary.py` and
`check_growth.py`. Four CPU workers used two threads each, one
writer and float64 throughout.

Each method starts from the same 34 neurons with an analytical
decoder, a fitted intercept and training-sample standardization.
The initial model stays fixed in one control. Each growth method
proposes 34 neurons per generation for 12 generations. All use the
same activation counts, full labeled replay, refit OBS pruning
and training-objective acceptance. The fit may retain the incumbent
after a poor round. All score 34 neurons after the last round.
A test input never determines which neuron or generation survives.

The population occupies the same inference width as in the
[activity pilot](#idea-f-activity-measurements-2026-12-22-off-protocol).
Growth needs the 4000 labeled training examples again at each
generation to measure the new features. Each active method thus
evaluates 408 additional neurons per training example and builds
joint statistics at width 68. No external reference inputs enter
fitting. Compare with Initial on the same seeds here since the
intercept and normalization also changed from the activity pilot.
The per-seed fit timer includes all methods together and excludes
evaluation. It gives no per-method speed comparison.

All 640 rows were eligible with no protocol deviations. Seeds 1288
and 1351 reproduced all 20 rows exactly except for timing. Checks
covered shared input and encoder hashes, monotone accepted training
objectives, direct single-deletion refits, activation parity, and
independence from other families' labels in the same batch. Use
the archived ten-family batch shape for reproduction. On smoke seed
992, changing from three targets to one changed pHd parameters by
up to $8.8\times10^{-7}$ and predictions by $2.6\times10^{-7}$.
Changing other labels at fixed shape left the tested parameters
and readout identical.

### Clean test predictions

Each cell is mean $R^2$ on 32000 independent inputs per seed.
Mutate perturbs survivor directions and offsets. Frequency also
mutates sinusoidal gains. Gain additionally mutates Gaussian inverse
widths. Guided and Shuffled use Gain with centers sampled according
to current absolute training errors or their random permutation.
The pHd arm shapes fresh directions by residual second moments.

| Target | Initial | Fresh | Mutate | Frequency | Gain | pHd | Guided | Shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Between** | .84762 | .98894 | .99267 | .99649 | .99640 | .98568 | .99623 | .99638 |
| Bend at zero | .90374 | .99032 | .99642 | .99663 | .99664 | .98780 | .99668 | .99699 |
| Intermediate wave | .97275 | .99106 | .98478 | .99626 | .99654 | .99033 | .99598 | .99625 |
| Peak at zero | .66637 | .98544 | .99681 | .99659 | .99601 | .97889 | .99601 | .99589 |
| **Aligned** | .999913 | .999748 | .999749 | .999744 | .999741 | .999752 | .999740 | .999740 |
| Absolute value | .999913 | .999734 | .999743 | .999738 | .999736 | .999745 | .999725 | .999730 |
| Wave | .999913 | .999745 | .999740 | .999740 | .999734 | .999744 | .999739 | .999736 |
| Bump | .999913 | .999751 | .999750 | .999747 | .999744 | .999749 | .999739 | .999743 |
| Mixed | .999913 | .999760 | .999763 | .999752 | .999751 | .999768 | .999755 | .999753 |
| Square | .999914 | .999725 | .999732 | .999720 | .999717 | .999730 | .999721 | .999720 |
| Dense | .999913 | .999843 | .999835 | .999835 | .999837 | .999847 | .999833 | .999824 |
| Rotated | .73050 | .97409 | .96863 | .97474 | .97793 | .96917 | .97903 | .97732 |

### Paired decisions

Each row compares 64 seed means using two-sided 90% Student
intervals. Between weights the three intermediate families equally.
Aligned weights the four supplied settings equally. The wave and
peak contrasts each use only that intermediate target.

| Group | Difference | Mean, 90% interval | Positive seeds |
|---|---|---:|---:|
| Between | Gain minus Initial | +.148778 [+.141272, +.156284] | 64 |
| Between | Gain minus Fresh | +.007455 [+.006783, +.008128] | 64 |
| Aligned | Gain minus Initial | −.000172 [−.000178, −.000166] | 0 |
| Between | Mutate minus Fresh | +.003725 [+.003041, +.004410] | 56 |
| Between | Gain minus Mutate | +.003730 [+.003395, +.004065] | 63 |
| Wave | Frequency minus Mutate | +.011477 [+.010612, +.012342] | 64 |
| Peak | Gain minus Frequency | −.000581 [−.001036, −.000125] | 24 |
| Between | Guided minus Gain | −.000173 [−.000417, +.000071] | 32 |
| Between | Guided minus Shuffled | −.000150 [−.000463, +.000164] | 33 |
| Between | pHd minus Fresh | −.003268 [−.004360, −.002176] | 11 |

**Decision.** Gain passed all three planned conditions. It beat Fresh
in 189/192 individual Between cases and every three-family seed mean.
The mean gain over Fresh ranged from .00731 to .00753 omitting one
seed at a time. Much of the improvement over the initial population
was already available with fresh draws and selection. The separate
sinusoidal gain test passed. Adding Gaussian width changes reduced
mean peak accuracy. Descriptively, Frequency beat Fresh in 192/192
Between cases. This count compares related families on shared seeds.

Neither residual rule passed. Weighting proposed centers by absolute
residuals showed no clear advantage over uniform draws or shuffled
weights. The comparison is between evolving policies whose residuals
can diverge. Shaping fresh directions by pHd hurt on average here.
These outcomes leave open other ways to guide proposals. OBS survival
itself uses the target in every growth method.

### Training and representation diagnostics

For each case divide the final penalized training loss by the
initial loss, then average those ratios. Admissions are the mean
number of new neurons kept per generation. Rejected rounds count
as zero admissions. Fallback counts are total proposal slots
drawn from initial parents after a type disappeared, or from isotropic
directions after a negligible pHd moment. Between and Aligned have
78336 and 104448 proposal slots per active arm, respectively.

| Arm | Between loss | Admitted | Fallback | Aligned loss | Admitted | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | .2283 | 7.68 | 0 | .9849 | 5.01 | 0 |
| Mutate | .2404 | 9.47 | 632 | .9847 | 5.80 | 1548 |
| Frequency | .1722 | 9.79 | 1582 | .9844 | 5.64 | 1108 |
| Gain | .1713 | 9.68 | 1950 | .9840 | 5.69 | 1068 |
| pHd | .2458 | 7.01 | 0 | .9851 | 5.08 | 0 |
| Guided | .1720 | 9.69 | 1526 | .9840 | 5.86 | 904 |
| Shuffled | .1707 | 9.52 | 1980 | .9839 | 5.68 | 898 |

Each growth method improved on Initial on all 192 Between tasks.
Each also lost to Initial on all 256 Aligned tasks, despite reducing
training loss on average. The Aligned loss in test $R^2$ was small
enough for the planned tolerance. The direction was consistent.
A rule for stopping or retaining the initial predictor is worth testing.

The mean squared correlation of each missing teacher activity with
its closest final neuron rose from .502 to .866 for bends, .721 to
.752 for waves and .276 to .771 for peaks under Gain. In the wave
case the final prediction reached .99654 despite moderate individual
matches. This diagnostic permits reuse of the same closest neuron and
does not establish recovery of a particular architecture. Even the
rotated control improved from .73050 to .97793 under Gain. This is
evidence for adapting a fixed-width single layer with replay on these
Gaussian problems. It supplies no comparison with a wider unpruned
layer at matched cost and establishes no depth advantage.

## Idea F deciding when to evolve (2026-12-22, off-protocol)

The [design and commands](multilayer_rotated_axes.md#when-to-evolve-a-population-off-protocol-design)
were fixed at `1fce1da`. The [pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/)
contains `stopping.json`, `stopping.log`, `stopping_summary.py`,
`check_stopping.py` and `check_turnover_f.py`. This is a supervised
experiment with stationary Gaussian inputs in three dimensions.
The [earlier turnover pilot](#idea-f-fixed-width-neuron-turnover-2026-12-22-off-protocol)
motivated the choice of mutation rule and the tolerances.

All predictions deploy 34 neurons. The full-data trajectory uses the
same 4000 noisy labels at each round. Start checks whether the first
34 proposed neurons can explain some of the current residual after
accounting for their additional degrees of freedom. If so, it runs
all 12 rounds. Stop repeats the check before every round, ending on
the first failure. The test concerns an expanded span of up to 68
neurons. The actual model still has to discard half the pool.
Only the first check uses a population independent of label noise.

Split and Validate use a second trajectory evolved with 3200 labels.
Split takes its last snapshot. Validate uses the other 800 noisy
labels to choose the earliest snapshot within two paired standard
errors of the best validation MSE. Both refit on 4000 labels.
The clean test set of 32000 examples per seed enters only the final
evaluation. All methods share inputs and standardized noise within
seed. Each graded group adds a missing bend, wave or peak at the
listed strength to the corresponding aligned target, scaling each
component to unit calibration RMS before addition.

### Results

All 1216 rows from 64 seeds (1352–1415) and 19 targets were eligible.
All dataset hashes matched regenerated tensors. Replaying the first
and last seeds reproduced the rows exactly apart from elapsed time.
The run used four CPU workers with two threads each and float64.
The table gives mean clean test $R^2$. The first four columns are
fixed snapshots of the full-data path.

| Target | Initial | Four | Eight | Twelve | Start | Stop | Split | Validate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aligned | .999908 | .999791 | .999759 | .999740 | .999908 | .999908 | .999770 | .999908 |
| Between | .840070 | .987800 | .994338 | .996075 | .996075 | .996066 | .996308 | .994537 |
| Bend at zero | .910983 | .991995 | .996128 | .997388 | .997388 | .997361 | .997450 | .997003 |
| Intermediate wave | .971717 | .992220 | .995089 | .995984 | .995984 | .995982 | .996141 | .992052 |
| Peak at zero | .637509 | .979185 | .991796 | .994854 | .994854 | .994854 | .995333 | .994554 |
| Added .025 | .999809 | .999779 | .999750 | .999730 | .999816 | .999838 | .999752 | .999815 |
| Added .075 | .999040 | .999719 | .999719 | .999715 | .999719 | .999718 | .999711 | .999645 |
| Added .20 | .994203 | .999365 | .999563 | .999601 | .999601 | .999522 | .999570 | .999331 |
| Square | .999907 | .999776 | .999739 | .999716 | .999907 | .999907 | .999750 | .999907 |
| Dense | .999908 | .999853 | .999835 | .999829 | .999908 | .999908 | .999805 | .999907 |
| Rotated | .701920 | .941875 | .969378 | .977257 | .977257 | .977257 | .977648 | .972286 |

Start and Stop make the same decision at generation zero. The
following counts include every case, even when generation zero
wins. Rounds give the mean generation selected. Batches count the
distinct batches of candidates a rule needs to inspect, including
the one that causes it to stop. Validate always inspects 12.

| Group | Cases | Start and Stop kept zero | Start rounds / batches | Stop rounds / batches | Validate kept zero | Validate rounds |
|---|---:|---:|---:|---:|---:|---:|
| Aligned | 256 | 256 | 0 / 1 | 0 / 1 | 256 | 0 |
| Between | 192 | 0 | 12 / 12 | 11.80 / 11.88 | 2 | 7.71 |
| Added .025 | 192 | 117 | 4.69 / 5.30 | .44 / 1.44 | 180 | .07 |
| Added .075 | 192 | 14 | 11.13 / 11.20 | 1.77 / 2.77 | 97 | 1.03 |
| Added .20 | 192 | 0 | 12 / 12 | 4.79 / 5.74 | 17 | 2.72 |
| Square | 64 | 64 | 0 / 1 | 0 / 1 | 64 | 0 |
| Dense | 64 | 64 | 0 / 1 | 0 / 1 | 63 | .03 |
| Rotated | 64 | 0 | 12 / 12 | 12 / 12 | 0 | 8.88 |

Even a decision to stay put requires measuring 34 new activities on
all 4000 rows. For comparability this harness computes both complete
paths and evaluates each full-data proposal twice, once for the
diagnostic and once inside the unchanged growth step. No timing
comparison follows from the batch counts.

### Decisions

Use paired differences in $R^2$ with 90% Student intervals over 64
seed means. Each of Start, Stop and Validate kept every Aligned
fit, giving exact ties with Initial. The first statistic is shared
up to rounding across the four Aligned targets because the original
span absorbs each signal and the noise vectors differ only by a
scale factor. There were **zero false starts in 64 seeds**. A
zero-width interval on the observed ties cannot quantify future
risk.

| Between comparison | Mean difference | 90% interval |
|---|---:|---:|
| Start minus Initial | +.156006 | [+.148044, +.163968] |
| Stop minus Initial | +.155996 | [+.148035, +.163958] |
| Validate minus Initial | +.154467 | [+.146437, +.162497] |
| Start minus Twelve | 0 | [0, 0] |
| Stop minus Twelve | −.0000095 | [−.0000171, −.0000019] |
| Validate minus Twelve | −.001539 | [−.002009, −.001068] |
| Split minus Twelve | +.000232 | [−.000066, +.000531] |
| Validate minus Split | −.001771 | [−.002116, −.001426] |

**Start and Stop passed protection and retention.** Start chose
Twelve in all 192 Between cases. Stop ran all 12 rounds in 177,
giving up a small amount of accuracy within the .0005 tolerance.
Validate failed retention. Its loss was concentrated in the wave
family. The final snapshot of the very same split path scored
.996141 there versus .992052 for Validate. Withholding labels alone
does not explain the loss. This comparison evaluates the specific
two-standard-error choice among snapshots.

For the graded screen, the table gives **lower endpoints** of
paired 90% intervals in millionths of $R^2$. Each entry must exceed
−50. Each group averages the three corresponding families within
seed.

| Added | Start vs Initial | Start vs Twelve | Stop vs Initial | Stop vs Twelve | Validate vs Initial | Validate vs Twelve |
|---|---:|---:|---:|---:|---:|---:|
| .025 | +.76 | +80.93 | +24.77 | +100.98 | +2.38 | +77.60 |
| .075 | +635.85 | +2.11 | +635.62 | −5.57 | +563.31 | −84.76 |
| .20 | +5101.23 | 0 | +5025.44 | −92.05 | +4829.39 | −300.42 |

**Only Start passed the graded screen.** Stop improved on Start at
.025 by .00002199 [+.00001738, +.00002660]. At .20 it stopped after
4.79 rounds on average and lost .00007944 [−.00009205, −.00006683].
A failed batch can end the process while later rounds would still
improve prediction.

A descriptive check of the two endpoints explains why blanket
admission can still be costly. At .025, Twelve beat Initial in
48/192 cases. Start detected 47 of those but also chose Twelve in
28 cases that lost. At .075 it detected all 135 improvements and
chose Twelve in another 43 cases that lost. Of those 43, 40 were
waves. At .20 all 192 cases benefited and Start chose Twelve in
all of them. These use clean test scores only for interpretation.
Detecting a real missing component and deciding how much evolution
it warrants remain separate problems. The evidence covers one
layer with labeled replay, Gaussian noise and related synthetic
tasks. It leaves both replay reduction and depth open.

## Idea F competing for a second layer (2026-12-22, off-protocol)

The [design and commands](multilayer_rotated_axes.md#competing-for-a-second-layer-off-protocol-design)
were frozen at `3915a1b`. See `compose.json`, `compose.log`,
`compose_summary.py`, `check_compose.py` and `check_compose_prune.py`
in the [pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/).

### What competes

Every population has 34 neurons. In the two-layer option, 17 of
those neurons remain available throughout. A joint ridge decoder
on these 17 predicts the target from the first 1000 noisy examples.
The learner can feed this prediction into a new neuron alongside
a projection of the raw input. **Whole** forwards the centered
prediction. **Parts** randomly flips signs on the four activation
types' contributions before adding them. Both use the same fitted
decoder. **Null Whole** and **Null Parts** fit it to permuted labels.

The remaining 3000 examples drive mutation, selection and the
analytic final readout on all 34 activities. Round one offers
34 ordinary mutations. In each of 11 further rounds, 17 ordinary
and 17 composed candidates compete for the 17 replaceable slots.
OBS scores account for all 34 survivors and 34 proposals together.
The protected neurons have direct connections to the final readout
as well as feeding the prefix decoder. The deployed model evaluates
each of them once. Membership in the final population and accuracy
on 32000 clean test examples are separate outcomes.

**Locked** has the same protected neurons and selection examples
with all 408 proposals flat. **Free3** makes every neuron replaceable
on the same 3000 examples. **Free** also uses the first 1000 examples
for selection and readout. **Initial** fits the unmodified population
on all 4000. A separate diagnostic removes the connection to the
prefix prediction from each selected neuron, restores its raw
template and refits the output on the same 3000 examples. A
population may depend on its connections even if a separate flat
search achieves better accuracy.

All tasks use the same kind of 3D Gaussian inputs and training noise
as the preceding pilot. The four added links are a sine, shifted
absolute value, cosine and a sum with a product interaction. **Shared**
builds their hidden inputs from the 17 protected neurons with unknown
weights. **Rotated** applies the same functions after a common unknown
orthogonal rotation of the inputs. These are paired synthetic tests
of a supplied opportunity to use depth. They leave the identity of
the protected neurons and the maximum depth fixed.

### Prediction

All 1152 rows were eligible, covering 18 tasks on 64 fresh seeds
(1416–1479). The log and all dataset hashes matched. Replaying the
first and last seeds reproduced all fields except elapsed time.
The run used four CPU workers with two threads each in float64.
The table gives mean clean test $R^2$ after 12 rounds, without
the start check. Initial has no turnover. Rotated mixture is the
older single-layer control, distinct from the four Rotated links.

| Target | Initial | Free | Free3 | Locked | Whole | Null Whole | Parts | Null Parts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared | .64345 | .85806 | .85074 | .82892 | .85068 | .81636 | .85651 | .82325 |
| Rotated | .55404 | .84253 | .83536 | .79975 | .78525 | .77808 | .78835 | .78499 |
| Aligned | .99992 | .99975 | .99966 | .99974 | .99973 | .99973 | .99973 | .99973 |
| Between | .84108 | .99629 | .99571 | .99410 | .99067 | .99094 | .99066 | .99092 |
| Square | .99992 | .99973 | .99963 | .99972 | .99971 | .99971 | .99971 | .99970 |
| Dense | .99992 | .99983 | .99978 | .99982 | .99982 | .99982 | .99981 | .99981 |
| Bend at zero | .90561 | .99686 | .99646 | .99510 | .99243 | .99271 | .99297 | .99239 |
| Intermediate wave | .97291 | .99586 | .99558 | .99368 | .99197 | .99158 | .99191 | .99139 |
| Peak at zero | .64471 | .99615 | .99510 | .99353 | .98762 | .98853 | .98709 | .98898 |
| Rotated mixture | .72791 | .97938 | .97851 | .96650 | .95278 | .95176 | .95503 | .95438 |
| Shared sine | .65550 | .83141 | .82387 | .80697 | .87381 | .79543 | .85364 | .80299 |
| Shared fold | .69232 | .90422 | .89788 | .87934 | .89206 | .87143 | .89735 | .87544 |
| Shared cosine | .44434 | .75875 | .74974 | .70700 | .70239 | .69176 | .71390 | .70402 |
| Shared pair | .78164 | .93786 | .93149 | .92238 | .93447 | .90681 | .96117 | .91055 |
| Rotated sine | .54303 | .82018 | .81017 | .78494 | .78113 | .76657 | .77744 | .77433 |
| Rotated fold | .61717 | .88961 | .88531 | .85396 | .83861 | .83634 | .84389 | .84165 |
| Rotated cosine | .41485 | .75685 | .74560 | .69538 | .67277 | .66572 | .68124 | .67708 |
| Rotated pair | .64112 | .90350 | .90034 | .86472 | .84848 | .84369 | .85082 | .84687 |

### Paired decisions

These are differences in test $R^2$ with two-sided 90% Student
intervals over the 64 seed means. Within seed the four links in
each new group get equal weight, as do the three Between targets.
These exploratory comparisons have no multiplicity correction.

| Difference | Shared | Rotated | Between |
|---|---:|---:|---:|
| Free3 minus Free | −0.00732 [−0.00961, −0.00502] | −0.00718 [−0.01019, −0.00417] | −0.00058 [−0.00091, −0.00026] |
| Locked minus Free3 | −0.02182 [−0.02471, −0.01893] | −0.03561 [−0.03949, −0.03172] | −0.00161 [−0.00197, −0.00124] |
| Whole minus Locked | +0.02176 [+0.01735, +0.02616] | −0.01450 [−0.01793, −0.01107] | −0.00343 [−0.00409, −0.00278] |
| Whole minus Null Whole | +0.03432 [+0.02960, +0.03904] | +0.00717 [+0.00425, +0.01009] | −0.00027 [−0.00079, +0.00025] |
| Whole minus Free | −0.00738 [−0.01182, −0.00294] | −0.05729 [−0.06270, −0.05187] | −0.00562 [−0.00636, −0.00488] |
| Parts minus Locked | +0.02759 [+0.02263, +0.03255] | −0.01140 [−0.01474, −0.00806] | −0.00345 [−0.00415, −0.00275] |
| Parts minus Null Parts | +0.03326 [+0.02865, +0.03787] | +0.00337 [+0.00070, +0.00603] | −0.00026 [−0.00085, +0.00033] |
| Parts minus Free | −0.00155 [−0.00598, +0.00288] | −0.05418 [−0.05909, −0.04927] | −0.00563 [−0.00650, −0.00477] |
| Parts minus Whole | +0.00583 [+0.00282, +0.00884] | +0.00310 [+0.00037, +0.00584] | −0.00001 [−0.00064, +0.00061] |
| Whole minus Plain Whole | +0.08477 [+0.07779, +0.09175] | +0.04034 [+0.03715, +0.04353] | +0.00062 [+0.00044, +0.00080] |
| Parts minus Plain Parts | +0.10908 [+0.10087, +0.11728] | +0.05021 [+0.04605, +0.05438] | +0.00116 [+0.00093, +0.00140] |

**Shared passed the supervised contribution screen for both
methods.** Both beat Locked and their respective permuted controls.
Parts improved on Whole. Neither demonstrated an advantage over
Free. For Parts the interval against Free spans zero. On this
favorable problem the measured cost of locking 17 neurons was
.02182, with another .00732 lost by using fewer examples for
selection. Parts gained .02759 over Locked, nearly covering both.

**Rotated failed both the supervised and budget screens.**
Both approaches beat their permuted controls, but fell behind
Locked. Parts again improved on Whole. Free beat each method
in all 64 four-link seed averages. Locking 17 neurons already
cost .03561 against Free3. Allocating half the later proposal
slots to composition cost Parts a further .01140 against Locked.
The overlapping inputs to the teacher changed orientation together,
so these comparisons do not isolate the effects of any one feature.

**Between passed the −.01 transfer tolerance for both methods.**
Free still led by about .0056, a substantial fraction of the
remaining error. Neither method improved clearly on its permuted
control. The original rotated mixture also favored Free.

Two per-link observations help interpret the group means. With the
shared sine, Whole beat Free on 53/64 seeds by a mean .04240.
With the shared pair, Parts beat Free on 55/64 seeds by .02330
and beat Whole on 61/64. The teacher partitions the activation
types in exactly the way that signed mixtures can regroup. This
built-in alignment makes the pair a favorable test. The shifted
fold and cosine still favored Free, as did every rotated link
on average. These descriptive contrasts do not identify a strategy
for choosing a model on a future task.

### Are the connections doing work?

Each routing column gives the count of populations with at least
one composed neuron and the mean number of composed neurons across
all populations. The last two columns give test $R^2$ after removing
those connections and refitting. All values use the unguarded paths.

| Target | Cases | Whole | Null Whole | Parts | Null Parts | Plain Whole | Plain Parts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared | 256 | 256 / 7.49 | 249 / 4.08 | 256 / 8.56 | 255 / 5.86 | .76591 | .74744 |
| Rotated | 256 | 256 / 5.74 | 250 / 3.84 | 256 / 6.28 | 255 / 4.96 | .74491 | .73814 |
| Aligned | 256 | 254 / 5.11 | 255 / 5.05 | 254 / 4.99 | 254 / 5.11 | .99980 | .99980 |
| Between | 192 | 179 / 2.90 | 163 / 2.29 | 184 / 3.44 | 178 / 2.55 | .99005 | .98949 |

Both routing methods passed the dependence screen for Shared and
Rotated. Removing routes from Parts hurt all 256 Shared cases and
254/256 Rotated cases. Even the weaker Rotated models therefore
use their connections. A stronger flat population can nevertheless
be found by spending those proposals on raw inputs throughout.
In contrast, the Aligned fits routinely retained composed neurons
when forced to evolve, even though removing routes improved the
group means. Survival alone is a poor reason to conclude that a
second layer helps.

### Starting check

As a secondary analysis, use Initial whenever the first batch
of plain mutations fails the preliminary test on 3000 rows.
The table counts cases with a start, distinct seeds with any start
and mean batches inspected, including a rejected first batch.
Scores give guarded mean test $R^2$.

| Target | Cases | Starts | Seeds | Batches | Locked | Whole | Parts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared | 256 | 256 | 64 | 12 | .82892 | .85068 | .85651 |
| Rotated | 256 | 256 | 64 | 12 | .79975 | .78525 | .78835 |
| Aligned | 256 | 0 | 0 | 1 | .99992 | .99992 | .99992 |
| Between | 192 | 192 | 64 | 12 | .99410 | .99067 | .99066 |

The guard kept Initial in every Aligned case, zero false starts
over 64 seeds with shared noise. Both methods tied Initial there
exactly. It also kept Initial for Square and Dense, and started
on all cases of the original rotated mixture. All four added links
in both orientations triggered turnover. Thus the check for residual
signal alone cannot decide which kind of proposal to use.

### Interpretation

The experiment establishes useful connections in particular
favorable settings. It gives no general depth advantage at a
common neuron budget. Protecting half of an arbitrary population
before learning which features matter is expensive. A natural next
comparison is to let flat turnover choose the features first and
only then offer composition. Keep a flat continuation from the
same checkpoint. Account for every parent, split, candidate and
replay. The present experiment matches neither elapsed time nor
the number of stored coefficients across methods.

## Idea F composing after turnover (2026-12-22, off-protocol)

The [conditional design](multilayer_rotated_axes.md#composing-after-turnover-off-protocol-design)
and implementation were frozen at `d1dd075`. See the
[archives](../results/ml_gate/pilots/2026-12-21_rotated/survivors/),
`survivors.log` and `survivor_summary.py` in the
[pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/).

### What a second layer has to earn

Four rounds of flat mutation on 1000 examples produce 34 survivors
per target. Rank them by nested OBS pruning and keep all 34.
**Checkpoint** refits the readout on the other 3000 examples.
**Continue** spends eight more rounds on those examples with all
neurons replaceable. **Locked** keeps the highest ranked parents
throughout those eight rounds. Both offer only flat proposals.

With those same parents protected, **Parts** uses half the remaining
proposal slots for neurons that mix a raw projection with a signed
sum of four contributions to the prefix prediction, one per
activation type. **Whole** uses their sum without sign changes.
**Null Parts** shuffles the labels for the prefix decoder only.
It still uses the same supervised discovery. **Plain Parts** removes
the routes from the selected model and refits the output.

**Free** uses all 4000 examples on all 12 flat rounds. **Initial**
fits the original neurons on those examples without turnover.
All 12-round paths spend 408 proposals at width 34. Free uses
48000 training row visits during proposal rounds, the others
28000. These counts exclude fits outside those rounds and
the extra decoder on the protected parents. There was no start
guard. Shared and Rotated used the previous teacher construction
with fresh directions, weights and rotation for each seed.
The Shared learner can lose the very neurons that generate
its hidden variables.

Each stage covers all 18 tasks on 64 fresh seeds with four CPU
workers and two threads per worker. Tables give clean test
$R^2$ on 32000 examples. Intervals use paired seed averages and
two-sided 90% Student bounds with no multiplicity correction.
Rotated averages four links with unknown input directions. The
older rotated mixture is a separate single-layer control.

All 2304 rows were eligible. Reconstructing the inputs and targets
matched all data hashes and noise scales. Independent calculations
matched the branch decisions and their paired intervals. Replaying
seeds 1480 and 1544 matched every field except elapsed time.

### First stage, seeds 1480–1543

On Rotated, protecting 17 survivors cost .01595 against Continue.
Parts won back .00425, beating both Locked and Null Parts. It
lost to Continue and Free, winning just 7/64 seed averages
against each. Shared also showed a gain over Locked, with an
inconclusive difference against Continue. The rule therefore
launched the smaller parent set and repeated the 17-parent
comparison on the same fresh draws.

| Group | Initial | Free | Checkpoint | Continue | Locked | Whole | Parts | Null Parts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | .64110 | .85906 | .79748 | .85192 | .83957 | .84891 | .85046 | .84026 |
| Rotated | .56301 | .84448 | .76146 | .83753 | .82158 | .82402 | .82582 | .81992 |
| Aligned | .99991 | .99974 | .99982 | .99967 | .99970 | .99970 | .99969 | .99969 |
| Between | .84800 | .99643 | .98800 | .99584 | .99541 | .99416 | .99426 | .99413 |
| square | .99991 | .99972 | .99976 | .99966 | .99971 | .99970 | .99970 | .99970 |
| dense | .99991 | .99983 | .99956 | .99963 | .99963 | .99961 | .99961 | .99961 |
| rotated mixture | .69091 | .97758 | .93607 | .97667 | .97224 | .96883 | .97004 | .96685 |

| Contrast | Shared | Rotated | Between |
| --- | ---: | ---: | ---: |
| Continue − Free | −.00713 [−.00970, −.00457] | −.00695 [−.00992, −.00397] | −.00059 [−.00087, −.00032] |
| Locked 17 − Continue | −.01235 [−.01473, −.00997] | −.01595 [−.01859, −.01332] | −.00043 [−.00064, −.00022] |
| Parts 17 − Locked | .01089 [.00839, .01338] | .00425 [.00193, .00656] | −.00115 [−.00140, −.00090] |
| Parts 17 − Null Parts | .01020 [.00809, .01231] | .00590 [.00333, .00847] | .00013 [−.00010, .00035] |
| Parts 17 − Continue | −.00146 [−.00367, .00075] | −.01171 [−.01399, −.00943] | −.00158 [−.00187, −.00128] |
| Parts 17 − Free | −.00859 [−.01147, −.00572] | −.01865 [−.02233, −.01498] | −.00217 [−.00251, −.00183] |
| Parts 17 − Whole | .00156 [−.00031, .00343] | .00180 [−.00033, .00393] | .00010 [−.00010, .00030] |
| Parts 17 − Plain Parts | .04563 [.04232, .04893] | .04324 [.04002, .04646] | .00107 [.00092, .00123] |

### Paired comparison, seeds 1544–1607

With 17 parents the gain over Locked repeated, as did the loss
against Continue and Free. Reducing the protected set to four
improved Rotated by .00559 for Parts and .01134 for Locked.
The contribution of routing relative to Locked **fell** by .00576.
Freeing slots helped the flat search more than the two-layer one.

With four parents, Parts still beat Null Parts. Its differences
from Locked and Continue on Rotated were inconclusive. Against
Free the gap was −.01024. **Neither size passed.** The workflow
stopped without launching the conditional confirmation.

The first table protects 17 neurons and the second protects four.
The first four score columns are the same models in both.

| Group | Initial | Free | Checkpoint | Continue | Locked | Whole | Parts | Null Parts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | .65205 | .86592 | .79972 | .85609 | .84665 | .85433 | .85351 | .84587 |
| Rotated | .57184 | .85205 | .76989 | .84245 | .82949 | .83253 | .83622 | .82873 |
| Aligned | .99991 | .99974 | .99983 | .99968 | .99970 | .99970 | .99970 | .99969 |
| Between | .83127 | .99623 | .98462 | .99581 | .99517 | .99357 | .99342 | .99343 |
| square | .99991 | .99972 | .99978 | .99965 | .99971 | .99971 | .99970 | .99970 |
| dense | .99991 | .99983 | .99960 | .99963 | .99964 | .99962 | .99962 | .99962 |
| rotated mixture | .70643 | .97790 | .93769 | .97753 | .97286 | .96863 | .96905 | .96791 |

| Group | Initial | Free | Checkpoint | Continue | Locked | Whole | Parts | Null Parts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | .65205 | .86592 | .79972 | .85609 | .85461 | .85677 | .85873 | .85329 |
| Rotated | .57184 | .85205 | .76989 | .84245 | .84083 | .84033 | .84181 | .83701 |
| Aligned | .99991 | .99974 | .99983 | .99968 | .99968 | .99967 | .99967 | .99967 |
| Between | .83127 | .99623 | .98462 | .99581 | .99569 | .99389 | .99386 | .99402 |
| square | .99991 | .99972 | .99978 | .99965 | .99965 | .99963 | .99964 | .99964 |
| dense | .99991 | .99983 | .99960 | .99963 | .99963 | .99962 | .99961 | .99962 |
| rotated mixture | .70643 | .97790 | .93769 | .97753 | .97713 | .97164 | .97190 | .97234 |

| Contrast | Shared | Rotated | Between |
| --- | ---: | ---: | ---: |
| Continue − Free | −.00983 [−.01263, −.00703] | −.00960 [−.01283, −.00636] | −.00042 [−.00065, −.00019] |
| Locked 17 − Continue | −.00943 [−.01137, −.00750] | −.01296 [−.01542, −.01051] | −.00064 [−.00088, −.00040] |
| Parts 17 − Locked | .00685 [.00461, .00910] | .00673 [.00383, .00964] | −.00175 [−.00206, −.00144] |
| Parts 17 − Null Parts | .00764 [.00548, .00980] | .00750 [.00535, .00965] | −.00001 [−.00028, .00027] |
| Parts 17 − Continue | −.00258 [−.00492, −.00024] | −.00623 [−.00929, −.00317] | −.00239 [−.00276, −.00202] |
| Parts 17 − Free | −.01241 [−.01528, −.00954] | −.01582 [−.01891, −.01274] | −.00281 [−.00325, −.00237] |
| Parts 17 − Whole | −.00082 [−.00258, .00094] | .00369 [.00165, .00574] | −.00015 [−.00044, .00013] |
| Parts 17 − Plain Parts | .04421 [.04090, .04752] | .04457 [.04131, .04784] | .00109 [.00087, .00130] |
| Locked 4 − Continue | −.00148 [−.00322, .00026] | −.00162 [−.00372, .00048] | −.00012 [−.00030, .00006] |
| Parts 4 − Locked | .00412 [.00229, .00596] | .00098 [−.00150, .00345] | −.00182 [−.00214, −.00151] |
| Parts 4 − Null Parts | .00544 [.00329, .00759] | .00480 [.00272, .00688] | −.00016 [−.00038, .00006] |
| Parts 4 − Continue | .00264 [.00041, .00487] | −.00064 [−.00342, .00213] | −.00195 [−.00229, −.00160] |
| Parts 4 − Free | −.00719 [−.01014, −.00424] | −.01024 [−.01286, −.00762] | −.00236 [−.00280, −.00193] |
| Parts 4 − Whole | .00195 [.00013, .00378] | .00147 [−.00076, .00371] | −.00002 [−.00022, .00018] |
| Parts 4 − Plain Parts | .05165 [.04752, .05578] | .05021 [.04654, .05388] | .00114 [.00091, .00137] |
| Locked 4 − Locked 17 | .00795 [.00595, .00995] | .01134 [.00917, .01352] | .00052 [.00029, .00075] |
| Parts 4 − Parts 17 | .00522 [.00310, .00734] | .00559 [.00322, .00795] | .00045 [.00017, .00072] |
| (Parts − Locked) 4 − 17 | −.00273 [−.00539, −.00007] | −.00576 [−.00842, −.00309] | −.00008 [−.00039, .00024] |

Shared with four parents was the one case where Parts beat
Continue at group level. The mean gain was .00264 and the gap
to Free remained negative. All tested settings cleared the −.01
Between tolerance against Free despite a small loss on each panel.
The unguarded paths again lost a little on Aligned. The advantage
of Parts over Whole varied by group and stage. Removing the routes
and refitting the raw survivors consistently hurt both Shared and
Rotated. The models used what they learned.

### What information traveled forward?

The following probes use the true hidden values **only after**
the models are frozen. Fit a linear readout on calibration inputs,
then measure clean test $R^2$ for the hidden variable or the mean
for the two variables in the pair. Bank uses all 34 checkpoint
activities. Core uses the protected activities. Parts uses four
contributions to the joint prefix prediction, Whole their sum.
The last four columns measure linear access to hidden variables,
a different outcome from accuracy on the task. Route counts refer
to Parts and include every seed and link. Each panel gives the
group means followed by individual links with probes for 17 parents.

**First stage**

| Group | Parents | Using routes | Mean routed | Bank | Core | Parts | Whole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 17 | 256/256 | 7.23047 | .95174 | .87040 | .57207 | .34368 |
| Rotated | 17 | 256/256 | 7.07031 | .90159 | .80395 | .52529 | .32163 |

| Link | Free | Continue | Parts 17 | Bank probe | Core probe | Parts probe | Whole probe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared sin | .83324 | .82145 | .83536 | .95806 | .88693 | .69247 | .56059 |
| Shared fold | .89469 | .89414 | .88640 | .95690 | .89222 | .67273 | .40070 |
| Shared cos | .76804 | .75765 | .75017 | .92195 | .80213 | .32602 | .04267 |
| Shared pair | .94026 | .93443 | .92992 | .97004 | .90033 | .59705 | .37075 |
| Rotated sin | .82343 | .81459 | .81240 | .90240 | .81383 | .63987 | .51674 |
| Rotated fold | .88481 | .87936 | .86574 | .90863 | .83229 | .60983 | .38067 |
| Rotated cos | .75817 | .74723 | .73112 | .88892 | .75287 | .31391 | .04065 |
| Rotated pair | .91150 | .90894 | .89403 | .90640 | .81680 | .53754 | .34846 |

**Paired comparison**

| Group | Parents | Using routes | Mean routed | Bank | Core | Parts | Whole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 17 | 256/256 | 7.13672 | .95189 | .87257 | .56007 | .33768 |
| Shared | 4 | 255/256 | 9.66406 | .95189 | .52048 | .43164 | .31907 |
| Rotated | 17 | 255/256 | 7.46875 | .90249 | .81028 | .51288 | .31548 |
| Rotated | 4 | 256/256 | 10.22656 | .90249 | .45509 | .37740 | .29375 |

| Link | Free | Continue | Parts 17 | Parts 4 | Bank probe | Core probe | Parts probe | Whole probe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared sin | .83887 | .83162 | .83635 | .84011 | .95684 | .88563 | .67012 | .54270 |
| Shared fold | .90876 | .89868 | .89410 | .89994 | .95491 | .88630 | .65013 | .41221 |
| Shared cos | .77308 | .75583 | .75137 | .75871 | .92666 | .81315 | .30313 | .03464 |
| Shared pair | .94296 | .93823 | .93221 | .93615 | .96915 | .90520 | .61689 | .36118 |
| Rotated sin | .82802 | .82168 | .82156 | .82620 | .90596 | .81982 | .62392 | .50105 |
| Rotated fold | .89729 | .89015 | .88500 | .88876 | .91327 | .83467 | .60705 | .38859 |
| Rotated cos | .76832 | .75016 | .74659 | .75293 | .87721 | .75697 | .28569 | .03590 |
| Rotated pair | .91456 | .90781 | .89174 | .89935 | .91354 | .82966 | .53486 | .33636 |

The rotated cosine illustrates the distinction. In the second
stage the 17 parents supported .75697 for the hidden variable.
The four contributions supported .28569 and the prediction alone
.03590. A cosine can predict well without preserving the sign of
its argument. The result measures what a *linear* observer can
recover and does not establish why prediction fell short. Indeed,
using four parents improved the average final prediction on Rotated
while reducing linear access to the hidden variables.

**Post hoc reference.** After seeing the first stage, we also
measured the original 34 neurons and their original even subset
of 17. This checks how much was already available from the start.
Run `python "$p/initial_latents.py" "$p"/survivors/{first,sparse}.json`
with the same environment. These additional contrasts had no
role in the conditional run.

| Rotated | Original 34 | Checkpoint minus original | Original even 17 | Selected 17 minus even |
|---|---:|---:|---:|---:|
| First | .84127 | .06032 [.04881, .07183] | .70825 | .09570 [.07476, .11664] |
| Paired comparison | .85001 | .05249 [.04028, .06469] | .72569 | .08460 [.06422, .10497] |

The full bank improved on 59/64 and 57/64 Rotated seed averages.
A substantial part of the signal was present from the start.
Evolution made more of it linearly accessible. The comparison of
17 neurons combines evolution and ranking. Shared began with nearly
perfect access by construction and lost some in every seed average.

### Decision

Keep unrestricted flat turnover as the accuracy benchmark. The
17-parent result shows that a prefix prediction can help even
after rotation when the parents must be kept anyway. The costs of
protecting a fixed set and splitting the data remain material.
The gap between Continue and Free also includes different search
histories, ordering and replay counts.

A focused next test would let a mutation read one existing
activity directly, keep that parent only while a surviving child
uses it, and spend all 12 rounds on all 4000 examples. Compare
with flat mutation and charge every dependency and proposal.
This would test a simpler way to spend the same population on
depth. Keep decoded predictions available for comparison.

## Idea F direct activity as a mutation (2026-12-22, off-protocol)

The [design](multilayer_rotated_axes.md#direct-activity-as-a-mutation-off-protocol-design)
and implementation were frozen at `f6b07af`. See the
[archives](../results/ml_gate/pilots/2026-12-21_rotated/direct/),
`direct.log` and `graph_summary.py` in the
[pilot directory](../results/ml_gate/pilots/2026-12-21_rotated/).
The driver completed two stages without deviations. Each contains
64 seeds × 18 tasks. Source and data hashes, the decision path
and one exact replay per stage excluding timing were verified.

**Free** offers 34 ordinary Gain mutations per round. **Shallow**
lets a mutation read one ordinary neuron's standardized activity
alongside its raw input. **Recursive** lets it read any surviving
neuron. Parents remain available to the output and become
replaceable when their last child disappears. Every evolving arm keeps 34
neurons and uses all 4000 training examples for all 12 rounds.
The first round is ordinary. Numbers below count proposals with
an extra input in each subsequent round. In the archives suffix
`_2` means 17 and `_6` means six (the stride between slots).

### Prediction and decisions

Mean clean test $R^2$ over equally weighted seeds and tasks
within group. The first stage used seeds 1672–1735. The second
used 1736–1799 for a paired comparison of both proposal counts.

| Stage | Group | Free | Shallow 17 | Recursive 17 | Shallow 6 | Recursive 6 |
|---|---|---:|---:|---:|---:|---:|
| First | Rotated | .85188 | .84504 | .84251 | — | — |
| First | Shared | .86469 | .86130 | .85790 | — | — |
| First | Between | .99644 | .99469 | .99456 | — | — |
| First | Aligned | .99974 | .99974 | .99974 | — | — |
| Second | Rotated | .85071 | .84271 | .84251 | .84813 | .84694 |
| Second | Shared | .86248 | .86039 | .85824 | .86229 | .86181 |
| Second | Between | .99674 | .99459 | .99421 | .99621 | .99615 |
| Second | Aligned | .99974 | .99974 | .99974 | .99974 | .99974 |

Each entry gives Recursive minus
the listed comparator. Brackets give two-sided 90% Student
intervals on the 64 within-seed means.

| Stage, proposals | Rotated vs Free | Between vs Free | Rotated vs Shallow |
|---|---:|---:|---:|
| First, 17 | −.00937 [−.01179, −.00695] | −.00188 [−.00222, −.00155] | −.00253 [−.00507, +.00001] |
| Second, 17 | −.00820 [−.01109, −.00531] | −.00253 [−.00299, −.00207] | −.00020 [−.00242, +.00201] |
| Second, 6 | −.00376 [−.00620, −.00133] | −.00059 [−.00080, −.00037] | −.00119 [−.00380, +.00143] |

All cleared the −.01 Between tolerance. All missed the required
positive lower endpoint on Rotated. The first failure triggered
the paired comparison. Six improved Rotated over 17 by .00443
[.00222, .00665] on the same seeds, winning 43/64. It still lost
to Free on average on each of sine, fold, cosine and pair. The
driver stopped without confirmation. Shallow with six was
inconclusive against Free at −.00258 [−.00538, +.00022].

### What survived on Rotated?

Means over 256 fitted Recursive networks per stage and setting.
Depth counts extra edges from an ordinary activity. The last
column gives the loss in test $R^2$ from stripping every edge
and refitting the raw templates' decoder on training data.

| Stage, proposals | Routed neurons | Distinct parents | Neurons at depth ≥2 | Mean max depth | Networks reaching depth ≥2 | Loss after stripping |
|---|---:|---:|---:|---:|---:|---:|
| First, 17 | 11.48 | 9.73 | 2.56 | 2.16 | 86.7% | .07587 |
| Second, 17 | 11.70 | 9.79 | 2.75 | 2.21 | 89.8% | .07736 |
| Second, 6 | 4.34 | 4.08 | .38 | 1.31 | 29.7% | .03328 |

Removing the edges hurt all 64 seed averages in each comparison.
The selected networks relied on those edges. A fresh population
using only ordinary proposals still predicted better. This
distinction matters when judging composition by ablation alone.

**Post hoc training check.** Was the deficit visible during
fitting? On each Rotated task compute
$100(J_{\mathrm{Recursive}}/J_{\mathrm{Free}}-1)$ from the archived
`train_objective` values and average the four percentages within
seed. Positive values mean higher penalized training error.
With 17 proposals it averaged +10.5% and +10.3% across the two
stages (higher on 62 and 60 of 64 seeds). With six it averaged
+3.9% (43/64). This check had no role in the decision. The
deficit was already present on the training objective. The
experiment cannot separate weaker proposals, displaced ordinary
mutations and constraints on deletion.

### Decision

Keep Free as the benchmark. Stop varying the fraction of random
links for now. A useful next comparison would freeze the same
flat population at several ages and ask what one more neuron
can add. Offer the same raw templates alone, with a single
activity, or with a decoded prediction. Measure marginal value
before any deletion and score the training-selected additions
on fresh examples. This separates proposal quality from the
cost of maintaining dependencies in a population of fixed width.

## Idea F one extra neuron before pruning (2026-12-22, off protocol)

[Design and commands](multilayer_rotated_axes.md#one-extra-neuron-at-a-frozen-population-off-protocol)
frozen at `be524af`. Under `results/ml_gate/pilots/2026-12-21_rotated/`,
see `additions/{first,repeat}.json`, `additions.log` and
`addition_summary.py`. Both panels contain 64 seeds × 20 tasks
with three checkpoints per row. The gate identity is
`722816f2433ab2fe9c5347d638cdaf72367580d5`. A separate audit
regenerated data hashes for all seeds, checked source hashes and
branch decisions and replayed seeds 1864 and 1928 exactly except
timing. A quoting error interrupted the watcher. The single
runner continued without restart. No design deviations.

### Can an extra input improve a single addition?

Yes on the four Rotated links after ordinary evolution. At each
age, each arm selected the best one of 34 matched templates on
noisy training data, then refit the output. No deletion. Changes
below are mean clean test $R^2$ relative to the frozen 34 neurons.

| Seeds | Rounds | Frozen score | Raw | Single activity | Whole prediction | Signed parts | Null whole | Null parts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1864–1927 | 0 | .577570 | +.044344 | +.038509 | +.042364 | +.044251 | +.022852 | +.032499 |
| | 4 | .791244 | +.006496 | +.007549 | +.017130 | +.011144 | +.004539 | +.006765 |
| | 12 | .851874 | +.002847 | +.003672 | +.009644 | +.005822 | +.002437 | +.003336 |
| 1928–1991 | 0 | .550335 | +.044097 | +.038428 | +.048846 | +.049261 | +.023117 | +.032623 |
| | 4 | .776725 | +.007298 | +.008168 | +.016952 | +.011012 | +.004680 | +.006436 |
| | 12 | .838276 | +.003258 | +.003760 | +.010749 | +.006192 | +.002745 | +.003439 |

The registered comparisons average ages 4 and 12 and all four
links within seed. Brackets are paired two-sided 90% Student
intervals across 64 such means. Wins count positive seed means.

| Difference | First [interval] | Wins | Repeat [interval] | Wins |
|---|---:|---:|---:|---:|
| Single − Raw | +.000939 [.000525, .001353] | 42 | +.000686 [.000305, .001066] | 40 |
| Whole − Raw | +.008716 [.007799, .009632] | 63 | +.008572 [.007534, .009610] | 63 |
| Whole − Null Whole | +.009899 [.008996, .010801] | 64 | +.010138 [.009161, .011116] | 63 |
| Parts − Raw | +.003812 [.003164, .004459] | 61 | +.003324 [.002499, .004149] | 57 |
| Parts − Null Parts | +.003432 [.002762, .004103] | 59 | +.003664 [.002856, .004472] | 59 |

**Decision.** All three routes passed, triggering the independent
repeat. All three passed again. Stop as planned without testing
half angles. Whole had the largest mean gain. It improved on the
frozen fit by .013387 and .013851 against .004671 and .005278 for
Raw, averaged over the decision cells. Its advantage over Raw
was largest on cosine and sine and positive on average on all
four links on each panel. The effect depends on the task and age.
Whole trailed Raw on the three Between tasks at every age on
both panels. Adding any neuron slightly hurt Aligned on average.
The nulls permute intermediate labels after the bank is learned.

This isolates the value of one training-selected addition at
width 35. It does not explain how much of the earlier fixed-width
deficit came from protecting parents, displacing ordinary mutations
or making several additions together. Single, the closest analogue
to the preceding graph experiment, gave the smallest advantage.

### A hard case with a small known solution

For Rings, a periodic function of standardized squared radius $h$
is the entire target. Visible Rings adds $h$ directly. Compare
the original 34-neuron trajectory after 12 rounds, one extra
neuron from Whole, and separate diagnostic architectures. Oracle
uses the supplied exact four-neuron composition. Index fits a
quadratic prediction and feeds it through 28 periodic features,
refitting all 34 outputs. Shuffle permutes only the first fit's
labels. Alignment is squared correlation of that unpermuted first
prediction with $h$ on test data. All remaining columns report
mean test $R^2$.

| Task | Panel | Flat | +1 Whole score | Quadratic | Index | Shuffle | Oracle | Alignment |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Rings | First | .21207 | .22545 | .00481 | .18805 | −.72561 | .99999 | .84616 |
| Rings | Repeat | .21048 | .22692 | .00508 | .09878 | −1.51392 | .99999 | .82937 |
| Visible Rings | First | .56349 | .62968 | .45174 | .94900 | −.10249 | .99999 | .99840 |
| Visible Rings | Repeat | .55979 | .62276 | .45098 | .93110 | −.23209 | .99999 | .99830 |

**Post hoc checks.** On Visible Rings, Index beat Flat on 63/64
seeds per panel with medians .97161 and .96821. On Rings the
corresponding counts were 37 and 33. The medians were .25453
and .21227, with minima −1.94917 and −2.24060. Shuffle reached
−21.51120 on one repeat seed. Negative scores include all
failures. A good mean alignment can coexist with poor prediction
through an oscillatory link.

The first quadratic fit predicted Visible Rings less accurately
than the flat population, yet closely tracked the variable needed
by the next layer. A useful intermediate representation can be
a mediocre stand-alone predictor. This architecture was designed
for the challenge. Visibility also changes the target variance
and absolute noise. Neither the failure of every shallow model
nor automatic discovery of the architecture follows.

**Next question.** Can training data identify a useful intermediate
prediction among several simple choices? Compare the full prediction
with predictions restricted to feature groups under the same outer
map and neuron budget, with a training-only selection criterion.
Keep both shell tasks and add unknown quadratic forms. Preserve
the separate question of whether repeated additions justify the
cost of keeping their inputs.

## Idea F choosing what to pass forward (2026-12-23, off protocol)

[Design and commands](multilayer_rotated_axes.md#choosing-what-to-pass-forward-off-protocol)
frozen at `b0bc9f3`. See `forward/{first,repeat,abs}.json`,
`forward.log` and `forward_summary.py` under
`results/ml_gate/pilots/2026-12-21_rotated/`. Each panel contains
64 seeds × 50 tasks. Gate identity
`722816f2433ab2fe9c5347d638cdaf72367580d5`. The separate audit
checked source hashes, regenerated all data hashes, checked
validation choices and decisions and reproduced seeds 2056, 2120
and 2184 exactly apart from timing. No design deviations. The
post hoc diagnostics were added to the summary after the run.

### Does the best first prediction make the best input?

Fit five predictions of the target on 3000 examples, each followed
by its own nonlinear decoder of the predicted scalar. On 1000
other training examples, Now picks the group with the least
first-stage error. Next picks the group with the least second-stage
error. Both use that group's second predictor for the final answer.
The candidates and fit data are identical. All figures below are
mean clean test $R^2$ unless indicated.

| Panel | Now first | Next first | Now final | Next final | Whole final | Flat | Shuffle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fourier, 2056–2119 | .50737 | .44894 | .61960 | .68533 | .60578 | .56359 | .20143 |
| Fourier, 2120–2183 | .50704 | .45108 | .61417 | .68180 | .60390 | .56074 | .20058 |
| Absolute value, 2184–2247 | .50591 | .44977 | .62528 | .69039 | .60829 | .56071 | .20286 |

Next sacrificed immediate accuracy and improved the final answer
on average. Whole was the best fixed group on every panel. On
the repeat, Now chose Whole on 2118 of 2304 primary cases, Next
on 886. The shuffled control still fits the second layer and
selects the group using correct labels.

| Panel | Next minus Now, 90% interval | Next minus Whole | Next minus Flat |
|---|---:|---:|---:|
| First | +.06573 [.06205, .06941] | +.07955 [.07695, .08216] | +.12173 [.11570, .12777] |
| Repeat | +.06763 [.06485, .07041] | +.07789 [.07537, .08041] | +.12106 [.11627, .12584] |
| Absolute value | +.06511 [.06101, .06920] | +.08210 [.07936, .08483] | +.12968 [.12505, .13431] |

**Decision.** Both Fourier panels passed all seven comparisons,
triggering the absolute-value check, which also passed. For each
comparator every seed's mean difference over the 36 primary tasks
was positive. Individual tasks can favor a different choice.
The intervals use paired seed means. Each primary hidden coordinate
is an affine function of the supplied bank. Next evaluates five
compositions, while Flat fits one 49-activity decoder. The cleanest
comparison is Next against Now. The two types of second layer ran
on different seeds, precluding a paired comparison between them.

### Where does this work?

| Diagnostic | First Now | First Next | Repeat Now | Repeat Next | Abs Now | Abs Next |
|---|---:|---:|---:|---:|---:|---:|
| Rings | .18228 | .35283 | .18210 | .34810 | .17547 | .36534 |
| Visible Rings | .59796 | .97285 | .59676 | .97165 | .59423 | .96265 |
| Rotated Abs and Wave teachers | .39935 | .42015 | .38360 | .39904 | .38554 | .41144 |

On Visible Rings, Now always chose Whole and Next always chose
Quadratic. On Rings, Next chose Quadratic on 42, 39 and 46 seeds,
respectively. Identifying the useful group still leaves the need
to estimate its coefficients accurately. The earlier shell pilot
used different skips, fits and regularization.

**Post hoc observations.** The following breakdowns have no vote
in the decision.

* On the Fourier repeat, with a wave link and a direct contribution
  of $0.3h$, Next raised final accuracy from .33076 to .53085.
  With the wave alone, the improvement was from .08588 to .15450.
  With $|h|$ alone, Next reached .70410 and Flat reached .74453.
  Averaging over links conceals substantial differences.
* For the absolute value of a standardized linear coordinate with
  no direct term, Next chose Quadratic on 63, 64 and 63 seeds.
  On the repeat, mean squared correlation of its first prediction
  with the signed coordinate was .000135, yet final $R^2$ was
  .99652. A homogeneous quadratic plus intercept gives the same
  answer for $x$ and $-x$. The sign discarded by that symmetry is
  largely irrelevant here. Calibration centering can shift the
  fold slightly. Recovering the teacher's internal variable is
  unnecessary for an accurate answer.
* As a hindsight bound, take the highest test score among the
  five fitted compositions separately for every task and seed.
  On the primary tasks this averaged .68599, .68254 and .69092,
  less than .001 above Next on each panel. Only this diagnostic
  chose a composition by test score. Panel scores also determined
  eligibility for the absolute-value check. On rotated Wave teachers
  even the mean hindsight scores (.31018, .28743, .27977) trailed Flat
  (.35842, .33277, .31212). Choosing among these five predictions
  more accurately cannot close this gap.

**Next question.** Can the same downstream check guide the
creation of better predictions? Start with the missing directions
in rotated waves. Compare evolving the input features for
immediate and downstream accuracy at equal proposal budgets.
Keep Flat as a possible stopping choice. Use separate data to
check the final choice if selection repeats. Preserve the weak
visibility cases, where the first fit itself may have little
signal, as a separate structural problem.

## Idea F mutating directions for the next layer (2026-12-23, off protocol)

The design and implementation were frozen at `4d9db8f`.
See `fitness/{first,repeat,abs}.json`,
`fitness.log` and `fitness_summary.py` under
`results/ml_gate/pilots/2026-12-21_rotated/`. Each panel contains
64 seeds × 12 rotated Abs and Wave tasks. Gate identity
`722816f2433ab2fe9c5347d638cdaf72367580d5`.
An independent audit checked the hashes, choices and mutation
histories and reproduced seeds 2248, 2312 and 2376 exactly apart
from timing.
[Design and commands](multilayer_rotated_axes.md#mutating-directions-for-the-next-layer-off-protocol)

Now and Next each evaluated 48 direction changes per six-neuron
bank and task. Now ranked them by first-stage error. Next ranked
them by second-stage error, fitting the second decoder for every
child and using more compute at the same proposal budget. Frozen
chose from Flat and the five fixed compositions. Now and Next
each added their own two evolved compositions to that menu. All
decoder fits used the same 2500 noisy examples. The mutation search
reused 750 separate ranking examples for eight rounds, and the final
choice used the last 750. The preceding forwarding pilot used a
3000/1000 split. Each seed here tested its frozen choices on
32000 independent clean examples.

| Panel | Flat | Frozen | Now | Next |
|---|---:|---:|---:|---:|
| Fourier, 2248–2311 | .40586 | .44167 | .45857 | .47438 |
| Fourier, 2312–2375 | .39660 | .43052 | .44599 | .46135 |
| Absolute value, 2376–2439 | .40420 | .44524 | .46074 | .47424 |

| Panel | Next minus Now, 90% interval | Next minus Frozen | Next minus Flat |
|---|---:|---:|---:|
| First | +.01581 [.01279, .01883] | +.03271 [.02833, .03708] | +.06852 [.06230, .07474] |
| Repeat | +.01536 [.01195, .01877] | +.03083 [.02689, .03478] | +.06475 [.05885, .07065] |
| Absolute value | +.01350 [.01053, .01646] | +.02899 [.02538, .03260] | +.07003 [.06451, .07555] |

**Decision.** Both Fourier panels passed all three comparisons,
triggering the absolute-value check, which also passed. The
two-sided Student intervals use paired seed means over the 12
tasks. Next beat Now on 57, 55 and 56 of 64 seed means. The two
second-layer bases used different seeds, so their comparison is
unpaired. The verdict applies to this task mixture and split.

### What did the evolved banks learn?

After freezing the final choices, we measured clean test $R^2$ for
each evolved bank across all 12 tasks, including cases where the
chooser picked another model. Each entry gives the first and
second prediction in order. Both banks evolved by Next gave
worse first predictions and better final predictions on all three
panels.

| Panel | Abs, Now first → final | Abs, Next first → final | Wave, Now first → final | Wave, Next first → final |
|---|---:|---:|---:|---:|
| First | .24780 → .31853 | .23064 → .35991 | .24048 → .28303 | .20502 → .28974 |
| Repeat | .24187 → .31460 | .22489 → .35353 | .23224 → .27038 | .19587 → .27921 |
| Absolute value | .25306 → .33165 | .23591 → .36685 | .24574 → .28855 | .21232 → .29561 |

The final chooser selected Flat for 284, 297 and 264 of 768 cases
under Next, compared with 304, 325 and 287 under Now. It selected
an evolved composition in 350, 330 and 354 cases under Next and
237, 225 and 240 under Now.

The mean gain over Now was .02508–.02966 on rotated Abs teachers
and .00143–.00196 on rotated Wave teachers. The post hoc paired
90% intervals for Wave were [−.00198, +.00590], [−.00246, +.00532]
and [−.00067, +.00449], using the six Wave tasks per seed.
On the Fourier repeat, for the Abs teacher with a wave link the gain was .05063 at
$v=0$, .07271 at $v=.3$ and .03082 at $v=1$. For the Wave teacher
with a wave link and $v=1$, the gain was negative on every panel.
These breakdowns are descriptive. The pooled advantage is
concentrated on rotated Abs and leaves a general benefit on
rotated Wave open.

**Next question.** On the difficult rotated Wave tasks, how much
does the same protocol gain when the first decoder gets the exact
rotated bank, and how much does it gain when the second decoder
gets the exact hidden scalar? Can these diagnostic references
distinguish the limits of direction search, the supervised first
readout and the outer approximation?

## Idea F exact banks and hidden supervision (2026-12-23, off protocol)

The protocol and code were frozen at `832fae6`. Each panel has
64 seeds × 12 rotated tasks, with six Wave tasks primary and six
Abs tasks secondary. The 2500/750/750 fit, mutation ranking and
chooser split and the independent 32000-row clean test set follow
the mutation-fitness pilot. Next chose from its ordinary menu
before fitting any privileged reference. Flat and the selected
Next are context. The factorial comparisons use the standalone
six-neuron groups of the matching kind for every task and seed.
[Design and commands](multilayer_rotated_axes.md#exact-banks-and-hidden-supervision-off-protocol)

The four cells cross Next's frozen evolved bank ($E$) and the
exact rotated bank ($T$) with a first ridge fit on noisy $y$ or
the exact hidden scalar $h$. $H$ supplies $h$ directly.
$T_{\mathrm{population}}$ fits the first decoder on 65536 clean
examples drawn independently of the ordinary fits. Every final
decoder uses the same 2500 noisy targets.

| Wave contrast | Fourier 2440–2503 | Fourier 2504–2567 | Absolute value 2568–2631 |
|---|---:|---:|---:|
| $T_y-E_y$ | +.22162 [.20340, .23984] | +.20718 [.18703, .22733] | +.23192 [.20748, .25636] |
| $T_h-T_y$ | +.49285 [.48327, .50243] | +.48880 [.47816, .49944] | +.47891 [.46704, .49078] |
| $E_h-E_y$ | −.03640 [−.04545, −.02735] | −.03861 [−.04791, −.02931] | −.03668 [−.04457, −.02878] |
| $T_h-E_h$ | +.75087 [.73072, .77101] | +.73459 [.71196, .75722] | +.74751 [.72408, .77094] |
| $T_{\mathrm{population}}-T_y$ | +.01348 [.00649, .02047] | +.01105 [.00606, .01603] | +.01161 [.00718, .01604] |
| $T_h-T_{\mathrm{population}}$ | +.47937 [.46795, .49079] | +.47775 [.46662, .48889] | +.46729 [.45515, .47944] |
| $(T_h-T_y)-(E_h-E_y)$ | +.52925 [.51565, .54285] | +.52741 [.51271, .54211] | +.51559 [.50092, .53026] |

**Decision.** All six primary contrasts replicated. Five were
positive and $E_h-E_y$ was negative. The absolute-value check
was eligible and gave the same six directions. Entries are final
clean $R^2$ differences with two-sided 90% Student intervals
over the 64 seed means of the six paired Wave tasks. The
interaction describes how much the hidden-supervision effect
depends on the bank. It had no vote in the decision.

$H$ averaged .99949, .99948 and .99592 on Wave. Across all
2304 seed–task results, $T_h$'s hidden-coordinate $R^2$
and squared correlation exceeded .99999999, and its largest
final $R^2$ gap from $H$ was $1.27\times10^{-6}$.
With access to $h$, both tested outer bases were sufficient
for these links under the same noisy final decoder fit.
With the exact bank, fitting a first decoder to the larger,
clean sample gave only .01105–.01348 mean gain on Wave. The
remaining gap to $T_h$ was .46729–.47937. The reference
approximates the clean-label projection with the same ridge
policy. It changes noise, first-fit sample size and whether
the two stages reuse examples. The contrast leaves open what
other objectives can learn from ordinary labels.

### Link and direct weight

On the Fourier repeat, the five fitted scalars below show
final clean $R^2$ / squared Pearson correlation with $h$.
The last three columns give final clean $R^2$. Values average
64 seeds per Wave task.

| Link | Direct weight | $E_y$ | $T_y$ | $E_h$ | $T_h$ | $T_{\mathrm{population}}$ | $H$ | Next | Flat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wave | 0 | .04143 / .08048 | .03921 / .22792 | .03096 / .29523 | .99989 / 1.00000 | .05023 / .21330 | .99989 | .04971 | .04675 |
| Wave | .3 | .08639 / .33136 | .27762 / .82960 | .08175 / .41783 | .99989 / 1.00000 | .30513 / .85075 | .99989 | .10761 | .09746 |
| Wave | 1 | .34321 / .53129 | .88915 / .98471 | .33585 / .54238 | .99990 / 1.00000 | .90247 / .98667 | .99990 | .40563 | .36313 |
| Fold | 0 | .30953 / .13699 | .22400 / .26445 | .19630 / .32545 | .99865 / 1.00000 | .22746 / .26154 | .99865 | .41804 | .39738 |
| Fold | .3 | .43614 / .32167 | .66402 / .73884 | .37440 / .46375 | .99892 / 1.00000 | .67403 / .74761 | .99892 | .51213 | .45989 |
| Fold | 1 | .60428 / .50330 | .97005 / .97087 | .57006 / .53042 | .99960 / 1.00000 | .97101 / .97171 | .99960 | .67931 | .61081 |

The exact bank with ordinary noisy supervision helped for
both links at $v=.3$ and $v=1$ in all three panels. At $v=0$,
the wave link's descriptive intervals spanned zero, and the
fold link lost .07559–.09849 on replacing the bank. Zero direct
weight still allowed correlation with $h$. Fitting $E_h$ on a
bank evolved for $E_y$ increased mean alignment on each Wave
task while lowering mean final $R^2$. On the repeat, mean
alignment increased from .31751 to .42918. The mean final
loss was .06973 for fold links and .00749 for wave links.
The evolved bank was selected using downstream prediction of
$y$. This comparison leaves search with a different scalar
objective open. Next selected the matching evolved Wave
composition in 109 of 384 repeat cases.

Rotated Abs teachers showed a different pattern. On the
three panels $E_h-E_y$ was +.05699, +.05605 and +.06167, and
$T_y-E_y$ was −.01575, −.00421 and −.01886. Its repeat
interval was [−.01767, .00925]. The interaction remained
positive, from .36668 to .37965. These comparisons are
descriptive. The summary command prints per-task first-stage
$R^2$ in fitted target units and squared hidden correlation
for both teacher types.

The shared benchmark identity was
`722816f2433ab2fe9c5347d638cdaf72367580d5`.
The run completed as registered. Verification checked all 57
source hashes and regenerated raw and processed dataset hashes
for all 192 seeds. Replaying seeds 2440, 2504 and 2568 reproduced
their rows apart from timing. A separate reviewer independently
recomputed the paired intervals, checked controls and traced
the task breakdowns. [First](../results/ml_gate/pilots/2026-12-21_rotated/diagnosis/first.json),
[repeat](../results/ml_gate/pilots/2026-12-21_rotated/diagnosis/repeat.json),
[absolute value](../results/ml_gate/pilots/2026-12-21_rotated/diagnosis/abs.json),
[run log](../results/ml_gate/pilots/2026-12-21_rotated/diagnosis.log).

**Next question.** Can final predictive error guide the choice
of a scalar linear combination in the supplied exact bank
with $h$ hidden, especially at $v=0$? Fit a one-dimensional
nonlinear readout to assess candidate combinations on ordinary
labels. If that works with the exact bank, test it on evolved
banks before asking how to discover neurons and represented
variables jointly. Keep alternative representations and
structural discovery open.

## Idea F scalar sensitivity feedback (2026-12-23, off protocol)

The [design and code](multilayer_rotated_axes.md#scalar-sensitivity-feedback-off-protocol)
were frozen at `e1401fc`. On each rotated Wave task, the method fitted a
one-dimensional nonlinear readout of a linear combination of six supplied
activities. Guided took 12 local corrections along each of 12 initial
directions, fitting a fresh outer readout at each iterate. The corrections
used the 2500 noisy fit labels and the fitted readout's sensitivity. The
chooser used a separate 750 noisy labels. A further 750 rows were reserved
for mutation ranking on transfer. The hidden coordinate was used only to
measure alignment on the independent 32000-row clean test set.

### Exact banks

Both zero-direct-weight tasks passed the frozen criterion on both Fourier
panels. Entries are paired changes in final clean $R^2$ with marginal
two-sided 90% Student intervals over 64 seeds per task and panel.

| Link at zero direct weight | Seeds | Guided minus Ridge | Guided minus Random | Guided mean $R^2$ | Guided $R^2>.9$ |
|---|---|---:|---:|---:|---:|
| Wave | 2632–2695 | +.65531 [.57453, .73608] | +.52662 [.44231, .61092] | .68941 | 39/64 |
| Wave | 2696–2759 | +.60271 [.51827, .68714] | +.48191 [.40286, .56096] | .63958 | 35/64 |
| Fold | 2632–2695 | +.81658 [.79124, .84193] | +.36344 [.33555, .39134] | .99858 | 64/64 |
| Fold | 2696–2759 | +.80205 [.77401, .83009] | +.35368 [.32429, .38307] | .99862 | 64/64 |

Guided won every primary comparison against Ridge and every comparison
against Random on Fold. It beat Random on 59/64 Wave seeds in each panel.
Guided had zero scores at or below zero on either task. Random shared all 12
initial directions and matched the 156 outer fits and validation candidates.
Guided incurred the additional feedback solves. Zero direct weight still
permits label–coordinate correlation, and squared Pearson alignment ignores
sign.

The Fold solution was reliable. Wave recovery was intermittent even with the
exact activities. The 13-candidate Ridge path was useful, with Guided gaining
a further .53253 and .46180 on Wave and .39211 and .33344 on Fold. Guided chose
an updated non-ridge start on 60/64 and 53/64 Wave seeds and 60/64 and 56/64
Fold seeds. The comparison supports using multiple starting directions under
this search procedure. It also gives Guided more trajectories and outer fits
than the Ridge path.

| Panel, six-task means | Ridge | Initial | Ridge path | Guided | Random |
|---|---:|---:|---:|---:|---:|
| Exact first | .50273 | .54264 | .77716 | .94560 | .62275 |
| Exact repeat | .49729 | .53953 | .79842 | .93830 | .62047 |
| Evolved transfer | .28652 | .28613 | .31298 | .32201 | .28909 |

### Evolved activities and Housing

The exact-bank result triggered the Fourier transfer panel on seeds
2760–2823. Guided gained .03549 over Ridge (63/64 seed means), .03292 over
Random (64/64), and .00903 over Ridge path (44/64). At zero direct weight,
Guided averaged .05319 on Wave and .32237 on Fold. Neither task had a score
above .9, and mean squared hidden alignment was .12951 and .13498. The
transfer uses fresh seeds and a different activity bank. The small gains
leave discovery of useful activities together with the scalar as the main
research question.

The exploratory California Housing panel used fit-standardized coordinates
and 10 overlapping splits, seeds 2824–2833. The ordinary Ridge arm uses the
nonlinear outer readout on the ridge direction fitted to the observed labels.
The single Ridge path recovered most of the gain from that direction.

| Choice | Test $R^2$ mean [range] | Guided wins |
|---|---:|---:|
| Ridge, Initial and Random | .60082 [.23294, .66133] | 10/10 against each |
| Ridge path | .67262 [.65247, .70402] | 6/10, 3 ties |
| Guided | .67901 [.65398, .70703] | |
| Straight linear ridge | .25374 [−2.90065, .62442] | 10/10 |
| Flat 256-neuron NEF | .71729 [.67730, .75617] | 2/10 |

The flat NEF led this panel. Straight linear ridge had a median $R^2$ of
.60167, and split 2829 strongly depressed its mean. As a post hoc check, the
archived linear fit reproduced $R^2=-2.90065$ on all 4128 held-out rows.
Its worst prediction was −121.35 for a target of 1.375. That row's average
occupancy was 1243.33, compared with a maximum of 63.75 in the fit split,
and it accounted for 70.2% of the test squared error. The next-largest
residual accounted for 12.3%. Scoring the same predictions with the worst
row omitted gives $R^2=-.16159$. The panel retains every row and its original
score. [Linear residual check](../results/ml_gate/pilots/2026-12-21_rotated/scalar/check_housing_linear.py)

### Recovery and verification

The first run completed its panels, but its temporary archives were lost
when the Codex session was killed after running out of memory during
verification. The recovery used a durable output directory, two workers, one
thread per worker and an 8000000 KB virtual memory limit per process. An initial
Housing cache lookup failed. Adding the installed loader's `_py3` filename
alias and resuming completed Housing with the three synthetic archives
byte-identical across the resume. The captured first run and recovery agree
on every non-timing synthetic result in the summary and on the verdict. The
original Housing completion log survived, and its scores were unavailable
for cross-run comparison.

The recovered archives contain 384 rows each for first, repeat and transfer,
plus 10 Housing rows. They use the watched-source identity
`722816f2433ab2fe9c5347d638cdaf72367580d5`. An independent reviewer
recomputed the intervals and branch, checked source and data hashes and
verified scalar selection against saved candidate losses. The Housing
baseline rows retain each winning alpha and validation loss. Replays of
seeds 2632, 2696, 2760 and 2824 matched all archived fields except timing.
[Full summary and task breakdown](../results/ml_gate/pilots/2026-12-21_rotated/scalar/summary.txt),
[archives](../results/ml_gate/pilots/2026-12-21_rotated/scalar/archive/),
[run log](../results/ml_gate/pilots/2026-12-21_rotated/scalar.log),
[reproduction and replay checks](../results/ml_gate/pilots/2026-12-21_rotated/scalar/reproduction.md).

The next comparison should rank candidate neuron changes with a locally
adjusted scalar while searching, against ranking proposals first and fitting
the scalar afterward. Start from shared bank checkpoints and candidate
batches. Match fit and selection data, candidate counts, widths and scalar
budgets. Carry the Housing comparison alongside with an NEF activity bank,
the single Ridge path and the flat NEF.
[Research backlog](multilayer_ideas.md#idea-f--decode-a-contribution-not-a-marginal-answer)

## Idea F joint bank and scalar feedback (2026-12-23, off protocol)

The [design](multilayer_rotated_axes.md#joint-bank-and-scalar-feedback-off-protocol)
froze at `5e7c0ee`. The search started from six ordinary, unrotated
neurons on each synthetic task. Post8 ranked substitutions by the
ordinary ridge scalar's Fourier readout. During8 ranked the same
number of proposals after three scalar corrections per bank. Post32
continued the Post8 search. Each frozen bank then used the same
156-candidate Guided search. Joint used the same choice budget on the
Frozen and Post8 banks and fitted local corrections to encoder
directions as well as scalar coefficients.

### Replicated Wave comparisons

Entries are paired changes in clean test $R^2$, averaged over six
tasks per seed, with marginal two-sided 90% Student intervals.
Each panel has 64 seeds. Both positive lower endpoints were required
for replicated positive evidence.

| Contrast | Seeds 2834–2897 | Wins | Seeds 2898–2961 | Wins |
|---|---:|---:|---:|---:|
| During8 Guided − Post8 Guided | +.00644 [.00020, .01267] | 36/64 | +.01228 [.00722, .01735] | 44/64 |
| During8 Guided − Post32 Guided | −.12782 [−.14174, −.11390] | 2/64 | −.13319 [−.14755, −.11883] | 0/64 |
| Joint Frozen − Guided Frozen | +.25484 [.23400, .27568] | 64/64 | +.24039 [.22119, .25959] | 64/64 |
| Joint Post8 − Guided Post8 | +.20504 [.18972, .22036] | 64/64 | +.20311 [.18810, .21811] | 64/64 |
| Joint Frozen − Post8 Guided | +.13359 [.11640, .15079] | 62/64 | +.11326 [.09685, .12967] | 60/64 |

Adjusting the scalar during ranking helped at equal proposal counts.
The first interval cleared zero by .00020, and both Wave-link
zero-direct-weight intervals spanned zero. During8 beat Post8 on
the zero-direct-weight Fold link by .02307 and .02443. The two
ranking rules chose different winners from their shared first slate
on 178/384 and 190/384 tasks. At the comparable Fourier-fit budget,
the wider Post32 search led on all six task means in both panels.
The study favors more proposals at this budget.

Joint improved over Guided on each starting bank. At zero direct
weight, Joint Frozen gained .02841 and .02013 on Wave and .27387 and
.28302 on Fold. In the respective Wave panels Joint Post8 averaged
.08638 and .07801 at zero direct weight on Wave, and .56156 and
.55337 on Fold. Only one Joint fit reached $R^2>.9$ on the
zero-direct-weight Wave link across both banks and panels. The
matched comparisons establish the effect of the joint procedure,
whose wider design also changes the effective trace-scaled penalty.

Joint Post8 gained .07145 and .08985 over Joint Frozen, winning
53/64 and 55/64 seed means. This descriptive comparison supports
keeping evolution as a promising initializer. It uses additional
ranking labels and computation. Mean $R^2$ for Joint Frozen and
Joint Post8 was .45942 and .53087 on the first panel, and .42258
and .51243 on the repeat. The respective flat49 references were
.34730 and .32896.

### Abs transfer and Housing

Both triggers passed, so the six turned-Abs tasks ran on seeds
2962–3025. The descriptive mean $R^2$ values were .54458 for Frozen
Guided, .67167 for Post8 Guided, .71347 for During8 Guided, .75003
for Post32 Guided, .83659 for Joint Frozen, and .88989 for Joint
Post8. Flat49 averaged .49870. Joint Post8 exceeded .9 on 299/384
tasks. At zero direct weight its mean was .56644 on Wave and
.98217 on Fold, with 17/64 and 60/64 scores above .9, respectively.

The California Housing panel used all held-out rows on 10 overlapping
splits. The 32-neuron Joint and Ridge path started at the same ridge
direction with the same 13-iterate choice budget. Joint won all ten
splits against each reported comparator. The paired mean changes were
+.13979 against Ridge path and +.04636 against the flat 256-neuron
reference. The corresponding paired ranges were [.10316, .16269]
and [.03054, .06988]. The fits are descriptive.

| Housing choice | Mean test $R^2$ | Median | Range |
|---|---:|---:|---:|
| 32-neuron Ridge | .63001 | .62938 | [.61520, .65170] |
| 32-neuron Ridge path | .63622 | .63412 | [.62230, .66947] |
| 32-neuron Guided | .63964 | .63988 | [.62230, .67027] |
| 32-neuron Joint | .77601 | .77649 | [.76696, .78706] |
| Raw-coordinate Ridge path | .67026 | .66813 | [.65454, .69812] |
| Linear ridge | .60358 | .60502 | [.58365, .62054] |
| Flat 32-neuron NEF | .59496 | .60370 | [.52013, .62205] |
| Flat 256-neuron NEF | .72965 | .73005 | [.70944, .74758] |

The Housing comparison motivates isolating the value of the
nonlinear outer readout when the encoder directions can adapt.

### Cost and verification

Post8 spent 49 ridge and 49 Fourier fits per task on ranking.
During8 spent 49 ridge fits, 196 Fourier fits and 147 feedback
solves. Post32 spent 193 ridge and 193 Fourier fits. Mean Wave
ranking time per six-task batch was .51 s for Post8, 1.93 s for
During8 and 2.03 s for Post32. Joint final fitting used
3.32–3.34 s per batch compared with 1.92–2.06 s for Guided.
The two-worker end-to-end wall-clock time was 32m11s.

The run completed without deviations. The full verification checked
384 rows in each synthetic panel and 10 Housing rows. Representative
replays of seeds 2834, 2898, 2962 and 3026 reproduced every non-timing
field. An independent audit checked all 138 source hashes, seed pairing,
branch decisions and selection from the archived losses. The compressed
archive preserves the original seed checkpoints and launch settings.

[Compact report](../results/ml_gate/pilots/2026-12-21_rotated/joint/compact_report.txt) ·
[Checkpoints](../results/ml_gate/pilots/2026-12-21_rotated/joint/checkpoints.tar.gz) ·
[Independent audit](../results/ml_gate/pilots/2026-12-21_rotated/joint/independent-audit/audit.log) ·
[Reproduction](../results/ml_gate/pilots/2026-12-21_rotated/joint/reproduction.md)
