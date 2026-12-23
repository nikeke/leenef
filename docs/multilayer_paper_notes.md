# Multi-layer paper — evidence ledger

Purpose: keep, in one place, every finding the multi-layer paper may
report, **positive and negative**, with the artifact that supports it and
its evidential status.  The paper is meant to share both.  Designs live in
[`multilayer_ideas.md`](multilayer_ideas.md), execution history in
[`multilayer_sweeps.md`](multilayer_sweeps.md); this file is the index a
manuscript draft is written from.  Update it in the same commit as any
new verdict.

## 1. Evidence classes

| Class | Meaning | May be cited in the paper as |
|---|---|---|
| R | registered: criteria, tasks, seeds fixed before any row existed | a result, with its interval |
| P | post hoc: computed from registered rows after seeing them | an observation, labeled exploratory |
| X | prior multi-seed panel under another protocol | context, with the protocol named |
| O | off-protocol pilot or probe (seed 777, timing probes) | **not citable**; motivation only, and only if re-run as R |
| T | single-seed technical-report number | **not citable** without re-validation |

Rules: registered criteria are never adjusted after rows exist; a failed
or inconclusive criterion is reported with the same prominence as a
passed one; a claim built on P needs a registered confirmation before it
becomes a headline.

## 2. Findings

Sign: `+` supports composition, `−` against, `limit` scopes a positive
claim.

### 2.1 Before this effort (the starting point)

| ID | Sign | Finding | Class | Evidence |
|---|---|---|---|---|
| F0a | − | Greedy activity-space stacking (2000 + 2000) is below a single layer of the same budget: 95.4 % MNIST, 46.1 % CIFAR-10 | X | `sl_clean_sweeps.md` C4, C4.1; `results/sl_clean/c4_multilayer_{mnist,cifar10}_panel.json` |
| F0b | − | Alternating analytic solves with gradient encoder updates (`hybrid`) is worse than greedy: 94.3 % / 36.4 % | X | same |
| F0c | limit | Gradient target propagation (encoder gradient steps, local targets) reaches 98.5 % on MNIST but only 50.6 % on CIFAR-10; end-to-end reaches 98.6 % / 59.2 % | X | same |
| F0d | − | Target propagation through time fails on recurrent row-sMNIST (23.8 %; end-to-end 98.8 %) | X | `sl_clean_sweeps.md` C5 |
| F0e | − | Two-stage patch-PCA convolutional pipeline is below one stage (74.6 % vs 77–78 % CIFAR-10) | T | `technical_report.md` §5.10.7; needs re-validation |
| F0f | context | Deep-equals-shallow results for fixed-feature fully-connected depth; no published accuracy-vs-depth evidence for fully-connected metric iteration | literature | `multilayer_ideas.md` §1, §6 (bounded search; a manuscript needs a deeper check) |

### 2.2 Gate G1 — synthetic targets (registered verdict: FAIL)

Artifact `results/ml_gate/g1.json` (1858 rows), `code_identity`
`dd88afa9f8f8cce59a1c45d7984e680af5010fd4`, reproducible at commit
`cc36a18`; spec [`multilayer_gate_spec.md`](multilayer_gate_spec.md).
Test `R^2`, 10 seeds, `N = 4000` (T3: 8000).

| ID | Sign | Finding | Class | Key numbers |
|---|---|---|---|---|
| F1 | + | The closed-form gradient-outer-product metric lets one 1000-neuron population learn multi-index targets up to the oracle, above an 8000-neuron layer and the tuned MLP | R (PASS-A ×2) | `A` 0.981 / 0.977; oracle 0.992 / 0.991; `S-8000` 0.709 / 0.505; MLP 0.948 / 0.937; Δ vs `S-8000` +0.272, +0.472 |
| F2 | + | Validation acceptance makes the metric rule harmless where the true metric is isotropic (all updates rejected, `A` equals `S-1000`) | R (NO-HARM 15/15) | `A` = `S-1000` = 0.356 / 0.367 on T2 |
| F3 | limit | Forwarding the cross-fitted prediction of `y` helps on one hierarchical target and not on the other | R (PASS-B: 1 pass, 1 fail) | `t2b_sin` +0.266 [+0.248, +0.283]; `t2a_cubic` +0.033 [−0.019, +0.084] |
| F4 | − | Where stacking works it saturates far below the oracle; the forwarded belief correlates 0.88–0.89 with the hidden feature and deeper layers do not improve it | R (reported) | `B` 0.675 vs oracle 0.988; 0.77 at `N = 16000`, MLP 0.95 there |
| F5 | − | The unified metric-plus-stacking rule does not beat an 8000-neuron single layer on the subspace hierarchy; the joint metric adds nothing over metric-then-stack | R (PASS-U fail) | `AB` − `S-8000` +0.009 [−0.019, +0.037]; `AB` − `A+B` +0.006 |
| F6 | + | Closed-form decoder leave-one-out is at least as good as nested 5-fold cross-fitting at 1/6–1/8 of the cost | R (reported, non-inferiority passes) | +0.00 to +0.06 |
| F7 | − | Forwarding a smoother belief is worse on all five tasks | R (reported) | −0.02 to −0.11 |
| F8 | − | The batch gated-regression surrogate is below the best single layer on all five tasks | R (reported) | table in the sweep log |
| F9 | limit | Equal pre-activation energy for the forwarded variable is a sound default; a 16× imbalance mostly hurts | R (reported) | sweep log, reading 6 |

### 2.3 Gate G2 — real data (registered verdict: NO-GO)

Artifact `results/ml_gate/g2.json` (180 rows), `code_identity`
`722816f2433ab2fe9c5347d638cdaf72367580d5`, reproducible at commit
`e189ef0`; spec
[`multilayer_real_data_spec.md`](multilayer_real_data_spec.md).  Test
accuracy / `R^2`, 5 seeds.

| ID | Sign | Finding | Class | Key numbers |
|---|---|---|---|---|
| F10 | − | The metric rule at 4000 neurons does not beat a plain 8000-neuron layer on any dataset | R (PASS-2x 0/4) | MNIST −0.04 pp, Fashion-MNIST −0.06 pp (both inconclusive), CIFAR-10 −1.41 pp (fail), housing −0.019 `R^2` (inconclusive) |
| F11 | + | At matched width the metric rule helps on every image dataset and width up to 4000 and never hurts | R (NO-HARM 9/9 on images) | +0.39 to +1.56 pp |
| F12 | limit | The matched-width gain shrinks with width | R (reported) | at 8000: +0.50 / +0.28 / +0.32 pp |
| F13 | limit | A task-free covariance metric wins on MNIST and loses elsewhere; the task metric is the one that never hurt | R (reported) | `A-4000` − `C-4000`: −0.28 / +1.10 / +3.12 pp |
| F14 | − | The metric rule saves accumulated-statistics size (4×), not wall-clock time | R (recorded wall time) | `S-8000` 182 / 175 / 191 s; `A-4000` 270 / 177 / 224 s |
| F15 | observation | The first update supplies at least half the gain in 11 of 12 image cells; further updates collapse the effective rank | P | sweep log, reading 3 |
| F16 | observation | Housing test `R^2` is dominated by heavy-tailed rows (seed 4); without that seed `A-4000` − `S-8000` is +0.023 [+0.005, +0.042] | P | sweep log, reading 6 |
| F17 | context | Gap that remains on flat inputs: `A-8000` 97.8 / 51.5 % vs end-to-end 2000 + 2000 network 98.6 / 59.2 % (MNIST / CIFAR-10) | X | F0c |

### 2.4 Off-protocol material (class O, not citable)

| Item | Where recorded | Status |
|---|---|---|
| G1 timing probe and score peek, seed 777 | `multilayer_gate_spec.md` §11 | superseded by G1 |
| Belief-smoothing pilot, seed 777 | `multilayer_gate_spec.md` §12 | superseded by F7 |
| Hidden-variable feedback pilot (Idea E), seed 777 | `multilayer_ideas.md`, Idea E | **script and raw output were not kept**; to be superseded by gate G3, which includes the pilot's configuration as an arm |
| Pilot of the G3 draft rule, seed 777 | `multilayer_hidden_variable_spec.md` §9; `results/ml_gate/pilots/2026-12-12_e_feedback/` (script, log, JSON kept) | feedback +0.09 on `t2b_sin`, no accepted step on `t2a_cubic`, nothing on the even link; to be confirmed or refuted by a registered gate |
| Real-data pilot of stacking plus function-space feedback, seed 777, validation only | `multilayer_hidden_variable_spec.md` §10; `results/ml_gate/pilots/2026-12-12_e_real/` | stack within about 1 pp of the equal-budget single layer; last accepted feedback changes accuracy by −0.10 to +0.48 pp, below the 8000-neuron layer everywhere despite lower MSE |
| G2 timing probe, seed 777 (no scores inspected) | `multilayer_real_data_spec.md` §7 | timing only |
| Quadratic index, seeds 777–779 | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_quadratic/` | at 16000, cosine bottom direction recovers the hidden index up to sign (median absolute correlation .966, scalar-reader test R² .823); the cancellation control fails, and the reader needs separate examples |
| Additive tree, seeds 777–779 | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_tree/` | known eight-leaf tree, 64000 examples: median test R² .955 from 565 scalars, .400 crossed, .973 flat replay on the same leaves; merged fits agree to roundoff, small-sample scale instability and probe dependence remain |
| Scale and learned context directions, same examples | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_tree/bank.json` | root RMS matching improved the original fit in 23/24 cells; eight leaves at 64000: learned probe + RMS .970 vs .375 flat from identical moments, .973 replay; invariant to leaf rotations but costs 6402 scalars and still assumes the topology |
| Blind wiring on shuffled blocks, seeds 780–789 | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_tree/wiring.json` | exact balanced tree in 10/10 seeds per identifiable task at 16000 and 64000; median blind R² .971 / .983 at 64000. The exchangeable control has no identifiable pairing. Assumes known blocks, shape, product root and independent inputs; 7702 scalars |
| Shape discovery, fresh seeds 790–809 | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_tree/shape.json` | no prescribed depth or balance: at 256000, exact labeled trees on 20/20 irregular and 19/20 chain draws; at 64000 chain R² .963 but only 8/20 exact. Known blocks, input law, binary family and product root remain; not recurrence |
| Uniform merge, changed labels 790–809 and fresh signed tasks 810–829 | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_tree/uniform.json` | 741 scalars, no special root or output calibration. At 256000 signed median R² .998 vs .649 for the same fitted tree truncated at degree two; 18/20 exact trees. Weak linear paths impair recovery; pure product gives indistinguishable functions in the two moments and catastrophic failures |
| Shuffled coordinates, paired 790–829 and fresh 830–849 | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_tree/coordinates.json` | No supplied blocks, 821 scalars. At 256000 full-support median R² .995; all 14 identifiable subtrees in 18/20, extracted partition exact in 10/20. Chain .970 but 0/20 complete hierarchies. Explosive small-sample variance even without nulls; disjoint axis-aligned groups only |
| Evidence and variance, replay 790–849 and fresh 850–869 | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_tree/variance.json` | Fixed wiring, 822 scalars. Combining a weak-product cut and common contraction improved exact population R² in 239/240 fresh observable cells. Above the degree-two ceiling in 180/180 at N ≥ 16000 but only 24/60 at 4000. One negative replay result; all 80 pure-product controls negative. Shared seeds and nested sizes, not independent replicates |
| Replicate agreement, fresh 870–889 | `multilayer_sweeps.md`, Idea F; `results/ml_gate/pilots/2026-12-19_tree/confidence.json` | Five banks (4110 scalars). On observable nonlinear tasks, weighting by quadratic rather than recursive agreement won 229/240 population comparisons, but only 85/240 against pooled discovery and the earlier hard cut. Linear controls retain spurious weights; suppressing pure-product predictions is not recovery |
| Rotated three-axis trees, seeds 890–909 | [Idea F pilot](multilayer_sweeps.md#idea-f-rotated-axis-pilot-2026-12-21-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/` | At 4000, four probes met the cubic error threshold in 67 of 69 lists containing a qualifying candidate. The full set had 140 three-axis cases, of which direct estimation recovered 135. Post hoc counts across seven paired families. Hidden quartic remains outside the model. |
| Joint moment correction, fresh seeds 910–929 | [Idea F correction](multilayer_sweeps.md#idea-f-joint-probe-correction-2026-12-21-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/refine.json` | At 4000, one joint correction improved mean $R^2$ from .82612 to .96463 with 32 probes. The unrestricted weighted harmonic fit reached .99015 vs .97509 for the direct cubic, at greater storage cost. Seven-probe unrestricted interpolation was unstable. All fits missed the hidden quartic. |
| Polynomial covariance weighting, fresh seeds 930–949 | [Idea F two-solve pilot](multilayer_sweeps.md#idea-f-measurement-weighting-without-a-tree-2026-12-21-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/weight.json` | At 4000 examples and 32 probes, tree-free mean $R^2$ .99118 vs .98959 with tree weighting. The paired tolerance screen passed. Both use a supplied Gaussian harmonic space. Low-width interpolation and the hidden quartic remain failure cases. |
| Choosing polynomial components, seeds 950–969 and independent repeat 1000–1159 | [Idea F component selection](multilayer_sweeps.md#idea-f-choosing-polynomial-components-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/{space,repeat}.json` | At 4000 and 32 probes, the first sample was inconclusive on changing the selected components. The repeat across eight varied 3D families gave .96396 vs .95020 with choices frozen, paired gain .01377 [90% interval .00836, .01917]. The full fit led on targets using every block. The hidden 4D support exceeded measurement rank. |
| Ordinary neuron selection, seeds 1160–1223 | [Idea F neuron pilot](multilayer_sweeps.md#idea-f-prediction-guided-neuron-selection-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/ordinary.json` | With 4000 labels and 64000 independent reference inputs, choosing and fitting groups reached .99443 on aligned neurons and .66579 on intermediate centers and frequencies. Direct reference-Gram ridge reached .98976 and .83919. Both selection screens passed only on aligned targets. Gaussian inputs and supplied groups. |
| Neuron activity measurements, seeds 1224–1287 | [Idea F activity pilot](multilayer_sweeps.md#idea-f-activity-measurements-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/activity.json` | On intermediate targets, measuring the candidate neurons raised selected mean test $R^2$ from .63601 to .76195. The full first-stage decoder reached .82957 with the same 35 labeled statistics. The tolerance against reference ridge failed. Selection helped on aligned targets. The projection diagnostic used clean labels. |
| Fixed-width neuron turnover, seeds 1288–1351 | [Idea F turnover](multilayer_sweeps.md#idea-f-fixed-width-neuron-turnover-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/growth.json` | On intermediate targets, mean test $R^2$ rose from .84762 with the original 34 neurons to .98894 with fresh proposals and .99640 with gain mutation. Each method used 12 rounds of 34 proposals and full labeled replay. Neither residual guidance test passed. Every active method lost slightly to the original fit on all aligned cases. No depth claim. |
| Starting and stopping turnover, seeds 1352–1415 | [Idea F stopping](multilayer_sweeps.md#idea-f-deciding-when-to-evolve-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/stopping.json` | A partial F check of the first 34 proposals gave zero false starts in 64 aligned seeds and retained all 192 intermediate gains. Repeating the check helped the weakest blends but missed the graded tolerance at .20. Both use labeled replay. The validation rule lost accuracy on intermediate waves. |
| Competing for a second layer, seeds 1416–1479 | [Idea F composition](multilayer_sweeps.md#idea-f-competing-for-a-second-layer-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/compose.json` | At width 34 with 17 neurons protected, signed combinations of decoded contributions improved mean test $R^2$ over matched flat turnover by .02759 on shared hidden features and lost .01140 after rotation. Neither forwarding rule established a group advantage over unrestricted flat turnover. Removing the selected routes hurt both groups. |
| Composition after turnover, seeds 1480–1607 | [Idea F survivor comparison](multilayer_sweeps.md#idea-f-composing-after-turnover-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/survivors/{first,sparse}.json` | On rotated tasks, routing through 17 learned parents improved mean test $R^2$ over flat turnover with the same parents protected by .00425 and .00673 on separate panels. Both lost to unrestricted continuation. Protecting four parents improved the routed score by .00559 on the second panel, with an inconclusive difference against continuation and a loss of .01024 against full-data flat turnover. |
| Direct activity as a mutation, seeds 1672–1799 | [Idea F direct activity](multilayer_sweeps.md#idea-f-direct-activity-as-a-mutation-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/direct/{first,sparse}.json` | With 17 of 34 proposals allowed to read a random survivor after round one, recursive turnover lost .00937 and .00820 in rotated test $R^2$ against flat turnover. On the second panel six such proposals reduced the loss to .00376. Removing the selected edges and refitting hurt prediction. This dependence alone does not establish an advantage over flat search. |
| One extra neuron, seeds 1864–1991 | [Idea F additions](multilayer_sweeps.md#idea-f-one-extra-neuron-before-pruning-2026-12-22-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/additions/{first,repeat}.json` | Before deletion, the best training-selected addition using the current prediction beat the raw addition by .00872 and .00857 mean test $R^2$ over four rotated tasks at ages 4 and 12. Single activities and signed parts also passed. A task-specific quadratic then periodic model scored .949 and .931 on Visible Rings and .188 and .099 on Rings. Fixed-width general depth remains open. |
| Selecting an intermediate prediction, seeds 2056–2247 | [Idea F downstream selection](multilayer_sweeps.md#idea-f-choosing-what-to-pass-forward-2026-12-23-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/forward/{first,repeat,abs}.json` | Selecting by second-stage validation error instead of first-stage error improved mean final test $R^2$ by .06573 and .06763 with Fourier features and .06511 with absolute values. All 36 primary tasks use hidden coordinates expressible in the supplied bank. On rotated Wave teachers, even the best of five compositions chosen in hindsight trailed Flat on average. |
| Ranking direction mutations, seeds 2248–2439 | [Idea F mutation fitness](multilayer_sweeps.md#idea-f-mutating-directions-for-the-next-layer-2026-12-23-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/fitness/{first,repeat,abs}.json` | With equal proposal counts and more second-stage fits, downstream fitness improved mean final test $R^2$ over immediate fitness by .01581, .01536 and .01350 on the 12 rotated tasks. The gains were concentrated on rotated Abs teachers. Rotated Wave averaged gains below .002 on every panel. |
| Exact banks and hidden supervision, seeds 2440–2631 | [Idea F bank and supervision diagnostic](multilayer_sweeps.md#idea-f-exact-banks-and-hidden-supervision-2026-12-23-off-protocol), `results/ml_gate/pilots/2026-12-21_rotated/diagnosis/{first,repeat,abs}.json` | All six Wave contrasts replicated. Fourier repeat $T_y-E_y$ +.20718, $T_h-T_y$ +.48880, and $E_h-E_y$ −.03861 despite improved hidden alignment. Interaction +.52741. The exact bank with clean projection data gained .01105 over $T_y$. At zero direct weight, the exact bank with ordinary ridge hurt the fold task. Privileged references were outside the ordinary chooser. |
| Scalar sensitivity feedback, seeds 2632–2823 | [Idea F scalar feedback](multilayer_sweeps.md#idea-f-scalar-sensitivity-feedback-2026-12-23-off-protocol), [archives](../results/ml_gate/pilots/2026-12-21_rotated/scalar/archive/) | Both zero-direct tasks beat Ridge and Random across both supplied-bank panels on the frozen paired criterion. Guided cleared .9 on 128/128 Fold and 74/128 Wave cases and improved on the single Ridge path for both links. Random matched outer fits and chooser candidates. Guided used extra feedback solves. Evolved-bank six-task means were .32201 Guided and .28909 Random, with weak alignment on both zero-direct tasks. This panel kept the bank fixed during scalar fitting. |
| Housing scalar feedback, split seeds 2824–2833 | [Idea F Housing panel](multilayer_sweeps.md#evolved-activities-and-housing), [saved rows](../results/ml_gate/pilots/2026-12-21_rotated/scalar/archive/housing.json) | On raw-coordinate inputs mean $R^2$ was .60082 for the ordinary transformed direction, .67262 for Ridge path and .67901 for Guided. The flat 256-neuron NEF led at .71729. Overlapping splits make comparisons descriptive. The post hoc linear check traced 70.2% of split 2829's test squared error to one extreme occupancy row. The full split remains in every comparison. |
| Joint bank and scalar feedback, seeds 2834–3025 | [Idea F joint feedback](multilayer_sweeps.md#idea-f-joint-bank-and-scalar-feedback-2026-12-23-off-protocol), [archive and checks](../results/ml_gate/pilots/2026-12-21_rotated/joint/) | During8 gained .00644 and .01228 over Post8 on the Wave panels at equal proposal counts. Post32 led by .12782 and .13319 at a comparable Fourier-fit budget. Joint improved over Guided on both banks in both panels. Joint Frozen beat Post8 Guided by .13359 and .11326. Evolved initialization gave a descriptive gain, with additional ranking labels and compute. Zero-direct-weight Wave remained difficult. Both triggers passed and the Abs transfer also favored Joint. |
| Housing Joint feedback, split seeds 3026–3035 | [Idea F Housing Joint panel](multilayer_sweeps.md#abs-transfer-and-housing), [archive and checks](../results/ml_gate/pilots/2026-12-21_rotated/joint/) | A 32-neuron ridge-start Joint fit averaged .77601 and won 10/10 against the matched Ridge path (.63622) and flat 256-neuron NEF (.72965). The splits overlap. The result motivates isolating the effect of the outer nonlinearity when directions also adapt. |

**Theory, not a panel:** [Rotated axes](multilayer_rotated_axes.md)
gives a population reconstruction argument and a dense example. Three
axes generically admit two or four functions separated by clean label
energy, with exact exceptional ties. For cyclic Gaussian trees
a fixed random sinusoidal probe separates the finite list of distinct
functions almost surely. No finite-sample, runtime or novelty claim.

### 2.5 Cross-links to neuron selection, compression and replication

Branches `research/neuron-selection` and `research/compression`
(`docs/research_ledger.md`, `docs/neuron_selection_notes.md` there; item
numbers are that ledger's).  Their evidence classes are their own;
check them before citing.

| Their item | Finding | Bearing on this paper |
|---|---|---|
| N6 | Gradient-outer-product directions are nearly useless as proposals once exact selection is on (+0.30 / +0.13 pp) | agrees with F10–F12: the metric is a width factor, not a new capability |
| N12, N14 | When width is free, the wider unpruned layer wins and fits faster | same conclusion as F10 from a different mechanism |
| NS-1, NS-2 | Exact deletion with directed proposals is worth 2–4× neurons at a fixed inference width | the same size of effect as the metric rule (F11) and as stacking at equal budget (pilot, §2.4) |
| N17 | Regressing a strong teacher's logits did not help a fixed-feature layer in a probe | a possible feature limitation; not a test of all hidden targets |
| NS-1, NS-2 (CIFAR-10) | The receptive-field prior is worth more than any direction rule (+5 pp); a selected 5000-neuron receptive-field layer reaches 57.2 % | on images, structure (locality) is the lever; this is Idea C |
| P8 (parked there) | Supervised gradient-free convolutional filters with exact selection on channels | the same proposal as Idea C with a patch-level task signal; a natural joint experiment |

Reusable primitives: tag `selection-core` (`src/leenef/selection.py`:
exact saliency and pruning from statistics, residual-moment proposals).
They work from `(A^T A, A^T Y)` for any target, hence also for a hidden
target.  Not merged into `multi-layer`.

**Proposals for missing neurons.** In `research/neuron-selection`
at `d94f42d`, ledger items P26 and P37–P38 distinguish mutation in
predictive coding, its proposed transfer to supervised learning and
further evolutionary ideas. For fixed regularization the exact increase
in the optimized ridge objective after deleting neuron $i$ with
decoder row $d_i$ is $\lVert d_i\rVert^2/[(A^\top A+\lambda I)^{-1}]_{ii}$
for activity matrix $A$ and ridge strength $\lambda$. This is a
single-deletion score. Using it to prune a batch is greedy. Exchanging
neurons also requires a way to obtain label and cross moments for
the new activities. The old bank's sums cannot generally supply them.

On `research/compression` at `53d97bb`, see
`docs/compression_sweeps.md`, Probe 17 and CT-3. The registered
CT-2 comparison of turnover at 200 against a random 800 succeeded
on four of five families. Probe 17 separately found that mutation of
survivors beat fresh proposals in ten of ten comparisons, improving
ideal codelength by .004–.12 bits per symbol. This is exploratory
coding evidence. CT-3 specifies a normalized direction perturbation
of scale .3 and moves the offset 30% toward a sampled projection,
retaining the parent's gain. A supervised test with a missing
frequency would need to distinguish this proposal from one that
also changes gain. Compare with fresh proposals and residual-directed
growth at equal width and proposal count. Count replay or additional
measurement costs.

**When to replace neurons.** The most relevant caution from the
neuron-selection ledger is N40. In exploratory compression runs,
resuming turnover on a transferred bank after only a few hundred
examples hurt on all four synthetic sources. N38 also found that
spacing out turnover early lost to freezing later. These results
motivate measuring the value of a change before accepting it. The
[supervised stopping pilot](multilayer_rotated_axes.md#when-to-evolve-a-population-off-protocol-design)
asks whether candidate responses help explain residuals. P9 and P41
ask different questions about Bayesian evidence and charging the
description cost of a change. Our pilot uses neither criterion.

Keep the other proposals distinct. P4 and P6 let new units collect
evidence on later observations and fit residuals by cohort. P22
suggests a uniform reservoir for replay. P38 would adapt mutation
scale to survival or combine parents. P39 would retain an archive
of useful discarded neurons. Frozen transfer (P25), resuming
turnover under drift versus forgetting alone (P27) and actual
coding (P30) belong to the other track. A static supervised trial cannot settle them.

On `research/replication` at `a0c1611`, `docs/replication_notes.md`
documents the B0 frozen teacher interface for MLPs, a CNN and a
forest. P11–P12 in the neuron-selection ledger distinguish direct
score regression, directed replication, locating ReLU hinges by
querying a teacher, and access to a neural teacher’s weights. These are different information budgets.
The scaffold supplies a way to test them. It establishes no recovery
result. Keep a fixed-data comparison separate from one where the
learner may request new labels at chosen inputs.

## 3. What the paper can currently say

- Positive, registered: F1, F2, F6, F11.
- Negative, registered: F3 (cubic), F4, F5, F7, F8, F10, F14.
- Scope statements: F12, F13, F9.
- The through-line so far: task information reaches a fixed-feature
  population analytically through the *input metric* (F1), and this is
  decisive when the target depends on a low-dimensional linear subspace
  but did not demonstrate superiority to doubling width in G2 (F10–F12).
  Forwarding the prediction of `y` is not enough to obtain depth (F3–F5).
  No analytic rule has yet closed the gap to end-to-end training on real
  data (F17).
- A pattern to test before stating it (pilots and another branch's
  results, not yet registered here): every gradient-free adaptation of
  a fixed-feature population tried so far — input metric, exact
  selection with directed proposals, stacking, sensitivity feedback —
  buys a constant factor of about 2–4 in width on real data and no
  change in how accuracy scales; structure (locality) buys more.

## 4. Gaps to close before a manuscript

1. **Learned metrics were not saved in full** (G1: spectrum summaries
   and alignments; G2: diagonal and spectrum summaries).  Figures of
   learned directions need a rerun of a few cells with the metric saved,
   at the registered commit.
2. **G2 gradient references are from other protocols** (F17, tuned
   MLP).  A matched comparison needs an MLP and an end-to-end network on
   the G2 splits, or the G2 arms on the C4 protocol.
3. **Housing** needs either a robust score or a documented treatment of
   the heavy-tailed rows, decided before any new housing row exists.
4. **Literature**: the novelty check of `multilayer_ideas.md` §6 was a
   bounded search; every "not found" needs a deeper check, and Idea E
   has not been checked at all (see its spec).
5. **G1 analysis requires the G1 commit**: the analyzer excludes rows
   whose `code_identity` differs from the current tree.  Reproduce G1
   tables from a checkout of `cc36a18`, G2 tables from `e189ef0` up to
   the next change under `src/`, `benchmarks/`, `tests/` or
   `pyproject.toml`.
6. **No figure scripts exist yet** for either gate.

## 5. Conventions from here on

- Every gate gets a spec with registered criteria, a section in the
  sweep log, and rows in §2 of this file — including failed and
  inconclusive criteria and the arms that were dropped.
- Pilots keep their script and raw output under
  `results/ml_gate/pilots/<date>_<name>/` (outside the code-identity
  fingerprint), carry the label "off-protocol", use seed 777 or another
  non-registered seed, and are listed in §2.4.
- Post hoc numbers are computed by a saved command or script and are
  labeled P wherever they appear.
- Result JSON rows keep `code_identity`, dataset hashes, hardware and
  wall time; superseded rows stay on disk.
