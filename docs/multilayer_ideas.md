# Multi-layer / recursive leenef — idea memo

Started 2026-12-07 on branch `multi-layer` (base `d1ad798`).  This is the
living design note for the multi-layer effort: ideas, their status, and
the decisions taken.  Execution logs and results go elsewhere once
experiments exist.

**Status (2026-12-23):** G1 supported A on multi-index tasks but not
both claims for B or the unified rule. G2 found matched-width gains
on images but no passes against double width. Neither gate establishes
a width-equivalence bound. E and F have exploratory evidence only.
F recovered a quadratic index invisible to ordinary quadratic decoding
and reconstructed a known tree from additive moments. A linear probe
bank removed the handpicked direction at increased storage cost.
With eight shuffled blocks, spectral root splitting and bottom-up
merging recovered wiring without supplied depth or balance. Deep
groups required more data than accurate prediction.
With nonzero linear paths, the uniform pilot used just two label
moments and the same merge at every node. The pure-product root
violates that visibility condition and needs additional information.
Starting from shuffled coordinates recovered most of the hierarchy
for disjoint full-support projections, but extracting the partition
was harder. Small samples can give explosive predictions even without
null coordinates. Independent inputs, axis-aligned groups and binary
nonlinear links remain assumptions of this last construction.
Suppressing weak products and bounding propagated variance improved
population R² in 239/240 fresh observable cells without changing any
wiring. The combination still failed on every pure-product control.
See the [variance panel](multilayer_sweeps.md#idea-f-evidence-and-variance-in-scalar-trees-2026-12-19-off-protocol)
and the research backlog below.
Independent replicates made agreement on whole subtrees measurable
without replay. For weighting the merge coefficients, agreement on
just the quadratic increment worked better in 229/240 observable
cells, but beat the earlier one-bank predictor in only 85/240.
Keep both for real-data comparisons, with recursive weighting revised
to avoid repeatedly discounting the same uncertainty.
[Unknown orthogonal axes](multilayer_rotated_axes.md): in the cyclic
Gaussian model the moments reduce the problem to a finite list, not
necessarily a unique function. A single mixed-parity Fourier feature
separates a fixed finite list almost surely in population.
In the [three-axis pilot](multilayer_sweeps.md#idea-f-rotated-axis-pilot-2026-12-21-off-protocol),
four fixed probes selected a good cubic in 67 of the 69 cases where
one was available at 4000 examples. Only 69 of 140 lists contained
one. Direct estimates of the cubic passed in 135 cases using ten
extra sums. These post hoc counts pool seven related teacher families.
The [joint correction](multilayer_sweeps.md#idea-f-joint-probe-correction-2026-12-21-off-protocol)
used fresh seeds and scored the final function. At 4000 examples,
increasing the probe count from four to 32 raised mean $R^2$ from .88656 to .96463 for a
single correction along coefficient and rotation directions. With
32 probes, fitting all harmonic coefficients using covariance
weights from the selected tree reached .99015 against .97509 for
direct cubic estimation. At ten probes or fewer Direct retained
the higher mean. Exact axis recovery remains a diagnostic. The
fourth-axis control still failed.
The [two-solve pilot](multilayer_sweeps.md#idea-f-measurement-weighting-without-a-tree-2026-12-21-off-protocol)
removed tree discovery from the estimator. At 4000 examples and 32
probes, fitting a preliminary polynomial and using its predicted
measurement covariance in the final solve averaged $R^2=.99118$
versus .98959 with tree weighting on the same fresh draws. Both
solves reuse the same additive sums. That comparison supplied
the harmonic output space.
The [component selection pilot](multilayer_sweeps.md#idea-f-choosing-polynomial-components-2026-12-22-off-protocol)
allowed all Gaussian polynomial degrees one through four. A first
prediction estimated measurement uncertainty for a choice among
127 subsets of seven rotation-invariant blocks. On the seven tree
families at 4000 examples it recovered the generating blocks in
138/140 cases and scored .98890 against .99061 with the harmonic
space given. On weak interactions it omitted a real cubic on every
seed and beat the supplied-space reference on 18/20. The score
of the final function remains the objective.
On eight varied 3D families, the independent 160-seed repeat
averaged .89706 using feature correlations alone, .95020 after
refitting the same components and .96396 when the first prediction
also guided the choice. Keeping all components led on targets
using every block. These fits still assume the input law, a
finite dictionary and dense model-based covariance calculations.
The [ordinary neuron pilot](multilayer_sweeps.md#idea-f-prediction-guided-neuron-selection-2026-12-22-off-protocol)
used unlabeled inputs to estimate the same relationships for fixed
absolute-value, sinusoidal and Gaussian activities. With 4000 labels
and 64000 reference inputs the selection rule reached .99443 when
the chosen neuron settings were available. At intermediate centers
and frequencies it averaged .66579 versus .83919 for a direct decoder
using the reference Gram. The failure appeared even when keeping
the first choice of groups fixed.
[Measuring the activities themselves](multilayer_sweeps.md#idea-f-activity-measurements-2026-12-22-off-protocol)
improved mean test $R^2$ on intermediate targets from .63601 to
.76195 on fresh paired seeds. Keeping all neurons in the first
activity fit reached .82957. For aligned targets, selection
improved on the full fit.
[Fixed-width turnover](multilayer_sweeps.md#idea-f-fixed-width-neuron-turnover-2026-12-22-off-protocol)
then allowed full labeled replay. On intermediate targets a fixed
34-neuron layer scored .84762. Fresh proposals with OBS selection
reached .98894 and survivor mutation including gains reached .99640.
Varying sinusoidal gains helped the wave target. Neither tested
residual-guided proposal rule beat its controls. Every growth arm
slightly hurt every aligned case.
[Testing the first batch of mutations](multilayer_sweeps.md#idea-f-deciding-when-to-evolve-2026-12-22-off-protocol)
then protected the original fit on all 64 aligned seeds while
retaining the full gain on all 192 intermediate cases. Repeated
checks stopped too early on some mixtures. The open questions
include how much adaptation a detectable residual warrants, how
to reduce replay and what a second layer can gain.
[Letting two-layer proposals compete](multilayer_sweeps.md#idea-f-competing-for-a-second-layer-2026-12-22-off-protocol)
helped when the protected neurons already spanned the hidden
variables. Splitting the prediction into contributions helped on
average, especially on a matched pair interaction. Neither version
beat unrestricted flat turnover across the group. After rotation,
both lost even to flat turnover with the same protected neurons.
[Discovering the parents first](multilayer_sweeps.md#idea-f-composing-after-turnover-2026-12-22-off-protocol)
gave a repeatable gain over keeping 17 survivors flat after rotation.
It still cost more accuracy to protect them. Keeping just four
improved final predictions and nearly matched unrestricted flat
continuation. Flat turnover with all examples throughout still led.
[Letting mutations read one surviving neuron](multilayer_sweeps.md#idea-f-direct-activity-as-a-mutation-2026-12-22-off-protocol)
allowed depth to emerge without a fixed first layer. The networks
used these connections, yet unrestricted flat mutation fit better
and predicted better on average after rotation. Offering fewer
connections narrowed the gap.
[Adding just one neuron before pruning](multilayer_sweeps.md#idea-f-one-extra-neuron-before-pruning-2026-12-22-off-protocol)
gave a different result. At the same evolved flat checkpoints,
using the current prediction beat raw proposals by .00872 and
.00857 in rotated test $R^2$ on two panels. Single activities and
signed contributions gave smaller gains. A separate challenge
with a periodic function of squared radius and a direct radial
term favored an engineered quadratic prediction followed by
Fourier features at the same width as flat evolution. Removing
the direct term left that two-stage fit unreliable. Discovering
the intermediate variable and paying for dependencies remain
distinct problems.
[Choosing the intermediate prediction](multilayer_sweeps.md#idea-f-choosing-what-to-pass-forward-2026-12-23-off-protocol)
by how well a second layer predicted on validation examples
improved final test accuracy in three panels, even as first-stage
accuracy fell. Five supplied groups included the full bank.
On rotated wave teachers even the best of the five in hindsight
lost to a flat decoder on average.

Ranking direction mutations by downstream error improved final
test $R^2$ by .01350–.01581 over immediate ranking at equal proposal
counts, with more decoder fits. The gain was concentrated on
rotated Abs teachers.
[Mutation fitness pilot](multilayer_sweeps.md#idea-f-mutating-directions-for-the-next-layer-2026-12-23-off-protocol)

On the rotated Wave Fourier repeat, replacing the evolved bank
with the exact bank gained .20718 in final test $R^2$ when the
first decoder fit noisy labels. The exact bank helped at
nonzero direct weight and lost on the fold link with zero
direct weight. Using hidden supervision on the exact bank
gained a further .48880, while using hidden supervision on the
evolved bank improved alignment and lowered final $R^2$ by
.03861. Rotated Abs gained from hidden supervision on the
evolved bank.
[Exact bank and supervision pilot](multilayer_sweeps.md#idea-f-exact-banks-and-hidden-supervision-2026-12-23-off-protocol)

With the exact Wave bank supplied, fitting the scalar by final prediction
error beat ordinary ridge and a validation-candidate-matched random search
on both zero-direct-weight tasks and both Fourier panels. Fold exceeded
$.9$ in all 128 runs and Wave in 74/128. Multiple initial directions helped
beyond corrections from the ordinary ridge start. On evolved activities
the mean gain was small and alignment remained weak. On California Housing
with raw coordinates, the single Ridge path nearly matched multistart
feedback, and the flat NEF had the highest mean test score.
[Scalar sensitivity feedback pilot](multilayer_sweeps.md#idea-f-scalar-sensitivity-feedback-2026-12-23-off-protocol)

Ranking Wave mutations after three scalar corrections helped at
equal proposal counts in both panels. The 32-round ordinary search
led at a comparable Fourier-fit budget. Correcting the scalar and
encoder directions jointly improved prediction from ordinary and
evolved banks. Evolved initialization showed an additional
descriptive gain and required more labels for ranking and more
computation. The zero-direct-weight Wave link remained difficult.
On Housing with 32 absolute-value neurons, Joint beat the
13-iterate Ridge path and the flat 256-neuron reference on
all ten overlapping splits. The remaining comparison is between
joint fits with linear and nonlinear outer readouts.
[Joint bank and scalar feedback pilot](multilayer_sweeps.md#idea-f-joint-bank-and-scalar-feedback-2026-12-23-off-protocol)

There is no established sample advantage over replay on the learned leaves.
See the [sweep log](multilayer_sweeps.md).
Every finding, positive or negative, is indexed with its evidence in
[`multilayer_paper_notes.md`](multilayer_paper_notes.md).
The literature novelty check is recorded in §6; citations in the text
reflect it, and anything it could not verify is listed there.

## 0. Guiding preferences and decisions so far

- **Prefer going back to true NEF and other biologically inspired
  mechanisms, and whatever is right, clean, simple, and natural.**  This is
  a general selection criterion for every idea and every implementation
  choice, not a ranking of the ideas below.  When two variants perform
  similarly, the one with the cleaner NEF reading wins; machinery that
  needs many knobs or special cases counts against an idea.
- First directions to pursue: **A** (closed-form AGOP coupling) and **B**
  (cross-fitted decode-then-re-encode).  C and D stay parked, not
  discarded.
- First step: the literature novelty check, before any experiment (done,
  §6).
- How much exact no-forgetting must survive is **undecided until accuracy
  evidence exists** (see §3 for what each idea costs).
- No idea is discarded or followed up without discussing it first.

## 1. Diagnosis: why everything so far fought back

What was tried (TR §3.8/§5.7/§5.8, C4/C4.1/C5): hidden layers are
*encode-only*; the next layer draws isotropic hypersphere encoders in the
previous layer's **activity space**.  Greedy loses 2–4 pp; every repair
(hybrid, target-prop, TPTT) re-introduced gradients to adapt encoders.

Three separate reasons, in decreasing order of importance:

1. **The hidden layer has no target.**  P4 says task structure enters only
   through `Y`, and P2 solves decoders only.  A hidden encode-only layer has
   neither, so no task information can reach it.  Hybrid/TP are just
   gradient ways of manufacturing a hidden target.
2. **Fixed-feature fully-connected depth adds little or nothing.**  Bietti
   & Bach (ICLR 2021, "Deep equals shallow for ReLU networks in kernel
   regimes") show that the random-feature (conjugate) and tangent kernels
   of deep fully-connected ReLU nets have the same eigenvalue decay, hence
   the same approximation properties, as their shallow counterparts.  The
   theorem is for ReLU, infinite width, and data on the sphere; a later
   preprint (Holzmüller & Schölpple, arXiv 2506.22429) extends it to
   activations smooth on either side of zero, which includes abs.  Neither
   covers data-dependent centers or finite width, so for our layers this is
   a strong expectation, not a proof.  It matches what we measured: the
   greedy result is not a tuning failure.  Depth can only pay through
   (a) **task-dependent hidden features** or (b) **architectural structure**
   (locality + pooling, weight sharing).
3. **Isotropic encoders in activity space are un-NEF.**  Real NEF never
   connects populations activity-to-activity with random weights.  It
   connects through a *decoded represented variable*:
   `W = E_{l+1} D_l^T` (low rank).  Equivalently: the rows of that weight
   matrix, the next layer's encoders in activity space, have covariance
   proportional to `D_l D_l^T`; they are drawn from `N(0, D_l D_l^T)`, not
   `N(0, I)`.
   Our `NEFNetwork` dropped exactly the part of NEF that makes composition
   work, and `RecurrentNEFLayer` kept it but had no analytic rule for what
   the state should decode.

Reframing: **multi-layer leenef = an analytic rule for the inter-layer
metric `M_l` (what the next layer is allowed to see), computed from
sufficient statistics.**  Layer `l+1` encodes `M_l^{1/2} h_l` (plus a skip).
Greedy is the degenerate choice `M_l = I`.

Design constraint that all proposals below satisfy: the composition must
contain the single layer as a special case (skip connection / `M -> I`),
so depth cannot lose by construction.

## 2. Candidate rules for the metric

### Idea A — closed-form AGOP coupling (analytic feature learning)

For a fitted abs (or ReLU) layer `f(x) = D^T |W x + b|`, `W = diag(g) E`,
`s(x) = sign(W x + b)`:

    J(x) = D^T diag(s(x)) W
    AGOP = (1/N) sum_x J(x)^T J(x)
         = W^T [ (S^T S / N) ∘ (D D^T) ] W          (∘ = Hadamard)

`S` is the N×n sign matrix.  Consequences:

- `S^T S` is a **third additive sufficient statistic**, the same shape and
  cost as `A^T A`, and it is **task-free**; the task enters only via `D`
  (P4 intact).  The AGOP of any task/column is available after the fact.
- No optimizer, no learning rate: one extra accumulation + one Hadamard.
- This is the Recursive Feature Machine mechanism (Radhakrishnan,
  Beaglehole, Pandit, Belkin, Science 2024: the AGOP reproduces the feature
  learning of trained nets; Beaglehole et al. 2024 "Deep RFM").  The
  mechanism is therefore **not ours**.  What the literature check did not
  find anywhere: a finite random-feature / ridge-readout form, the closed
  form from an additive sign-Gram statistic for piecewise-linear neurons,
  and a streaming/accumulated form.  The NEF reading: for a linear readout
  of activities the AGOP w.r.t. activities is `D D^T`, the covariance of
  the rows of the NEF connection weights `E_{l+1} D_l^T`.
- Published evidence is about metric iteration, not depth: the Deep RFM
  paper reports collapse diagnostics, **not** test accuracy versus number
  of layers.  Only the convolutional follow-up plots accuracy against
  layer count, with dataset-dependent gains.

Two uses:
- **Recursion on one population** ("multi-pass"): redraw encoders
  `e ~ M^{1/2} · hypersphere`, re-place centers, refit; repeat 2–5 times.
- **True depth**: AGOP of layer `l+1`'s predictor w.r.t. layer `l`'s
  output (n_l × n_l), so layer `l+1` re-encodes a task-shaped view of
  layer `l` instead of an isotropic one.

Where it should win: targets with low-dimensional relevant structure
(multi-index `y = g(Ux)`), tabular data, FC CIFAR.  Kernel/fixed-feature
methods need `d^k` samples there; feature learners need ~`d`.

### Idea B — cross-fitted decode-then-re-encode (NEF-proper stacking)

Layer `l` decodes a represented variable `z_l`; layer `l+1` encodes
`(x, λ z_l)`.  Simplest `z_l = ŷ_l`.

- Naive stacking fails because the layer interpolates the training set, so
  train-time `ŷ` is uninformatively perfect.  Ridge has an exact
  closed-form leave-one-out prediction:
  `ŷ_i^{LOO} = (ŷ_i − h_ii y_i) / (1 − h_ii)`,
  `h_ii = a_i^T (A^T A + λI)^{-1} a_i` — one extra pass with the Cholesky
  factor we already have.  "Analytic cross-fitting."
- Why this is real depth and not just boosting: for hierarchical targets
  `y = g(h(x))`, the heavily-regularized first solve recovers the learnable
  low-degree part (∝ `h`), and the second layer only has to fit a
  low-dimensional `g`.  This is the layer-wise mechanism in the three-layer
  feature-learning theory (Nichani, Damian, Lee 2023), which holds under
  that paper's specific assumptions.
- Prior art: deep stacking networks (Deng, Yu & Platt 2012) stack convex
  modules on input plus previous outputs without a cross-fit; deep forest
  (Zhou & Feng 2017) feeds three-fold cross-fitted class vectors plus the
  raw input to the next level; deep RVFL (Katuwal, Suganthan & Tanveer)
  stacks fixed random layers with direct input links and one closed-form
  output solve, with non-monotonic depth gains.  The check found no cascade
  that feeds the exact leave-one-out ridge prediction forward.
- Rank bottleneck: `ŷ` has only `d_out` dims.  Enrichments that stay inside
  P4/P6: one-vs-one margins from per-class Grams
  (`A^T A = sum_c A_c^T A_c` is additive), class×cluster sub-targets.

### Unified rule A+B (proposal, for discussion)

B has one awkward knob, the scale `λ` between `x` and `ŷ`, and A needs to
be told which space to act in.  Each resolves the other:

    layer l input      u_l = (x, ŷ_{l-1}^{LOO})          (u_1 = x)
    layer l encoders   e ~ N(0, M_l), hinges at data points
    layer l solve      D_l = ridge(A_l, Y)
    layer l metric     M_l = AGOP of f_l w.r.t. u_l  (sign-Gram closed form)

The metric over the joint `(x, ŷ)` space decides by itself how much each
neuron listens to the input versus the previous layer's decoded belief and
along which input directions.  One rule at every layer, no inter-layer
scale to tune, single layer recovered at `M = I`, `l = 1`.  In words:
**encoders follow the gradient of what they decode; layers pass on what
they decoded.**  With tied weights across layers the same rule is a
recurrent NEF population with a decoded belief state, and the statistics
pool over iterations (the link to D2).

Whether `M_l` should be estimated before layer `l` is fitted (from layer
`l-1`'s predictor, extended to the new coordinates) or by a second pass
of layer `l` on itself is an open design choice.

### Idea C — hierarchy by pooled local leenefs (P5 generalized)

`StreamingNEFClassifier` is already a one-layer 1-D convolutional leenef
with global mean pooling.  Generalize: local windows → fixed neurons →
**local** pool → reduce → local windows of the result → ...

- The reduction between stages comes from statistics we already hold:
  whitened top-k eigenvectors of `A^T A` (task-free), plus the supervised
  directions from Idea A/B (patch-level AGOP, cf. ConvRFM).
- Why our 2-stage ConvNEF failed (TR §5.10.7), as a hypothesis: unwhitened
  PCA-on-PCA with no supervised signal.  Thiry et al. (ICLR 2021) reach
  86.7–86.9 % CIFAR-10 with whitened 6×6 patch dictionaries (60k atoms)
  and a linear classifier, 88.5 % at depth 2 with a trained one-hidden-layer
  classifier — we sit at 78 %.  They do not report a no-whitening ablation,
  so "whitening is the decisive ingredient" is our conjecture, not theirs.
- Closest prior art for the hierarchy itself: PCANet (Chan et al. 2015,
  78.7 % CIFAR-10) and successive subspace learning (PixelHop, Chen & Kuo
  2019: local neighborhoods, pooling, Saab subspace reduction, supervised
  least-squares label-assisted units; 71–73 % CIFAR-10).  The core of C is
  known; only the coupling from our statistics would be new.
- This is the door the kernel theory leaves open for *fixed* features:
  locality + pooling hierarchies do enlarge the function class.

### Idea D — recursion

- **Fixed linear memory instead of a trained state.**  The NEF lineage's
  own answer: Legendre Delay Network / LMU (Voelker, Kajić, Eliasmith
  2019) — an analytically derived linear recurrence that optimally
  compresses a sliding window.  P1-compatible (fixed), replaces the K=10
  delay line by an arbitrary-length window; stacks via Idea C.  Published
  LMU results (97.15 % and 98.49 % psMNIST) train the downstream layers by
  gradient; the check found no fixed-memory-plus-ridge result.
- **Belief feedback.**  State = cross-fitted decoded belief
  `z_{t-1} = ŷ_{t-1}`; `a_t = φ(E [window_t, z_{t-1}])`.  Weight tying
  means statistics pool over time.  Fit by a few DAgger-style passes
  (each one analytic solve on the states the network actually produces),
  which directly attacks the "feedback noise compounds" failure of greedy
  recurrent NEF.

### Idea E — learn the hidden represented variable by sensitivity feedback

Status: one feasibility pilot (below); draft gate spec in
[`multilayer_hidden_variable_spec.md`](multilayer_hidden_variable_spec.md)
(G3, under discussion).

B forwards the layer's prediction of `y`.  That is the wrong variable
for a composition `y = g(h(x))`: the reader needs `h`, and a belief gets
*worse* as a proxy for `h` as it gets better at predicting `y`.  E lets
the hidden population decode its own variable `z = A_1 D_z` (encoders
still fixed), initialized at the ridge decode of `y`, and improves `D_z`
by Gauss–Newton steps:

1. fit layer 2 on `(x, z)`; take its leave-one-out residual `r` and its
   closed-form sensitivity `J_i = ∂f_2/∂z` at each training point (the
   belief column of the same per-sample gradient that §Idea A averages);
2. solve one weighted ridge problem for a decoder correction,
   `ΔD_z = (B^T B + reg I)^{-1} B^T r` with `B = diag(J) A_1`;
3. keep the step only if validation improves (the acceptance rule),
   else stop.

Every step is a ridge solve on fixed activities, and `B^T B`, `B^T r`
are additive statistics.  This is target propagation aimed at the
low-dimensional *represented variable* instead of at activities — the
part of NEF the earlier target-prop attempts skipped, and the reason
they needed gradient steps on encoders and an inverse of `abs`.  It does
send a `k`-dimensional signal from layer 2 to layer 1, so P2's "no
gradient flow between layers" becomes "no gradient *steps*"; that
change of wording has to be owned if E is adopted.  In NEF terms it is
an error signal on a decoded variable, scaled by the downstream
population's local gain.

Pilot (seed 777, off-protocol; `N = 4000`, width 1000 per layer, layer-1
alpha 0.1, in-sample corrections on top of a leave-one-out start):

| Task | Step | test `R^2` | corr(`z`, `h`) on test |
|---|---|---|---|
| `t2b_sin` | 0 (B with the best belief) | 0.680 | 0.889 |
| `t2b_sin` | 1 | 0.773 | 0.937 |
| `t2b_sin` | 2–8 | 0.772–0.774 | 0.939–0.940 |
| `t2a_cubic` | 0 | 0.447 | 0.864 |
| `t2a_cubic` | 1 | rejected | — |

Ceiling check on `t2b_sin`: regressing the **true** `h` on the same
fixed layer gives test correlation 0.951 at width 1000 and 0.986 at
width 4000.  So one closed-form step took the hidden variable from 0.889
almost to what that layer can represent at all (0.94 of 0.951), and the
remaining gap to the oracle belongs to the fixed layer's capacity for
the hidden feature, not to the feedback rule.  Open points: why the
first step is rejected on the heavy-tailed cubic target; honest
cross-fitting of the corrected variable; whether widening layer 1 or a
second hidden coordinate moves the ceiling; a `k > 1` hidden variable.

### Idea F — decode a contribution, not a marginal answer

For independent random signs $u,v$ and $y=uv$, predicting $y$ from
either sign gives zero. But the target $yv$ teaches a population seeing
only $u$ to decode $u$. The other input is a **training probe**, not
an extra input required by that population at inference.

For a block $b$, fix probes $c_b$ on its complement. A multi-output
ridge fit to the row-wise targets $y c_b$ estimates
$z_b(x_b)=\mathbb E[y c_b\mid x_b]$. If the blocks are independent
and the regression function is $\sum_j p_j(x_b) q_j(x_{\bar b})$,
this recovers the span of the $p_j$ when the matrix of overlaps
$\mathbb E[c_b q^\top]$ has full column rank and the population can
represent that span. A constant probe alone gives the marginal answer.
For vector targets take all output/probe products.

**A possible no-replay construction.** At a binary node with children
$L,R$, suppose each parent coordinate satisfies
$z_{b,j}=z_L^\top W_{b,j} z_R$. With fixed local probes $a_L,a_R$,
accumulate

$$
H_i=\mathbb E[a_i y c_i^\top],\qquad
T_{b,j}=\mathbb E[a_L a_R^\top y c_{b,j}].
$$

By conditioning, $H_i=\mathbb E[a_i z_i^\top]$. Independence of the
two blocks therefore gives $T_{b,j}=H_L W_{b,j} H_R^\top$. Recover
the coefficients by solving this small linear system in the observable
subspaces; use dual coordinates (or whiten) when decoding leaves.
Set $c_{\rm root}=1$. Multiplication is a fixed pair of square neurons:
$uv=((u+v)^2-(u-v)^2)/4$. No observed moment contains a fitted child
decoder. With frozen probes and a deterministic reconstruction rule,
merging sums and reconstructing is equivalent in exact arithmetic to
running **this estimator** on the union, not to fitting an arbitrary
nonlinear stack jointly by ridge. The same idea suggests a history /
continuation split for recurrence; tying transitions across cuts would
also require common state coordinates.

The real risks are observability, conditioning and cost. Even rank-one
parity has zero overlap with probes missing a factor of the complementary
product. Correlated blocks can create spurious rank. Stored cross-moments
cost $p_L p_R q_b$ numbers for probe widths $p_L,p_R,q_b$ per scalar
output. A two-block bilinear fit alone is not evidence for useful depth.

**Controlled depth diagnostic (exploratory, not a gate).** Supply a
balanced tree on four or eight independent Gaussian blocks. Each leaf
is an unknown unit projection $h_i$ of five coordinates, with loading
0.8 on the first, a random direction of length 0.6 on the next three
and zero on the fifth. Use
$h_b=(h_L+h_R+h_L h_R)/\sqrt 3$ internally and $y=h_L h_R$ at the
root, with independent noise of standard deviation 0.1 for fitting.
Each state is centered with unit variance. The marginal answer below
the root is zero, even with an arbitrarily rich population.

Set $u_b$ to the sum of first coordinates under node $b$ divided by
the square root of its leaf count. Use $a_i=(1,x_i)$ at leaves and
$a_b=(1,u_b)$ inside. Use the **opposite root half's** $u$ as context
throughout each half. This gives the learner favorable prior information:
common signs, a useful coordinate and a known grouping, not hidden labels.
Indeed $\rho_b=\mathbb E[u_b h_b]=0.8(2/3)^{\ell/2}$ at height
$\ell$ above leaves. At depth $j$ below a root child the context
target has conditional mean $k_b h_b$, $k_b=\rho_{\rm opposite}
3^{-j/2}$. Include a constant state exactly, using $\mathbb E[a_b]$
as the first column of $H_b$. The nonconstant parent coordinate in
these units is $z_L+z_R+z_L z_R/k_L$ below the root and
$z_L z_R/(k_L k_R)$ at the root. **Fit**, do not supply, these maps.
Use small ridge relative to squared signal singular values; even at
infinite sample size fixed ridge shrinks the transitions.

Separate the tests. Replace the context coordinate with independent
noise to remove observability. Keep the learned leaves but cross-pair
the tree (interleave halves) to test the grouping. Across that wrong
root partition a scalar bilinear link with constants has rank at most
two. The target's squared singular values are the pairwise products of
$(3\pm\sqrt5)/6$ (each correct half splits into its two children).
Thus even the best such wrong tree has population $R^2\le
(3+\sqrt5)/6$, not zero. Fit all flat multi-affine products on the
**same learned leaves**, allowing replay, to separate compression from
estimation quality. Also compare raw-input absolute-value and direct
interaction fits. Check reconstruction from merged shards against
joint fitting at every level. Good prediction alone is not a depth or
sample-efficiency advantage; record both the size of the stored moments
and the performance curve. No topology discovery is tested here.

**What normalization can change.** Scaling a hidden decoder and
inversely scaling its outgoing coefficients leaves the function
unchanged. A change of coordinates alone cannot fix the scale failure
in the eight-leaf pilot. But for *any* fitted tree in that pilot we
can compute its output RMS without another example. Write
$G_i=\mathbb E[(1,z_i)^\top(1,z_i)]$ for a fresh input. At a leaf
with intercept $d$ and weights $w$, the mean is $d$ and the second
moment is $d^2+\|w\|^2$ under the known centered isotropic input law.
For the fitted bilinear map $W$ on independent children,

$$
\mathbb E[z_b]=(1,\mathbb E[z_L])W(1,\mathbb E[z_R])^\top,\qquad
\mathbb E[z_b^2]=\mathrm{tr}(W^\top G_L W G_R).
$$

Compare the original prediction with the same prediction multiplied
by $\sqrt{(\sum y^2/N)/\mathbb E[z_{\rm root}^2]}$. This changes the
root gain, not the hidden directions. It costs one more additive sum.
It is **not** optimal calibration: noisy label energy includes noise,
an outlier can dominate it, and a useless model should often shrink
rather than be given the full target RMS. Test a useless context too.

**Replacing the preferred probe by a linear bank.** Retain the known
tree and product input law. Let $X_i$ concatenate all raw coordinates
below node $i$, and let $A,B$ be the two root children. Accumulate
the sums for

$$
M=\mathbb E[y X_A X_B^\top],\qquad
T_i=\mathbb E[y X_L\otimes X_R\otimes X_{\rm opposite}]
$$

for every internal node $i$ below the root, with children $L,R$.
The third factor is the entire opposite **root** half. If
$y=\gamma h_A h_B$ plus conditionally mean-zero noise, then
$M=\gamma\mathbb E[X_A h_A]\mathbb E[X_B h_B]^\top$. Use a leading
singular pair $u,v$ of $M$ to probe the left half with $v^\top X_B$
and the right with $u^\top X_A$. This is possible *after* accumulation.
Let $m_i$ denote the matching block of $Mv$ or $M^\top u$.

At leaves decode $z_i=m_i^\top X_i/\|m_i\|$. Carry
$b_i=\mathbb E[X_i z_i]$ (the unit decoder at a leaf). For each
internal node in the left half form

$$
q_L=\frac{b_L^\top m_L}{\|b_L\|^2},\qquad
q_R=\frac{b_R^\top m_R}{\|b_R\|^2},\qquad
q_{LR}=\frac{T_i[b_L,b_R,v]}{\|b_L\|^2\|b_R\|^2}.
$$

Use $u$ instead of $v$ on the right. Normalize this triple to unit
length, obtaining $w$. Decode $z_i=w_L z_L+w_R z_R+w_{LR} z_Lz_R$
and propagate $b_i=(w_L b_L,w_R b_R)$ by concatenation. Independence
and centering make the three regressors orthonormal in population.
Use $z_A z_B$ times $b_A^\top M b_B/(\|b_A\|^2\|b_B\|^2)$ at the
root; compare with matching the training RMS.

Why this can work: if each true non-root state is a centered unit
combination of the same three regressors, conditioning the probed
label on a subtree gives a multiple of its state. Marginalizing a
sibling retains only the corresponding linear coefficient. When
both children are recovered up to sign, contractions above recover
the three coefficients in those signed coordinates up to the common
multiplier. Normalizing removes its magnitude. This induction needs
nonzero signal along every path. A pure product below the root can
erase it. The method is equivariant to independent orthogonal changes
of input coordinates at the leaves (up to sign with a simple leading
singular value); test this on the same examples, not as extra seeds.
It is not free: each same-half pair of leaves appears once at its
lowest common ancestor in the third moments. With $k$ leaves per
half of width $d$, storing $M$, all $T_i$, the count and the label
square sum costs $(kd)^2+k^2(k-1)d^3+2$ scalars.

**Same-statistic control.** Read the same averages directly as
coefficients of a flat polynomial:

$$
\hat y_{\rm flat}=X_A^\top M X_B+\sum_i T_i[X_L,X_R,X_{\rm opposite}].
$$

These distinct monomials are orthonormal under the known product law.
For the equal-weight task let $p,r$ be the variance fractions in
linear and quadratic terms of one root child. Starting at $(1,0)$,
each internal level gives $(2p/3,(2r+p^2)/3)$. The flat population
projection therefore explains $p^2+2pr$: $8/9$ with four leaves and
$128/243$ with eight. The tree instead uses degree-two and degree-three
moments to infer terms of higher degree. Exceeding this ceiling tests
the value of nonlinear reconstruction, **not** superiority to arbitrary
flat estimators. Also compare the same reconstruction using the original
fixed probe instead of the singular pair, on both coordinate systems.

**Learning the wiring, including the root.** Hide the order of eight
leaf blocks. Keep the balanced binary shape, centered unit states,
independent isotropic inputs and product root. Before choosing any
connections, accumulate $y$ times every product of two or three
coordinates from **distinct** leaves, plus the count and label square
sum. At width five this is $\binom82 5^2+\binom83 5^3+2=7702$
scalars. Any candidate tree's bank can be extracted by reindexing.

1. **Root.** Score each of the 35 unordered four-against-four cuts
   by the leading singular value of its cross matrix. In population,
   same-half blocks vanish because the other root child is independent
   and centered. The true cross matrix is rank one. A wrong cut breaks
   it into two disjoint rectangles (one transposed), whose largest
   singular value is strictly smaller if every leaf has nonzero
   linear signal. This uses the particular root form, not just low rank.
2. **Siblings.** Within a candidate half, let $d_i=\|m_i\|$ and let
   $t_{ij}$ be the moment of the probed label times the two unit leaf
   decodes. For leaves meeting at node $v$ with state
   $h_v=a h_L+b h_R+c h_L h_R$, write the probed label's conditional
   mean there as $k_v h_v$. Let $p_i,p_j$ be the signed linear
   coefficients of the decoded leaves in their respective children.
   In population $d_i=k_v a p_i$, $d_j=k_v b p_j$ and
   $t_{ij}=k_v c p_i p_j$, so
   $t_{ij}/(d_i d_j)=c/(k_v a b)$. The arbitrary joint SVD sign
   changes the sign of the common ratio, not the grouping. For each
   of the three pairings fit one scalar $\tau$ to the four edges
   **between** pairs by minimizing $\sum(t_{ij}-\tau d_i d_j)^2$.
   Leave the two within-pair edges unconstrained. Choose the least
   residual. If a sibling ratio differs from the half's ratio, each
   wrong pairing mixes unlike ratios and cannot fit exactly.

There are $35\times3^2=315$ possible unordered wirings. Report exact
recovery, both pairings given the true root, and prediction separately.
Use the same bank fit and root RMS rule for inferred, supplied-root,
true and deliberately mispaired trees. Compare with pairing by largest
sum of within-pair $|t_{ij}|$. With equal-weight links the magnitude
heuristic also works in population. Stress it with pair coefficients
$(0.8,\sqrt{0.32},0.2)$ and half coefficients $(0.5,0.5,\sqrt{0.5})$:
siblings now have weaker interactions than cousins.

**Nonidentifiability control.** Keep equal-weight pairs but use
$(\sqrt3,\sqrt3,3)/\sqrt{15}$ at the next level. Each half is then
$(\prod_i(1+h_i)-1)/\sqrt{15}$ independently of its pairing. All
three candidates tie in population. A finite-sample winner here
is not evidence of discovered structure. More generally, the ratio
argument does not guarantee useful separation near equal ratios or
when a linear coefficient is small.

**Removing the shape and depth assumptions.** The distinct-leaf
moment bank does not assume a balanced tree. Keep the independent,
centered, isotropic leaf blocks, unit linear leaf states, centered
unit bilinear transitions with linear terms, and a nonzero multiple
of a product at the root. Assume every leaf has a nonzero linear path
to its root child. Neither the sizes of the two sides nor the depths
within them need be specified.

1. **Find the root without searching cuts.** Make the symmetric block
   matrix of all label-weighted pair moments with zero diagonal blocks.
   In true root order it has the population form

   $$
   P=\begin{pmatrix}0&M\\M^\top&0\end{pmatrix},\qquad
   M=\sigma u v^\top,\quad \sigma>0.
   $$

   Its extreme eigenvectors are $(u,v)/\sqrt2$ and $(u,-v)/\sqrt2$,
   each up to sign. Within each leaf take the inner product of the
   **two** eigenvector blocks. Its sign identifies the side, up to
   exchanging sides. A single eigenvector's signs would depend on
   the unknown leaf axes. Refit the singular pair on the resulting
   rectangular cross matrix, including when one side is a single leaf.
2. **Identify siblings by their relations to others.** Inside one
   side, use the preceding ratios $r_{ij}=t_{ij}/(d_i d_j)$, and set
   $s_i=d_i^2$. Start with one cluster per leaf. Give each cluster
   $U$ mass $s_U=\sum_{i\in U}s_i$ and let $r_{UV}$ be the mean of
   its cross ratios with $V$, weighted by $s_i s_j$. Merge the pair
   minimizing

   $$
   \frac{s_U s_V}{s_U+s_V}
   \sum_{C\ne U,V}s_C(r_{UC}-r_{VC})^2
   $$

   over other active clusters $C$. Update the merged row by a
   mass-weighted average. The cost measures the increase in weighted
   squared error from asking the two clusters to share an external
   interaction profile. Their mutual interaction is excluded.
3. **Reconstruct as clusters merge.** Initialize $c_i=d_i$ and
   $z_i=(m_i/d_i)^\top X_i$. For a merge form
   $q=(c_U,c_V,c_U c_V r_{UV})$, set $c_{U\cup V}=\|q\|$ and use
   $q/\|q\|$ as coefficients on $(z_U,z_V,z_U z_V)$. This reduces
   the bank formula even at finite sample size: the propagated
   $b_U=m_U/c_U$ by induction, where $m_U$ stacks the original
   leaf moments. Substitution gives the mass-weighted ratio above.
   A simultaneous flip of the singular pair flips both decoded
   root children; their product retains the target sign. Match the
   product's scale to training-label RMS as before.

**Population argument.** Assign each non-root internal node its
common-ancestor ratio. Suppose adjacent internal nodes within each
side have different ratios. At any stage where clusters are genuine
subtrees, siblings have identical ratios to every other cluster and
cost zero. For non-siblings, at least one cluster lies strictly
inside a child of the pair's lowest common ancestor. Pick a third
cluster in the other branch of that child. It sees the child and the
ancestor respectively, with different ratios, so the cost is positive.
A sibling pair always exists in a nontrivial remaining binary tree.
Any order of zero-cost merges therefore recovers the same tree up to
child order. The exchangeable example violates separation: even
different **shapes** within the root sides can give the same function.

This is a sufficient condition, not a finite-sample guarantee. When
each linear coefficient has magnitude $1/\sqrt3$, an additional
level divides a descendant's squared linear signal by three. A deep
branch can become ambiguous even when predictions barely change.
Score exact labeled trees, unlabeled shapes, depth, recovered subtrees
and prediction separately. The pilot still fixes eight blocks and a
binary model family; it does not infer block boundaries or arbitrary
graphs. The number of stored moments is still cubic in block count.

**One rule including the root.** What if the regression function
is $\gamma h_{\rm root}$ and **every** internal state satisfies
$h_v=a_v h_L+b_v h_R+c_v h_L h_R$, with no special product node?
Assume centered unit states, nonzero linear paths, independent centered
isotropic blocks and unit linear leaf projections as above. Coefficients
and scale may have either sign. No leaf or node target is supplied.
Write $k_v$ for $\gamma$ times the product of linear coefficients
on the path down to $v$, with $k_{\rm root}=\gamma$. Independence
and centering give

$$
z_v=\mathbb E[y\mid X_v]=k_v h_v.
$$

In this case marginal answers themselves compose. Store the count
and sums for just two averages, for $i\ne j$:

$$
m_i=\mathbb E[yX_i],\qquad M_{ij}=\mathbb E[yX_i X_j^\top].
$$

These are the target cross-moment and off-block entries of the
label-weighted Gram. No centering of the label or diagonal blocks is
needed here. Set $s_i=\|m_i\|^2$ and

$$
r_{ij}=\frac{m_i^\top M_{ij}m_j}{s_i s_j}.
$$

If $v$ is the lowest common ancestor of $i,j$, then
$r_{ij}=c_v/(k_v a_v b_v)$. Indeed, $m_i=k_i e_i$ for true unit
leaf axis $e_i$. In the cross-moment only the interaction at $v$
survives, with the two linear paths below $v$; dividing by the
leaf factors cancels those paths. Use the same external-profile
merge criterion over **all leaves together**, including the final
merge. No spectral root split. With adjacent ratios distinct, the
preceding population proof applies to the entire tree.

The normalization constants also cancel. Decode $z_i=m_i^\top X_i$
at leaves. At **every** merge, including the last, use

$$
\boxed{z_v=z_L+z_R+r_{LR}z_Lz_R},\qquad
r_{LR}=\frac{\sum_{i\in L,j\in R}s_i s_j r_{ij}}
{\left(\sum_{i\in L}s_i\right)\left(\sum_{j\in R}s_j\right)}.
$$

For the correct grouping in population, substitute
$z_L=k_v a_v h_L$ and $z_R=k_v b_v h_R$. This recovers $k_v h_v$,
so the last output is the regression function in its original units.
No final gain, inverse, eigendecomposition or second pass is needed.
The interaction is again implementable by polarized squares. For
$B$ blocks of width $d$ the stored scalar count is
$1+Bd+\binom{B}{2}d^2$ (741 for eight width-five blocks). This
counts additive statistics, not the peak memory of the merge search.

Two different failures matter:

- If adjacent ratios equal $r$, the operation is associative:
  $1+r z_v=(1+r z_L)(1+r z_R)$. Rebracketing can leave the function
  unchanged. This is ambiguity about **structure**.
- If a linear path vanishes, its leaf moments vanish and the ratio
  is undefined. In particular with a pure product root, flipping
  the sign of a descendant interaction can change the function
  without changing **either** moment: within-side pair blocks vanish
  and cross-side blocks see only linear paths. This is ambiguity
  about the **function**, even with the tree supplied. Finite samples
  generally hide the zero behind noise. The previous third-order
  construction addresses a different regime, not a redundant cost.

**Pilot contrasts.** Score raw predictions first. Treat RMS matching
as an additional-statistic control, not part of the estimator. Compare
with direct linear-plus-pair readout, rank-one pair projections without
pooling, and the inferred tree's exact degree-two truncation
$\sum_i z_i+\sum_{i<j}r_{\mathrm{LCA}(i,j)}z_i z_j$. Only the last
contrast keeps the fitted low-degree terms identical. For population
linear and quadratic variance fractions $(p_v,f_v)$, start at $(1,0)$
and propagate
$p_v=a_v^2p_L+b_v^2p_R$ and
$f_v=a_v^2f_L+b_v^2f_R+c_v^2p_Lp_R$.
Their sum at the root is the population projection ceiling through
degree two. A finite test score is not itself a population bound.
Expect weak linear paths to impair both ratio estimation and wiring;
retain negative scores, including when the true tree is supplied.

**Starting from coordinates, not blocks.** Suppose all coordinates are
independent, centered and of unit variance. The leaf projections have
disjoint supports, but their number, widths and membership are hidden.
Keep the preceding nonzero linear paths and require nonzero interaction
ratios at the nonlinear nodes, distinct across adjacent nonlinear nodes.
For an active coordinate $i$ of leaf $g$, $m_i=k_g e_{gi}\ne0$. Then

$$
\frac{M_{ij}}{m_i m_j} =
\begin{cases}
0 & i,j\text{ in the same linear projection},\\
r_{\mathrm{LCA}(g,h)} & i\in g,\ j\in h,\ g\ne h.
\end{cases}
$$

The first case follows because the conditional mean given the entire
leaf is linear: each term in the pair moment has a centered independent
factor. The second is the earlier cross-block identity entry by entry.
Thus a linear projection is a merge of arbitrary arity with ratio zero.
Any binary refinement of that sum is equivalent. At population level
one could even read off the groups from the zero entries alone.

The same external-profile rule can recover both levels of organization
at once. Work in exact arithmetic on the active support, representing
each nonsingleton linear group as one multifurcation. Any two children
of the same parent have identical external profiles. For nonsiblings at
least one lies strictly below a child of their common ancestor; a third
active piece in a different branch of that child witnesses the two
distinct adjacent ratios. Thus zero-cost merges join siblings. A partial
sum inside a multifurcation is another child with the same external
profile. Induction recovers every group and nonlinear subtree, not a
unique bracketing within groups. Coordinates with zero loading carry
no information about their assignment. Under these assumptions they
have zero first moment and zero pair row; the converse need not hold
outside this model.

**Finite-sample test.** Shuffle all $p$ coordinates and keep only
$1+p+\binom p2$ additive scalars. Run the unmodified merge rule, with
no statistical cut, support oracle or grouping step in prediction.
For a *separate* estimate of the partition, report maximal subtrees in
which every merge satisfies

$$
|\hat r_{LR}|\|\hat m_L\|\|\hat m_R\|
\le \sqrt{\left(\|\hat m\|^2+\sum_{i<j}\hat M_{ij}^2\right)
             \log(n)/n}.
$$

The left side is the norm of the fitted quadratic coefficients across
the split, not the ratio alone. This scale-equivariant heuristic is
not a calibrated test. Score both the presence of the true groups as
subtrees and the partition actually extracted, ignoring nulls only for
structural scoring. Neither criterion substitutes for prediction. In
particular, a near-zero empirical $m_i$ can give a huge ratio even
when the population coordinate is irrelevant.

**Why bounded pair strengths do not bound predictions.** Conditional
on a fitted tree, let $V_U$ be the variance of its state on independent
fresh coordinates, $s_U=\|\hat m_U\|^2$ its linear variance and
$G_U=V_U/s_U$. Leaves have $G_i=1$. The two children are independent
and centered. With $q=\hat r_{LR}\sqrt{s_Ls_R}$,

$$
V_P=V_L+V_R+\hat r_{LR}^2 V_LV_R
   =V_L+V_R+q^2G_LG_R.
$$

The same merge adds just $q^2$ to variance through degree two.
Although $q$ is a projection of the empirical pair matrix onto unit
directions, neither child gain is bounded by that projection. A weak
linear component under a noisy nonlinear subtree can amplify even a
modest interaction. These variances are computable from the fitted
tree, without inputs or labels. For the *true* conditional-mean
hierarchy, $V_U\le\mathrm{Var}(y)$ by total variance. That is a
necessary condition, not a certificate of a correct fit.

**Variance-constrained composition.** Fix the inferred tree and leaf
coefficients. Apply one factor $t\in[0,1]$ to *all* interaction ratios.
Each degree-$d$ monomial comes from joining $d$ leaves by exactly
$d-1$ products. Addition carries terms unchanged. If $H_d$ denotes
the fitted degree-$d$ component before contraction, then

$$
f_t=\sum_{d\ge1}t^{d-1}H_d,\qquad
V(t)=\sum_{d\ge1}t^{2(d-1)}\mathbb E[H_d^2].
$$

The second equality uses orthogonality of distinct square-free
monomials under the product input law. This is also $f_1(tX)/t$
for $t>0$. The limit at zero is the linear part. Thus one can find
the largest feasible factor by scalar bisection using the variance
recursion alone. There is no need to expand the polynomial. Every
child variance is at most its parent's, so one root constraint bounds
all nodes. It also lets one bad branch suppress the rest of the tree.

Use $B=\sum y^2/n$ as a plug-in budget (one additional additive sum,
822 scalars total). Keep $t=1$ when feasible. If even $V(0)>B$,
flag infeasibility and return the linear part scaled by
$\sqrt{B/V(0)}$. This is an upper limit, not a requirement to spend
unused energy. The labels are centered in population; $B$ includes
training noise and is itself a noisy estimate, especially under
high-order products. It is **not** a guarantee against large errors
or individual predictions. Even if $B$ equaled the clean target
variance, a sign-reversed perfect fit would satisfy the bound.

Compare with multiplying only the final output by
$\min(1,\sqrt{B/V(1)})$ when $V(1)>0$. When both bind, both have the
same variance; the difference in population error is entirely due to
their different target covariance. Separately, make the earlier
linear-group diagnostic operative: zero each interaction whose
quadratic strength falls below or equals that threshold, irrespective
of decisions below it. This **evidence cut** costs no extra statistics.
Compare it alone and before the budget. Neither procedure refits wiring.
Compare also with truncations: recovering a useful low-degree predictor
is different from recovering useful depth.

**Independent evidence for a merge.** Can we measure agreement on a
function, not just a coefficient? Use one half of the examples to
propose a topology. On each of four independent eighths fit the same
tree with that fold's own moments. Conditional on the teacher and
proposal, compare the resulting functions on an independent input
from the product law. No evaluation examples are needed. For folds
$a,b$, write $K_v^{ab}=\mathbb E_X[z_v^a z_v^b]$. At a scalar leaf,
$K_i^{ab}=m_i^a m_i^b$. At an internal node,

$$
J_v^{ab}=r_v^a r_v^b K_L^{ab}K_R^{ab},\qquad
K_v^{ab}=K_L^{ab}+K_R^{ab}+J_v^{ab}.
$$

This is the variance recursion with two possibly different fits.
Centering and independence kill mixed terms. The matrix $J_v$ is the
Gram of the four interaction increments $r_v z_Lz_R$. Replace each
child $K$ in $J$ by the sum of its leaf Grams for the **quadratic**
comparison; otherwise the **full** comparison includes the inherited
higher orders. An increment at one node is orthogonal to an increment
at any other node on the same tree: their monomials span different
lowest common ancestors.

For measurement only, cap each increment's norm at its own fold's
label RMS. Scale both corresponding Gram row and column; do not feed
this cap back into the recursion. This keeps the measured replicate
second moment finite under finite label energy even with unstable
ratios. Let $W_a$ denote a capped increment, $D$ the mean diagonal of
its Gram and $S$ the mean over ordered off-diagonal entries. Then

$$
\mathbb E[S]=\|\mathbb E W_a\|^2,\qquad
N=(D-S)/4,\qquad \|\bar W\|^2=S+N.
$$

Here $N$ estimates the integrated variance of the **four-fit mean**.
For estimating $\mathbb E W_a$ with a scalar multiple of that mean,
the optimal constant under squared loss is signal power divided by
signal plus noise power. Try the plug-in weight
$\rho=S_+/(S_++N)$, zero when the denominator vanishes. It is not a
probability. Even for scalar Gaussian noise with zero mean, $\rho>0$
when the absolute one-sample $t$ statistic exceeds one, about 39% of
the time with three degrees of freedom, regardless of noise scale.

**Transfer is the experiment, not an identity.** Apply each weight
once to the corresponding ratio fitted on **all** examples on the
proposed tree. Compare with no weighting, the hard cut, and the two
together, always with the same final budget. Keep the original pooled
discovery baseline to measure the cost of splitting. Reproducible bias
can look reliable, the pooled fit is not the mean of the four fits,
and weighting both ancestor and descendant can charge for descendant
noise twice. The weights are independent of proposal data *given the
tree* under i.i.d. sampling, not independent of the final coefficients.

**Research backlog (hypotheses, not results).** Keep these alternatives
distinct so that a failure of one mechanism does not dispose of the
others. These are proposals for discussion, not additional results.

| Question | Candidate mechanism | Discriminating check |
|---|---|---|
| How does agreement transfer to real data? | Retain the pooled hard cut and local quadratic weighting. Revisit recursive weighting with a correction for repeated shrinkage. | Compare on the same train/test splits, accounting for the cost of splitting and storing replicate banks. Check input dependence before interpreting model-based Grams as actual agreement. |
| Can the constraint be local? | Penalize changes in well-supported quadratic strengths more than changes in uncertain ones, charging each merge its propagated cost $q^2G_LG_R$. Account for ancestors before allocating a budget; do not give every branch the entire label energy. | With a weak and a strong branch in one teacher, measure lost signal on the strong branch versus common contraction at matched total variance. |
| Can we preserve the measured orders? | Separate the fitted degree-two truncation $D$ from the inferred continuation $f-D$. Under the product law these are orthogonal. Spend at most $B-\mathrm{Var}(D)$ on the continuation when positive, and handle an over-budget $D$ explicitly. | Compare $D+\lambda(f-D)$ with common contraction, including cases where the continuation should be turned off, not just capped. This does not by itself detect invisibility. |
| Does agreement transfer across sample sizes? | Recombine the four evidence banks into two halves in all three pairings, keeping the proposal fixed. Compare cross-products for the larger and smaller fits. | A systematic change in estimated mean increments signals fold-size bias. Pairings reuse data; they are not independent replicates. |
| Can each source of uncertainty be charged once? | Compute the raw tree first and shrink its orthogonal increments only at readout, rather than multiplying each term by all its ancestors' and descendants' relevant weights. Compare separate weights for an increment's quadratic and higher-order parts. | Isolate attenuation on correct deep branches. Raw high-order increments can still explode, so account for their variance separately. |
| Can the original one-bank method estimate uncertainty? | Separate the sampling error of the projected pair moment from uncertainty in the child directions. Estimate the former conditional on fixed directions before accounting for selection. | Compare with independent evidence at changing dimension, noise and path strength. Extra variance sums count toward storage; the existing cutoff is not a significance test. |
| Can one recognize linear populations before fitting ratios? | Rows of the augmented matrix $[m\mid M]$ with a zero diagonal in $M$ are proportional within a true linear group. Compare row directions or rank-one residuals without dividing by tiny $m_i$. | Test signed and near-null loadings, and separate mixed groups from oversplitting. Null rows have no direction. Check whether membership and prediction improve together. |
| Can we detect when to abstain or change estimators? | Look for weak marginal signal relative to pair energy or disagreement across shards. Retain direct quadratic decoding as a fallback; use context-conditioned higher moments when marginal signals disappear. | Contrast weak roots, product twins and irrelevant inputs. The two-moment bank cannot recover information it discarded: context probes must be accumulated ahead of time or require replay. |
| What survives outside an axis-aligned product law? | Separate rotations that mix true groups from skewed dependent inputs and overlapping fixed leenef activities. Whitening is not independence. | First isolate which identity breaks: zero within-group moments, common external profiles or the variance recursion. Compare to known-group controls before using a neural front end. |
| Can we soften the choice of components? | The [component rule](multilayer_rotated_axes.md#choosing-polynomial-components-off-protocol-design) makes a hard decision among 127 options. Consider a mixture of their predictions or continuous block weights. | Compare against hard selection and the full fit. Include weak effects and fully occupied spaces. Account for solve cost as the number of groups grows. |
| When can discovering structure compensate for limited measurements? | The hidden 4D control still leaves nine unmeasured directions even on the true harmonic support. A compositional model could couple these coefficients to observable terms. | Keep structural discovery and prediction from successive fits open. Test on matched sums and score predictions even when multiple structures agree. |

**Missing neurons and turnover.** The [selection, compression and
replication notes](multilayer_paper_notes.md#25-cross-links-to-neuron-selection-compression-and-replication)
motivated the [fixed-width pilot](multilayer_rotated_axes.md#fixed-width-neuron-turnover-off-protocol-design).
It compared proposals under common greedy batch deletion, including
changes to frequencies and widths. The pilot used labeled replay.
Keep the following questions separate.

| Question | Candidate mechanism | Discriminating check |
|---|---|---|
| What should happen after the first check passes? | The [stopping pilot](multilayer_rotated_axes.md#when-to-evolve-a-population-off-protocol-design) supports a single check. Test whether the initial excess explained variance can set a budget or whether a second independent batch should confirm a stop. | Preserve the single check and fixed rounds. Include graded effects, especially waves. Count every batch inspected and separate evidence for a missing feature from the cost of replacing existing units. |
| Can growth use fewer historical labels? | Precompute sums for a larger candidate pool, or fit new candidates on an independent later stream. | Compare with full replay and a wider unpruned decoder, charging all measurements. A genuinely new neuron generally needs label moments outside the original span. |
| Can a prediction guide proposals beyond local mutation? | Vary both the source of parents and the perturbation rule. Preserve simple mutation and fresh draws as controls. | Hold the number of evaluated candidates fixed. Distinguish a useful proposal from improvements due to OBS survival. |
| Does adjusting the scalar while ranking neuron changes discover better activities? | [Joint feedback pilot](multilayer_sweeps.md#idea-f-joint-bank-and-scalar-feedback-2026-12-23-off-protocol). During8 passed at equal proposal counts. The ordinary Post32 search led at a similar Fourier-fit budget. | Favor more proposals at the tested budget. Keep joint local correction as a separate way to learn activities, and retain evolved initialization as a descriptive advantage with added labels and cost. |
| Does the Housing Joint gain need a nonlinear outer readout? | Joint won all ten overlapping splits against the 13-iterate Ridge path and flat 256-neuron reference. Both the adapted encoders and the Fourier readout can add nonlinearity. | Hold the 32-neuron bank, splits, starts and choice budget fixed. Fit a Joint path with a linear readout and refit a linear readout on the selected Fourier path's frozen representation. Compare on fresh splits and preserve the descriptive scope of overlapping splits. |
| Can a candidate earn the cost of its parents? | Treat the last user of a parent as responsible for the space released when the connection is removed. Contrast a choice of raw or decoded input for the same template with fixed proposal quotas. | Count every activation once, including shared parents. Preserve the flat option and test dependence by removing routes and refitting. Keep simple forwarding and signed contributions distinct. |

**First test beyond polynomials.** The [pilot](multilayer_sweeps.md#idea-f-prediction-guided-neuron-selection-2026-12-22-off-protocol)
tested the proposal below. Its [follow-up](multilayer_sweeps.md#idea-f-activity-measurements-2026-12-22-off-protocol)
tested using the activities as measurements.

Can the first prediction guide a second fit when the candidate functions
are ordinary neuron activities? The distinction between what we measure
and what we predict may be useful here. With fixed probes $g$ and
candidate activities $\phi$, the previous rule needs the map
$A=\mathbb E[g\phi^\top]$ and a working covariance of $y g$. On an
independent, unlabeled reference sample we can estimate the map and
substitute first-fit predictions for the unknown clean labels in the
covariance calculation. Keep the label noise term explicit. This costs
reference inputs and computation even if the labeled sums stay additive.

1. Check this substitution on the polynomial pilot against its exact
   integrals. Keep the input law and the small subset search fixed.
2. Change the candidate functions. Start with small groups of biased
   `abs`, `cos_sin` and `gauss` neurons. Keep `square` as the interaction
   control and `step` for a distinct routing test. Include a target with
   a bend or localized peak between the supplied features. Under
   misspecification, predictions can miss a systematic residual.
3. Score held-out predictions on shared draws. Compare the full fit,
   refitting a fixed choice and letting the first prediction change the
   choice. Include a conventional single-layer decoder and account for
   its statistics and the reference sample separately.

Keep the small search as a control for continuous weighting. A separate
test of a repeatable layer rule should ask whether a decoded prediction
can generate useful new activities on the next pass. Check the cost of
replay, gains beyond a second fit and when to stop. Structural discovery
remains a separate route for functions that the probe bank underspecifies.

**Separate diagnostic: the balanced quadratic in G1.** This is a
single-input index problem, not the independent-block theorem. Write
$h=x^\top Sx/\sqrt{2d}$, $x\sim\mathcal N(0,I)$, $S=S^\top$,
$S^2=I$, $\mathrm{tr}(S)=0$. In Frobenius-orthonormal coordinates on
traceless symmetric matrices, let
$F=(xx^\top-\|x\|^2 I/d)/\sqrt{2}$ and $s=S/\sqrt d$.
Then $\langle F,s\rangle=h$ and $\mathbb E[FF^\top]=I$. There are
209 coordinates at $d=20$; off-diagonal products use polarization,
not a learned rotation. By invariance within each eigenspace,
$\mathbb E[yF]=\mathbb E[yh]s$ for $y=g(h)$. The multiplier is
$3+12/d$ for $h^3$ and $t(1+2t^2/d)^{-d/4-1}$ for $\sin(th)$.
For $\cos(th)$ it vanishes by exchange of the eigenspaces.

For the latter link consider the label-weighted Gram
$C=\mathbb E[(y-\mathbb E y)FF^\top]$. Put
$e=2t^2/d$, $q=1+e$, $\phi=q^{-d/4}$. Tilting the Gaussian by
$\exp(ith)$ gives mass $\phi$ and complex covariance
$(I+i\sqrt e S)/q$ for $t>0$. Taking the real part of the Gaussian
fourth moment gives, for every unit traceless symmetric matrix $B$,

$$
\langle B,CB\rangle =
\frac{\phi}{q^2}\left(1-e\,\mathrm{tr}(BSBS)
-\frac e2\,\mathrm{tr}(BS)^2\right)-\phi .
$$

Since $\mathrm{tr}(BSBS)\le 1$ and $\mathrm{tr}(BS)^2\le d$,
only $\pm s$ minimize this expression. For even $d\ge4$, a commuting
direction orthogonal to $s$ attains the next eigenvalue: the gap is
$t^2 q^{-d/4-2}$ (0.544 at $t=1.5,d=20$). These formulas use **raw**
links; positive standardization rescales the gap. Negating the link
swaps the extremes; a mixture of cosines can cancel the gap. This is
not a universal selector. Finite-sample identification, and whether
a scalar reader exploits it, are separate empirical questions.
The reader trained on a learned index still needs data; the index
diagnostic does **not** establish replay-free composition.

Related work (bounded search, not novelty evidence): [Wang, Nichani
and Lee](https://arxiv.org/abs/2311.13774) on learning hierarchical
polynomials by gradient descent; [Peng et al.](https://arxiv.org/abs/2304.05305)
on hierarchical sketches for densities; [Rabusseau et al.](https://arxiv.org/abs/1511.01442)
on subtree/context rank and [spectral recurrence](https://arxiv.org/abs/1807.01406);
[Hefny et al.](https://arxiv.org/abs/1505.05310) on predictive states.

### NEF and biological readings

Read against the guiding preference in §0:

- **B is NEF composition taken literally.**  A population represents `x`,
  a decoder computes a function of it, and the next population encodes
  that decoded variable alongside a communication channel for `x`.  The
  only addition is the cross-fit, which answers "what does the next
  population see during fitting" honestly.
- **A in activity space reduces to NEF connection weights.**  For a linear
  readout the metric is `D D^T`, the covariance of the rows of
  `W = E_{l+1} D_l^T`.  The sign-Gram
  `S^T S` is a co-activation count of neuron gate states (for ReLU
  literally how often two neurons are on together), so the AGOP is a
  Hebbian co-activity statistic weighted by decoder similarity.
- **The analytic solve is the batch counterpart of NEF's own learning
  rules.**  PES is local error-driven decoder learning on the same squared
  error (convergence is proven only in restricted settings, Voelker 2015);
  Voja (Voelker, Crawford & Eliasmith 2014) moves encoders toward observed
  inputs, which is what data-driven centers and data-adapted encoders
  already do in one step.  A multi-layer rule that can be stated as "the
  batch form of a local rule" is preferable to one that cannot.
- **NEF itself does not say what a hidden population should represent.**
  The designer specifies represented variables and functions; the check
  found no NEF-lineage non-gradient rule for discovering them.  That gap is
  exactly what A and B fill.
- **Gated linear networks are the closest biologically motivated
  relative** (Veness et al. 2021; dendritic gated networks, Sezener et al.
  2021).  Every neuron predicts the target directly, fixed random
  half-spaces of the *raw input* gate which weights apply, and layers pass
  predictions forward: no backprop, 98 % MNIST in one pass, reduced (not
  zero) forgetting.  Their local learning is iterative, not a closed-form
  solve.  An abs neuron is already a gated linear unit,
  `|w·(x − d)| = sign(w·(x − d)) · w·(x − d)`, so the unified rule above
  is an analytic-solve relative of this family in which the gates also see
  the decoded belief.
- **D1 is the NEF lineage's own memory** (Legendre delay network), and
  NEF's third principle (dynamics through recurrent decoded connections)
  is the template for D in general.

## 3. What survives of the six principles (must be stated up front)

| Property | A (AGOP) | B (cross-fit stack) | C (hierarchy) | D (recursion) |
|---|---|---|---|---|
| P1 encoders fixed | fixed after each redraw; data+task-adapted | yes | yes | yes |
| P2 analytic solve, no gradient flow | yes (closed-form gradient of the *predictor*, no optimization) | yes | yes | yes |
| P3 additive statistics | within a pass; + `S^T S` | per layer | per stage | pooled over time |
| P4 task only via Y | yes (`S^T S` task-free) | yes | yes | yes |
| P6 exact no-forgetting | **only above frozen couplings** | **only if lower decoders frozen** | task-free reductions: yes | same as B |

The unavoidable cost: whenever a lower layer's coupling changes, the
statistics above it are stale and need a data replay (or a two-phase
"representation, then accumulate" protocol).  Task-free couplings
(whitening, LDN) keep full additivity; task-shaped ones do not.

## 4. Proposed falsification order (cheap first)

- E0 (minutes, CPU): diagnostics of the existing greedy stack — hidden
  activity spectrum, effective rank seen by layer 2, matched-budget
  comparison — to confirm diagnosis 1.2/1.3.
- E1 (minutes–1 h, CPU): synthetic targets with known structure where
  fixed features provably fail: multi-index `g(Ux)` (tests A) and
  hierarchical `g(h(x))` (tests B, and A-in-depth).  Gate: coupled leenef
  must clearly beat the widest single layer at fixed N and track a tuned
  MLP.  If this fails, the whole direction is dead cheaply.
- E2: MNIST / Fashion / CIFAR-10 FC under the sl_clean protocol, matched
  neuron budgets, 5 seeds; + a tabular set.
- E3: hierarchy (C) on CIFAR-10 and recursion (D) on row-sMNIST / psMNIST,
  only if E1–E2 pass.

## 5. Honest risks

- A is known science re-derived in leenef form; the novelty is the
  statistic/closed form/NEF reading and the streaming properties, not the
  mechanism.
- There is **no published evidence that depth helps** beyond metric
  iteration in the fully-connected setting.  E1's hierarchical target is
  the decisive test, and a negative outcome there is a real possibility.
- On MNIST the headroom is small; the visible wins, if any, will be on
  CIFAR-10 FC, tabular, and synthetic compositional targets.
- C is the most likely to move headline image numbers but is the least
  "new primitive".

## 6. Literature novelty check (2026-12-07)

A bounded web search by a delegated research agent (one pass plus one
follow-up).  "Not found" means not found in that search, **not**
established novelty; anything headed for a manuscript needs a deeper check.

| Claim | Verdict | Closest prior art |
|---|---|---|
| A: gradient outer product as feature-learning mechanism, also between layers | known | RFM (arXiv 2212.13881, Science 2024), Deep RFM (arXiv 2402.13728), convolutional RFM (arXiv 2309.00570) |
| A: sign-Gram `S^T S` as additive task-free statistic; finite random-feature / ridge form; streaming form | not found | — |
| A: depth improves test accuracy | no fully-connected evidence | convolutional RFM Fig. 6B, dataset-dependent |
| B: cascade on input plus cross-fitted predictions | known for forests | deep forest (arXiv 1702.08835); deep stacking networks (no cross-fit); deep RVFL (arXiv 1907.00350) |
| B: exact leave-one-out ridge prediction as the feed-forward signal | not found | — |
| B: enriched represented variables (pairwise margins, sub-targets) | not found | — |
| Unified A+B rule | not searched specifically | — |
| C: pooled local fixed-feature hierarchy | known core | PCANet (arXiv 1404.3606), PixelHop (arXiv 1909.08190), Thiry et al. (arXiv 2101.07528) |
| D1: fixed Legendre memory + analytic readout | memory known; combination not found | LMU (NeurIPS 2019), arXiv 2102.11417 |
| D2: cross-fitted belief feedback | not found in this form | — |

Reference points from that search (different protocols, not directly
comparable): RFM beats the Laplace kernel on a 121-dataset tabular
benchmark; a later variant reports 85.1 % vs 83.7 % average accuracy on 120
UCI datasets (arXiv 2507.05644).  Gradient-free or local-learning CIFAR-10
numbers: deep forest 61.8–69.0 %, HSIC bottleneck 59.4 %, forward-forward
59 %, PixelHop+ 72.7 %, PCANet 78.7 %, whitened patches 86.7–88.5 %.

Corrections this check forced on earlier drafts of this memo: the
deep-equals-shallow theorem is narrower than "provably a no-op"; Thiry et
al. report 86.7–88.5 %, not ~89 %, and do not isolate whitening; MacNeil &
Eliasmith 2011 is not the PES-convergence reference; Deep RFM gives no
depth-versus-accuracy evidence.

Still unverified: the deep stacking network MNIST errors (1.78 % one
module, 0.83 % ten modules with fine-tuning) could not be checked against
a primary PDF; the venue of arXiv 2506.22429; exact per-dataset values in
the RFM and convolutional RFM figures.
