# Multi-layer / recursive leenef — idea memo

Started 2026-12-07 on branch `multi-layer` (base `d1ad798`).  This is the
living design note for the multi-layer effort: ideas, their status, and
the decisions taken.  Execution logs and results go elsewhere once
experiments exist.

**Status (2026-12-07): ideas only, nothing run, nothing discarded.**
Literature citations below are from memory and are being verified by a
dedicated novelty check; treat every reference and number as unverified
until §6 records the outcome.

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
- First step: the literature novelty check, before any experiment.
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
2. **Fixed-feature fully-connected depth is provably a no-op.**  Bietti &
   Bach (ICLR 2021, "Deep equals shallow for ReLU networks in kernel
   regimes"): the random-feature/NTK kernels of deep FC ReLU-type nets have
   the same RKHS as the shallow ones.  Random-on-random can only reshuffle
   constants, never add function class.  So the greedy result is not a
   tuning failure; it is the theorem.  Depth can only pay through
   (a) **task-dependent hidden features** or (b) **architectural structure**
   (locality + pooling, weight sharing).
3. **Isotropic encoders in activity space are un-NEF.**  Real NEF never
   connects populations activity-to-activity with random weights.  It
   connects through a *decoded represented variable*:
   `W = E_{l+1} D_l^T` (low rank).  Equivalently: the next layer's encoders
   in activity space are drawn from `N(0, D_l D_l^T)`, not `N(0, I)`.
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
  Beaglehole, Pandit, Belkin, Science 2024: AGOP reproduces the feature
  learning of trained nets, "deep neural feature ansatz"; Beaglehole et al.
  2024 "Deep RFM").  What would be ours: the closed form from an additive
  sign-Gram statistic for piecewise-linear neurons, the identification with
  NEF decode-re-encode (for a linear readout of activities the AGOP w.r.t.
  activities is exactly `D D^T`), and the streaming/accumulated form.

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
  feature-learning theory (Nichani, Damian, Lee 2023).  Lineage: deep
  stacking networks (Deng & Yu 2011), which lacked the cross-fit.
- Rank bottleneck: `ŷ` has only `d_out` dims.  Enrichments that stay inside
  P4/P6: one-vs-one margins from per-class Grams
  (`A^T A = sum_c A_c^T A_c` is additive), class×cluster sub-targets.

A and B combine: `z_l = (top-k AGOP directions of x, ŷ_l^{LOO})`.

### Idea C — hierarchy by pooled local leenefs (P5 generalized)

`StreamingNEFClassifier` is already a one-layer 1-D convolutional leenef
with global mean pooling.  Generalize: local windows → fixed neurons →
**local** pool → reduce → local windows of the result → ...

- The reduction between stages comes from statistics we already hold:
  whitened top-k eigenvectors of `A^T A` (task-free), plus the supervised
  directions from Idea A/B (patch-level AGOP, cf. ConvRFM).
- Why our 2-stage ConvNEF failed (TR §5.10.7): unwhitened PCA-on-PCA with
  no supervised signal.  Thiry et al. (ICLR 2021) show whitening is the
  decisive ingredient for gradient-free patch methods (~89 % CIFAR-10 with
  whitened patch dictionaries + linear readout) — we sit at 78 %.
- This is the door Bietti's theory leaves open for *fixed* features:
  locality + pooling hierarchies do enlarge the function class.

### Idea D — recursion

- **Fixed linear memory instead of a trained state.**  The NEF lineage's
  own answer: Legendre Delay Network / LMU (Voelker, Kajić, Eliasmith
  2019) — an analytically derived linear recurrence that optimally
  compresses a sliding window.  P1-compatible (fixed), replaces the K=10
  delay line by an arbitrary-length window; stacks via Idea C.
- **Belief feedback.**  State = cross-fitted decoded belief
  `z_{t-1} = ŷ_{t-1}`; `a_t = φ(E [window_t, z_{t-1}])`.  Weight tying
  means statistics pool over time.  Fit by a few DAgger-style passes
  (each one analytic solve on the states the network actually produces),
  which directly attacks the "feedback noise compounds" failure of greedy
  recurrent NEF.

### NEF and biological readings

Read against the guiding preference in §0:

- **B is NEF composition taken literally.**  A population represents `x`,
  a decoder computes a function of it, and the next population encodes
  that decoded variable alongside a communication channel for `x`.  The
  only addition is the cross-fit, which answers "what does the next
  population see during fitting" honestly.
- **A in activity space reduces to NEF connection weights.**  For a linear
  readout the metric is `D D^T`, i.e. `W = E_{l+1} D_l^T`.  The sign-Gram
  `S^T S` is a co-activation count of neuron gate states (for ReLU
  literally how often two neurons are on together), so the AGOP is a
  Hebbian co-activity statistic weighted by decoder similarity.
- **The analytic solve is the fixed point of NEF's own learning rule.**
  PES (error-driven local decoder learning) converges to the least-squares
  decoder; Voja moves encoders toward observed inputs, which is what
  data-driven centers and data-adapted encoders already do in one step.
  A multi-layer rule that can be stated as "the fixed point of a local
  rule" is preferable to one that cannot.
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
  mechanism.  Needs a literature check (Luna) before any claim.
- Evidence that *depth* beyond metric iteration helps is thin even in the
  RFM literature.  E1's hierarchical target is the decisive test.
- On MNIST the headroom is small; the visible wins, if any, will be on
  CIFAR-10 FC, tabular, and synthetic compositional targets.
- C is the most likely to move headline image numbers but is the least
  "new primitive".

## 6. Literature novelty check

Pending.  Scope: prior art and reported numbers for A (recursive feature
machines and the gradient-outer-product literature, any random-feature or
streaming form), B (deep stacking networks, deep/stacked ELM and RVFL,
deep forest cascades, leave-one-out stacking), C (whitened patch methods,
convolutional kernels), D (fixed Legendre memory with analytic readout),
verification of the theory citations in §1–§2, and NEF-lineage or other
biologically inspired gradient-free routes to depth that this memo may be
overlooking.  Record the verdict per claim here when it lands.
