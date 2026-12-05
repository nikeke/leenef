# Research ledger — negative results and parked ideas

Scope: the three research branches opened in November 2026
(`research/neuron-selection`, `research/replication`,
`research/compression`) and the earlier attempts they revisit.  This
file exists so that failed and unfinished ideas are not lost.  Rules:

- An entry is never deleted.  If later evidence changes the verdict,
  append a dated line.
- "Confirmatory" means preregistered, 10 seeds, archived rows.
  "Exploratory" means a probe: single or few seeds, validation or
  prequential scores only, unreviewed code.  Exploratory negatives are
  leads, not conclusions.
- Detailed numbers live in the linked notes, sweep logs and result
  files; this ledger is the index.

Sources: [`neuron_selection_notes.md`](neuron_selection_notes.md),
[`neuron_selection_sweeps.md`](neuron_selection_sweeps.md),
`results/neuron_selection/`, `explorations/neuron_selection/` (probe
scripts and their raw outputs in `results/`), and on the other two
branches `docs/replication_notes.md` and `docs/compression_notes.md`.

## 1. Negative and null results

Differences are test accuracy in percentage points unless stated.

### 1.1 Earlier attempts (before this work)

| # | Idea | Outcome | Diagnosis |
|---|---|---|---|
| N1 | RL recentering of "dead" neurons (`NEFAVRAgent._recenter_dead`, `min_relative` sweep) | Null | Low mean activity is not the cost of removing a neuron (N3); only the bias moved, the direction stayed random; Gram rows were zeroed under `forget_factor` with no age correction, so the solved system describes no dataset.  Diagnosis is by code reading plus N3; the repair is untested. |
| N2 | Continual-learning `growing` (add $n/T$ neurons per task; SSUP-II §5.3) | 19.7 % against 95.5 % for `first_task` | New neurons have no cross-moments with earlier tasks.  SSUP-II attributes the failure to relative neuron counts and concludes that the encoder must never change mid-stream; deletion is in fact exact, and only growth is unsafe.  Rewording pending evidence (P5). |
| N3 | Forgetting by low activity or small decoder magnitude | Confirmatory (NS-1 pruning panel).  Fashion-MNIST, 2000 → 1000 neurons, relative to a random layer of 1000: activity −0.14, magnitude +0.31, exact OBS +0.74.  2000 → 250: +0.25, +0.79, +2.38. | These criteria are not the refit loss.  The exact single-deletion cost is $\lVert d_i\rVert^2 / [(G+\lambda I)^{-1}]_{ii}$. |
| N4 | Leenef predictive coding of natural text (original compression experiments, outside this repository) | Worse than n-gram models | Recorded from the original notes; not re-run here. |
| N5 | Original compression headline "1.4–1.9× against the best byte codec" | Not a negative result, a weak comparison | Byte codecs expand 12-bit symbols; the fair margin was 0.29–0.75 bits per step against a Bayesian AR coder, single seed, ideal codelengths. |

### 1.2 Directed growth (NS-1, confirmatory unless marked)

Final accuracy minus the random-proposal arm, global family, width
1000, generation 12, 10 seeds.  MNIST was registered as exploratory.

| # | Proposal arm | Fashion-MNIST | CIFAR-10 | MNIST | Reading |
|---|---|---:|---:|---:|---|
| — | Residual pHd (the passing arm) | +1.65 | +2.27 | +1.29 | Reference. |
| N6 | AGOP-shaped directions | +0.30 | not run | +0.13 | The layer's own gradient outer product is nearly useless as a proposal distribution under selection. |
| N7 | First-order residual means | −0.64 | not run | −1.22 | Worse than random at width 1000 (helps at 250 on Fashion-MNIST only): too few distinct directions. |
| N8 | Unsupervised PCA directions | −0.20 | not run | +1.01 | Dataset-dependent: most of the MNIST gain needs no labels, none of the Fashion-MNIST gain survives without them. |
| N9 | pHd proposals with random retention (no OBS) | +0.18 | −0.13 | +0.34 | Directed proposals are not better neurons on average; selection is necessary. |
| N10 | Within-class shuffled residuals | +0.34 | +1.24 | +1.02 | Class-level second moments carry part of the gain; sample-level pairing carries the rest (most on Fashion-MNIST). |
| N11 | Patch-restricted pHd over random patch proposals | +0.52 | +0.52 | +0.54 | Small.  A 5×5 patch leaves the residual moment little room. |

### 1.3 One-shot pool and prune (NS-2, confirmatory)

| # | Claim tested | Outcome |
|---|---|---|
| N12 | A 5000-neuron layer selected from one 10000 residual-directed pool beats a random layer that fits within the same wall-clock time | **Failed.**  The unpruned 10000-neuron receptive-field layer scored +0.37 (Fashion-MNIST) and +0.69 (CIFAR-10) higher and fit faster. |
| N13 | Residual-directed proposals beat matched random proposals under identical OBS | Passed on Fashion-MNIST global (+0.67), **failed on CIFAR-10 patch (−0.02)** at up to 1.8× the fit time. |
| N14 | (descriptive) Pruned pool against the same pool unpruned | The unpruned pool always wins: pruning to half costs 0.1–0.7. |

What NS-2 does *not* refute: at a fixed inference width, iterated
selection is worth 2–4× neurons (§3, P1).

### 1.4 Probes (exploratory)

| # | Idea | Outcome | Script |
|---|---|---|---|
| N15 | Model-free proposals from per-class input moments ("label pHd") | Works on MNIST (96.80 against 95.46 validation for random, pool 4000 → 1000), null on Fashion-MNIST (87.49 against 87.24).  Continual variants cannot rely on class moments alone. | `probe4_oneshot.py` |
| N16 | One pruning pass instead of twelve generations | Gets most, not all, of the gain; three rounds close the gap on validation.  Not a negative, but the "one round is enough" reading failed in NS-2 (N12). | `probe4_oneshot.py` |
| N17 | Distilling a CNN teacher (98.7 %) into a 4000-neuron layer | Teacher logits no better than one-hot labels (96.6 against 96.8); teacher-labeled shift augmentation hurts.  The student is feature-limited, not label-limited. | `probe2.py` |
| N18 | Ridge strength from sufficient statistics alone (GCV, Gaussian evidence) | Both choose 3–10× too much regularization for accuracy; −0.1 to −0.3 on MNIST and Fashion-MNIST, −0.3 to −0.8 on CIFAR-10. | `probe5_stat_alpha.py` |
| N19 | Online turnover as fast adaptation (Mackey–Glass with regime switches, 3000-sample window) | About 0.1 bit per sample; a wider fixed bank is better.  Confounded with window length. | `probe6_online_turnover.py` |
| N20 | Replacing the whole bank with fresh neurons on recent centers | Null on every series. | `probe6_online_turnover.py` |
| N21 | Residual pHd directions in an 8-lag delay embedding | Null against random candidates under identical OBS. | `probe6_online_turnover.py` |
| N22 | Trace multiplier $10^{-6}$ with float32 statistics | Numerically unusable online: the OBS inverse loses positivity and a wide bank diverges while $N<k$. | `probe6_online_turnover.py` |

### 1.5 Prequential neuron turnover (CT-1, 2026-12-05)

See `docs/compression_sweeps.md` and `results/compression/ct1/` on
`research/compression` at `d0b8787`.

| # | Claim tested | Outcome |
|---|---|---|
| N23 | A turnover bank of width 200 beats the best tested fixed bank within its calibration-time budget on all four low-noise sources | **Practical gate failed.** Turnover beat fixed-800 on Mackey–Glass, Lorenz, and Rössler, but cost +0.0519 ideal bits per symbol on Hénon. The width gate passed separately: turnover beat fixed-200 on all four, with median paired scoring-time ratios of 8.07–8.26 on this host. |
| N24 | Turnover is more helpful under drift than under stationary dynamics (exploratory follow-up to N19) | With a lag window long enough to include every tested delay and matched 3000-target histories, the turnover advantage was smaller after both switches than in paired stationary segments. This does not establish faster adaptation. |
| N25 | Turnover improves on a tuned quadratic AR control for low-noise Hénon (descriptive) | Quadratic AR scored 3.7501 ideal bits per symbol versus 3.8892 for turnover. These are predictive scores, not encoded file sizes. |

## 2. Known defects in completed panels

- **Ridge grid truncated on CIFAR-10.**  NS-1 and NS-2 search trace
  multipliers up to $10^{-2}$; at width 5000 the validation optimum is
  $1.3\cdot10^{-2}$ to $3.2\cdot10^{-2}$ (about +0.3 in level).  All
  arms share it.  Extend to $10^{-1}$ in any future CIFAR-10 panel.
- **NS-2 budget control was not time-matched.**  The random-width
  ladder stopped at 10000 neurons, which used 50–70 % of the
  finalist's fit time.  A wider control would only strengthen N12.
- **Exposed test sets.**  NS-2 and the MLP comparator were designed
  after NS-1 and Paper I results on the same official test sets.

## 3. Parked ideas

Status key: *ready* (specified, can be handed to an implementer),
*sketch* (needs design), *blocked* (waits on another item).

### Neuron selection and plasticity

| # | Idea | Status | Evidence so far and what is missing |
|---|---|---|---|
| P1 | **Fixed-inference-budget claim.**  Selected layers match random layers 2–4× wider. | ready | NS-1 confirms selected 1000 > random 3000 for global features (+1.1, +1.5).  NS-2 receptive-field cells are descriptive: selected 1000 is 0.3–0.4 below random 4000; selected 5000 is 0.25–0.3 above random 10000.  Missing: a preregistered patch-family panel with more rounds, the extended ridge grid, and a control at equal *inference* cost rather than equal fit time. |
| P2 | **Integer, multiplier-free layer** (plan item A3).  $\lvert g z\rvert = g\lvert z\rvert$, so with data-driven biases the gain only reshapes the ridge metric.  Sparse ternary encoders with unit gain compute $\lvert\sum\pm x_j-\theta\rvert$ with integer adds; int8 decoders; integer inputs. | ready | Single-seed MNIST probe (`probe3.py`), width 4000: 784 / 64 / 24 / 8 / 4 nonzeros give 96.9 / 96.8 / 97.0 / 96.6 / 96.4 (dense float 96.8).  Never run as a panel: it was queued behind the growth gate and then behind NS-2.  Missing: 10 seeds, other datasets, ternary candidates under OBS, decoder quantization, a real integer kernel with measured latency.  Also the route to bit-exact decoding for compression (P14). |
| P3 | **Sparse inference path and measured size/latency.**  Receptive-field neurons have 25 or 75 nonzeros; stored sparsely a neuron costs 36 or 86 scalars including its decoder row. | sketch | Arithmetic only: about 49× fewer scalars and multiply-adds than the two-layer MLP at equal CIFAR-10 accuracy.  The fair gradient-trained competitor at that budget is a small convolutional network. |
| P4 | **Streaming plasticity with a probation cohort** (A4).  Newborn neurons accumulate in shadow under exponentially weighted statistics with age-aware bias correction and are admitted by OBS when mature; then replace `_recenter_dead` in NEF-AVR. | sketch | Mechanism untested.  N19 warns that selection gains so far are slow, not adaptive. |
| P5 | **Growth without forgetting in continual learning** (A5): synthesize the missing cross-moments of new neurons from additive per-class input moments $(n_c,\mu_c,\Sigma_c)$ ("moment replay"). | sketch | N15 shows class moments are informative on MNIST only.  Would settle the SSUP-II wording (N2). |
| P6 | **Cohort-wise residual fitting.**  Keep each pair's cross-moment over the data seen since the younger neuron was born and solve cohorts in sequence on residuals. | sketch | Exact for each cohort's own window, but a cohort that never saw old inputs can still perturb old predictions.  Idea only. |
| P7 | **Asymptote of turnover.**  How far does width-equivalence grow with rounds (NS-1: 12 generations; probe 6: still improving at 11)? | sketch | Related prior art: enhanced incremental ELM, OP-ELM, orthogonal least squares. |
| P8 | **Supervised gradient-free convolutional filters.**  Residual-weighted patch moments pooled over positions as ConvNEF filters, with OBS on channels. | sketch | Motivation: locality is worth more than directions (N11, N13), and ConvNEF filters are currently unsupervised PCA or k-means (compare N8).  Highest accuracy ceiling, no evidence yet. |
| P9 | **Evidence-based add/delete rule** (sparse Bayesian learning, Tipping–Faul) and evidence for choosing width. | sketch | N18 limits it to regression and coding, where the marginal likelihood is the objective. |
| P10 | Remaining NS-1 design arms never run: recentered local pHd, proposal mixtures, width 5000 against the tuned MLP with many generations. | sketch | NS-2 covers width 5000 with up to three rounds only. |

### Replication of existing networks

| # | Idea | Status | Evidence so far and what is missing |
|---|---|---|---|
| P11 | **Negative control** (B1): plain logit regression with and without teacher-labeled augmentation, 10 seeds. | ready | Frozen teacher zoo is built and reviewed (one- and three-hidden-layer ReLU MLPs, small CNN, random forest); no real-data teacher has been trained.  N17 predicts no gain. |
| P12 | **Black-box directed replication** (B2), **kink harvesting** (B3: locate teacher hinges by line queries; $\mathrm{relu}(z)=\tfrac12 z+\tfrac12\lvert z\rvert$), **white-box transplant and depth collapse** (B4), **payoff ledger** (B5: size, depth, operations, "adopt then adapt" by exact accumulation). | blocked on P11 | Lowest expected payoff of the three topics so far: a single fixed-feature layer needs more width than the network it copies unless a prior or selection supplies it.  Stretch items: a liquid or CfC time-series teacher; ConvNEF students. |

### Compression (pure leenef part)

| # | Idea | Status | Evidence so far and what is missing |
|---|---|---|---|
| P13 | **Decoder-mirrored neuron turnover in the predictive coder** (C2), with fair same-symbol baselines (C1). | **active** (chosen 2026-12-05) | Probe 6: on stationary chaotic series a 200-neuron bank with turnover matches or beats a fixed 800-neuron bank after about ten rounds (1.8–2.1 bits per sample over a fixed 200 bank).  Hénon pilot (3 seeds, 512 symbols): 6.02 bits per symbol against 7.70 for an adaptive order-0 coder; the AR control was not calibrated. |
| P14 | **Bit-exact decoding** (C5): float64 deterministic path or the integer predictor of P2. | blocked on P13 | Turnover inside a codec only works if encoder and decoder make identical selections on every machine. |
| P15 | **Categorical head** (C4) against the Gaussian cell code; **evidence as a data-free criterion** (C3). | sketch | See N18 and P9. |

**2026-12-05, P13 update:** CT-1 is complete (N23–N25). A fixed replay
window with matched forgetting and a doubling turnover schedule are
parked as ways to reduce full-history replay costs. P14 was not tested.

### Paper and code follow-ups

| # | Item |
|---|---|
| P16 | SSUP-II: replace "never change the encoder mid-stream" with the precise statement (deletion exact, growth lacks cross-moments) once P5 or P13 supplies evidence. |
| P17 | SSUP-I: check whether the bias section states that per-neuron gain under `abs` with data-driven bias is a column scaling that acts only through the ridge metric. |
| P18 | SSUP-I: check whether the CIFAR-10 ridge search reached above $10^{-2}$ (see §2). |
| P19 | `rl.py::_recenter_dead`: revisit only with an exact-saliency, age-aware replacement (P4). |
