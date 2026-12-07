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

**2026-12-05, exploratory follow-up to N23–N25** (probes 7–12 on
`research/compression`, `explorations/compression/`; one fresh seed and
two ECG records, unreviewed).  The Hénon loss in N23 is a start-up
transient: fixed banks stop improving after about 3000 symbols, the
turnover bank improves at every turnover and leads from symbol 8000 on.
At 100000 symbols a 200-neuron turnover bank ends between fixed banks
of 1600 and 3200.  These readings are registered for testing as CT-2;
until then N23 stands as the confirmatory result.

| # | Idea (exploratory, compression probes) | Outcome | Script |
|---|---|---|---|
| N26 | Short replay windows instead of full history | Nearly free on synthetic sources at 10000 targets; on ECG a 2000 / 5000 / 10000 window costs about 0.20–0.26 / 0.06–0.11 / 0.02–0.06 bits per sample. | `probe9_bounded.py` |
| N27 | More candidates per turnover (800) or a five-times faster cadence | 0.07–0.19 bits better at 4–10 times the time with full replay; not a substitute for width (turnover at 400 is better and cheaper). | `probe7_frontier.py` |
| N28 | Replace a whole fixed bank once with units centered on later history, no selection | Helps on Rössler (0.22) and Hénon (0.07), null or slightly worse on Mackey–Glass, Lorenz and ECG.  Consistent with N20; shows the CT-1 fixed banks were handicapped by early centers on two sources. | `probe12_refresh.py` |
| N29 | Turnover on ECG beyond width 400 | Saturates: turnover at 800 is within 0.01 of 400 on both records.  The limit there is not bank quality (window, variance model, nonstationarity are candidates). | `probe8_ecg.py` |

**2026-12-06, correction to the follow-up above.**  The probes it
summarizes used the truncated CT-1 ridge ($10^{-5}$), which penalized
wide random banks more than the turnover bank.  At a tuned ridge and
100000 symbols (probe 13, one seed) the 200-neuron turnover bank sits
near a random bank of 3200 on Mackey–Glass and Rössler, between 800 and
1600 on Lorenz, and **below 800 on Hénon** (3.161 against 3.129), which
saturates near 3.04 for any bank of 1600 or more.  "Ends between fixed
banks of 1600 and 3200" is therefore wrong as a general statement.

| # | Idea (exploratory) | Outcome | Script |
|---|---|---|---|
| N30 | Selection on a saturated low-dimensional source (Hénon, tuned ridge) | Turnover at 200 loses to a random bank of 800; turnover at 800 ties random banks of 1600 and 3200. | `probe13_tuned_ridge.py` |
| N31 | Conditional-variance column on a synthetic source | Neutral on Lorenz (+0.01 whole stream, −0.02 after 20000 symbols); it helps on ECG only (0.05–0.26 bits, see P20). | `probe14_hetero.py` |

**2026-12-06, P20 update:** probed (probes 14–15): on two ECG records
the variance column lowers a random bank of 800 by 0.11–0.13 bits, the
turnover bank of 200 by 0.10–0.12 and linear AR by 0.08–0.14, and
composes with turnover unchanged.  Adopted into the CT-2 scorer.
External coders on the same samples (real bytes): FLAC 4.68 / 4.98,
WavPack 3.87 / 4.32 bits per sample; leenef ideal codelengths are
0.4–0.8 below WavPack.  No codec exists yet (P14).

### 1.6 Turnover at a long horizon (CT-2, 2026-12-06) and probes 17–20

See `docs/compression_sweeps.md` and `results/compression/ct2/` on
`research/compression` at `c9b64ba` (probes at `e0fcd68`).  CT-2 is
confirmatory: 2612 rows, ten held-out streams per family, tuned ridges,
Holm over fifteen tests; twelve were supported (turnover at 200 units
against a random 800 on Mackey–Glass, Lorenz, Rössler and ECG, also
when frozen after 20000 targets; turnover at 800 against a random 3200
on all families but Lorenz).  The negative and null parts follow.
N32 and N33 are narrow misses of a comparator four times as wide (0.6
to 1.9 % of the rate), not evidence that selection fails there:

| # | Claim tested | Outcome |
|---|---|---|
| N32 | Turnover at 200 beats the registered random 800 on Hénon (confirmatory) | **Not supported**, as expected from N30: +0.018 bits whole stream (1 of 10 streams won), +0.057 when frozen after 20000 targets (0 of 10).  Turnover at 200 sits at a random bank of 754–822 units there. |
| N33 | Turnover at 800 beats the registered random 3200 on Lorenz (confirmatory) | **Not supported**: +0.013 bits, 0 of 10 streams won. |
| N34 | Retention without selection (random survivors, same candidates) | No gain over a fixed bank of the same width in any family; slightly worse. |
| N35 | Wider turnover keeps paying (descriptive) | Saturates: 800 against 400 units is +0.001 to −0.045 on the synthetic sources and +0.025 (worse) on ECG. |
| N36 | Windowed replay (10000 rows) is free (descriptive; revises N26) | Costs 0.03–0.04 bits in every family at 100000 symbols. |

Exploratory (probes 17–20; calibration seeds and ECG records 100, 112,
208, one or two test streams per family; code reviewed after the runs):

| # | Idea | Outcome | Script |
|---|---|---|---|
| N37 | One-shot pruning of a 3200-unit random bank to 200 instead of iterated turnover | Worse than turnover frozen at the same time in 10 of 10 comparisons after that time (+0.03 to +0.31 bits), at about 30 times the cost.  The original "remove low-contributing neurons" attempts were of this kind. | `probe17_mechanism.py` |
| N38 | Annealed (doubling) turnover cadence after 4000 targets (P22) | Worse than simply freezing at 20000: the events between 4000 and 20000 targets carry most of the gain. | `probe17_mechanism.py` |
| N39 | AGOP-shaped candidate directions | Help at window 4 (Hénon) and on one ECG record, hurt at windows 8–20 (+0.10 on Mackey–Glass, Lorenz, Rössler); softened or mixed variants are near neutral.  Mutation of survivors is the consistent winner instead. | `probe17_mechanism.py` |
| N40 | Resuming turnover immediately on a transferred bank (CT-2 early schedule) | Worse than leaving the bank frozen on all four synthetic sources: OBS on a few hundred rows discards good units. | `probe17_mechanism.py` |
| N41 | A bank selected on one ECG record used on another patient | Works for a similar record (3.250 against 3.257 online), fails for a dissimilar one (3.878, worse than a random 800).  Pooling two records with mutation repairs most of it (3.733). | `probe17`, `probe20` |
| N42 | A bank selected for one regime, frozen, after a regime switch | Collapses (7.6 and 6.9 bits against 2.2 before), worse than a random 800.  Turnover with a 10000-row window recovers to 3.2 and 2.5; the forgetting-only control is missing. | `probe19_switch.py` |
| N43 | Selected against backprop-trained hidden layer of equal width | Unresolved.  The first comparator was 0.10–0.86 bits worse than the selected bank, but its recipe was shown to be weak; no conclusion. | `probe20_backprop.py` |

## 2. Known defects in completed panels

- **CT-1 ridge grid truncated.**  Every source selected the smallest
  trace multiplier offered ($10^{-5}$); the synthetic sources prefer
  about $10^{-7}$ (0.1–0.3 bits per symbol lower for every arm).  The
  ordering of arms was unchanged in a one-seed check, but CT-1 levels
  and contrasts are not tuned values.
- **CT-1 fixed banks take their centers from the first 500 windows**
  while turnover candidates use recent data (N28).
- **CT-1 wall-clock comparisons** charge fixed banks a solve every 100
  targets although they stop improving early; time ratios are specific
  to that choice.

- **Ridge grid truncated on CIFAR-10.**  NS-1 and NS-2 search trace
  multipliers up to $10^{-2}$; at width 5000 the validation optimum is
  $1.3\cdot10^{-2}$ to $3.2\cdot10^{-2}$ (about +0.3 in level).  All
  arms share it.  Extend to $10^{-1}$ in any future CIFAR-10 panel.
- **NS-2 budget control was not time-matched.**  The random-width
  ladder stopped at 10000 neurons, which used 50–70 % of the
  finalist's fit time.  A wider control would only strengthen N12.
- **Exposed test sets.**  NS-2 and the MLP comparator were designed
  after NS-1 and Paper I results on the same official test sets.

- **CT-2 time ratios are properties of the scorer.**  It re-solves both
  decoder columns from scratch every 100 targets (the dominant cost of
  wide banks) and replays history twice per turnover although the two
  Gram matrices differ only by the warmup rows.
- **CT-2 calibration horizon.**  Choices made at 20000 symbols selected
  the refreshed 800-unit bank in every family; at 100000 symbols it was
  the worse 800-unit arm on two.  The verdicts do not depend on it.
- **CT-2 ECG ridge grid truncated above.**  All 3200-unit and
  800-turnover ECG arms selected $10^{-3}$, the largest value; the ECG
  comparison of turnover at 800 with a random 3200 holds for that grid
  only (recalibrated in CT-3).
- **Probes 17–20 are not held out** (grids, windows and ridges were
  calibrated on the same streams), their decoder prior is confounded
  with a shorter prefix, and their gradient comparator is weak.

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

| P20 | **Heteroscedastic head.**  A second decoder column fitted to squared residuals gives a conditional variance from the same bank, replacing the scalar EWMA. | sketch | Motivated by ECG (N29): beats are bursts, the EWMA lags them.  Applies to every arm equally. |
| P21 | **Two-part asymmetric code.**  The encoder selects a bank over the whole file and transmits it (candidate index plus one bias scalar, about 32 bits per neuron); the decoder runs a fixed small bank from the first symbol. | sketch | Removes the start-up transient and the decoder's replay cost; needs long files to amortize the header. |
| P22 | **Linear-time turnover.**  Annealed cadence (geometrically growing gaps) or a uniform reservoir of history rows instead of a recent window (N26). | sketch | Probe 9: a frozen bank keeps most of the gain; a recent window is enough on synthetic sources only. |
| P23 | **Fair time frontier.**  Lazy re-solves for every arm (refit only when the data has grown by a fixed fraction). | sketch | Needed before any wall-clock claim. |
| P24 | ECG extras: second lead as side input, longer or multi-rate windows, comparison with specialized lossless ECG coders. | sketch | — |

**2026-12-05, P13 update 2:** follow-up panel CT-2 drafted
(`docs/compression_sweeps.md` on `research/compression`): 100000
symbols, per-arm tuned ridge, frozen-bank and width-800 arms, ten
held-out ECG records.

**2026-12-07, compression update.**  CT-2 is complete (N32–N36); P13
is confirmed in the form "turnover at 200 beats a random 800 on four of
five families".  New items from probes 17–20:

| # | Idea | Status | Evidence so far and what is missing |
|---|---|---|---|
| P25 | **Banks selected on other streams, deployed frozen** (supersedes the two-part code P21: the bank is shared in advance instead of transmitted). | **registered as CT-3** (`094fced`) | Probes: a frozen 200-unit bank selected on two other streams beats online turnover on the test stream on all four synthetic sources at the cost of a fixed 200-unit bank; a frozen 400 is at the CT-2 level of random 3200.  ECG depends on how alike the patients are (N41). |
| P26 | **Mutation candidates** (perturb surviving units instead of drawing fresh ones). | in CT-3 | Better than fresh candidates in 10 of 10 online comparisons (0.004–0.12 bits) and in offline selection. |
| P27 | **Plasticity under a regime switch**: frozen and resumed banks crossed with full and windowed statistics, with a forgetting-only control (revisits N24 and P4). | sketch, queued after CT-3 | N42. |
| P28 | **Decoder prior** from training-stream statistics. | in CT-3 (descriptive) | About 0.05 bits on synthetic sources, small weights only on ECG; confounded with the prefix in the probe. |
| P29 | **Gradient-trained comparator** of equal width under the same scorer, with a properly trained network. | in CT-3 (descriptive) | N43. |
| P30 | **ECG codec** over the frozen pretrained model: range coder, bit-exact round trip, real file sizes.  CT-2 ideal rates are 3.47–3.55 bits against 4.09 for WavPack files (updates P14). | queued after CT-3 | Frozen banks remove selection from the decoder, which makes bit-exactness a matter of the decoder solve only. |

P22 (annealed cadence) is answered negatively by N38; a uniform
reservoir remains untested.  P23 (lazy re-solves) is still needed
before any wall-clock claim.

**2026-12-07, leads noticed while reading CT-2 and not yet followed**
(none has evidence beyond what is stated):

| # | Idea | Status | Note |
|---|---|---|---|
| P31 | **Window chosen for the turnover arm.**  CT-2 tunes the window on the random 800-unit bank; selection may tolerate longer windows. | sketch | Most relevant on Hénon (window 4), whose gap to the noise entropy is the largest (about 0.8 bits); longer windows allow filtering of the noisy lags. |
| P32 | **Sparse long-lag candidates.**  Candidates supported on a few lags of a long window (ECG: up to one beat back), with OBS finding which lags matter. | sketch | Random banks cannot use long windows (calibration always picked the shortest); selection might.  Extends P24. |
| P33 | **Selection gain against input dimension.**  The width a 200-unit turnover bank is worth was about 4 at window 4 and above 8 at window 20. | sketch | Confounded with the source; needs one source at several windows. |
| P34 | **Density misfit.**  Codelength lost by the Gaussian cell code against the empirical distribution of standardized residuals. | sketch | A cheap diagnostic; matters for the codec (P30) and P15. |
| P35 | **Online gradient compressor at matched time** (NNCP-style online SGD). | sketch | CT-3's `bp200` compares frozen representations only. |
| P36 | **External anchors**: specialized lossless ECG coders and strong general compressors on the same samples. | chore | Needed before any codec claim; literature search delegated 2026-12-07. |
| P37 | **Mutation candidates on the static supervised track** (NS-1 used pHd proposals with OBS). | sketch | Mutation was the consistent winner in the coding probes (P26). |
| P38 | **Evolutionary refinements of the candidate step**: self-adaptive step size from the observed survival rate, recombination of two parents, proposals sampled from a distribution fitted to survivors, one gradient step on a survivor as the candidate (memetic), heterogeneous unit types (products of lags) under one selection. | sketch | Mutation scale is hand-set (0.3); CT-3 Amendment 1 shows 0.1 and 0.6. |
| P39 | **Memory for plasticity**: an archive of discarded good units re-proposed later (recurring regimes), removal by age rather than saliency under drift, selection that protects units needed by single records rather than on average. | sketch | Belongs with P27; N41 and N42 motivate it. |
| P40 | **Selection on both decoder columns.**  OBS currently ranks units by the mean target only; the variance column's saliency is free. | sketch | — |
| P41 | **Codelength as the admission rule.**  Admit a candidate only if it saves more bits than its description costs, which would also set the width (relates P9, P15, N18). | sketch | Natural in coding, where fitness is the codelength itself. |

**2026-12-07, prior art and anchors** (bounded literature search by a
delegate, GPT-6 Luna; references as reported, not independently
checked; "nothing found" is not proof of absence).

- *Nearest methods.*  Evolutionary ELM (Zhu et al. 2005; self-adaptive:
  Cao et al. 2012) evolves a whole hidden-parameter vector by
  differential evolution with an analytic readout.  OP-ELM (Miche et
  al. 2010) prunes an oversized random layer by LARS ranking and
  leave-one-out error.  EI-ELM (Huang and Chen 2008) and EM-ELM (Feng
  et al. 2009) add random units.  SANE and ESP (Moriarty and
  Miikkulainen 1996; Gomez and Miikkulainen 1997) evolve single neurons
  but credit them through the networks they take part in.  Also
  cascade-correlation, orthogonal least squares for RBF centers, and
  forward–backward greedy selection (Zhang 2011), whose backward step
  removes earlier mistakes and which has conditional guarantees.
- *The combination.*  No source was found that combines mutation of
  surviving units, exact deletion by OBS saliency from joint sufficient
  statistics, and an analytic refit in one loop; nor an ELM,
  random-feature or reservoir predictor with an analytic online readout
  used for lossless coding.  The most threatening references for a
  novelty claim are OP-ELM, evolutionary ELM and SANE/ESP.
- *Reusable evolutionary techniques* (P38, P39): self-adaptive step
  sizes and CMA-ES-style proposal distributions, quality-diversity
  archives (MAP-Elites), lexicase selection and island models for
  stream-specific specialists, aging.
- *ECG anchors* (P36).  Reported lossless compression ratios on MIT-BIH
  are 2.8–3.5 (Tsai and Kuo 2018; Tseng et al. 2017; Bannajak et al.
  2023), with channel and original-size conventions often unclear.  The
  database stores 11-bit samples in 12-bit packed form.  For
  orientation only: CT-2's ideal 3.47 bits per sample corresponds to a
  ratio of 3.2 against 11 bits and 3.5 against 12, the WavPack files to
  2.7 and 2.9.  The ideal rates are thus in the range of specialized
  coders, not beyond it; no like-for-like comparison exists.
- *Online gradient baseline* (P35).  Neural compressors (NNCP, the LSTM
  mixers of CMIX and lstm-compress, TRACE) update causally after each
  coded segment, mirrored by the decoder; a fair baseline does the same
  and reports headers and compute.

### Paper and code follow-ups

| # | Item |
|---|---|
| P16 | SSUP-II: replace "never change the encoder mid-stream" with the precise statement (deletion exact, growth lacks cross-moments) once P5 or P13 supplies evidence. |
| P17 | SSUP-I: check whether the bias section states that per-neuron gain under `abs` with data-driven bias is a column scaling that acts only through the ridge metric. |
| P18 | SSUP-I: check whether the CIFAR-10 ridge search reached above $10^{-2}$ (see §2). |
| P19 | `rl.py::_recenter_dead`: revisit only with an exact-saliency, age-aware replacement (P4). |
