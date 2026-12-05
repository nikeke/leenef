# Compression — sweep log

Chronological execution log for `research/compression`.  Background and
infrastructure notes live in
[`compression_notes.md`](compression_notes.md).

## Phase CT-1 — neuron turnover in a prequential predictive coder

### Pre-registration (written before any CT-1 result exists)

**Motivation.**  NS-1 on `research/neuron-selection` showed that selected
global banks could beat a random bank three times as wide; NS-2 found
the registered one-round finalists lost to faster, wider patch layers.
The descriptive NS-2 patch results showed an accuracy/width trade-off
for iterated selection. Online prediction is a setting where width is
not free: every absorbed sample costs work that grows with the square
of the width.  An exploratory probe on that branch
(`explorations/neuron_selection/probe6_online_turnover.py`; three bank
seeds, squared-error proxy, different generators and sampling, no
quantization) found that a 200-neuron bank with periodic turnover was
behind a fixed 800-neuron bank over the whole stream but level with or
ahead of it in the second half, on Mackey–Glass and Lorenz, and found
no benefit under regime switching.

**Status of the claim.**  CT-1 is a finite-horizon coding test
motivated by those late-stream results.  It is not a confirmation of a
width-equivalence factor: the generators, endpoint, comparator and
source panel all differ from the probe.

**Question.**  In a strictly causal predictive coder at a horizon of
20000 symbols, does periodic neuron turnover at width 200 (W) reduce
codelength against a fixed random bank of the same width, and (P)
reduce codelength against the best fixed random bank that costs no
more wall-clock time?

**Sources.**  Mackey–Glass, Lorenz, Rössler and Hénon from
`benchmarks/compression/series.py` with their default dynamics and
sampling, 20000 symbols per stream.  Each stream starts from an
independently drawn initial condition followed by the generator's
burn-in.  Today only Mackey–Glass randomizes its initial history; the
other three generators must gain a seeded initial-state perturbation
(default off, so existing results are unchanged).  Observation noise
is $10^{-3}$ (low) or $10^{-2}$ (high) times the source's nominal
standard deviation.  Nominal standard deviations come from clean
(noise-free) calibration paths; quantizer bounds are the pooled
extrema of the noisy high-noise calibration paths widened by 10 % of
the range on each side.  One 12-bit grid per source is used for both
noise levels and all arms.  These constants are measured once, stored
in the panel configuration, and never derived from a scored stream.
Report $\Delta/\sigma$, the noise standard deviation in cells,
saturation counts, and residual RMSE in cells.

**Seeds.**  Evaluation seeds 0–9; calibration seeds 100–102.  Each
master seed yields domain-separated streams for (i) the trajectory and
its noise and (ii) the model (bank, gains, centers, candidates,
retention draws).  The scorer receives the symbols and the model seed
only, never the trajectory generator or its seed.  No model stream
depends on the arm.  The unit of inference is the seed pair: ten
paired differences per contrast, all ten published.  Symbols and
segments are not replicates.

**Causal contract** (all predictive arms).  Windows contain
reconstructed bin centers of earlier symbols only.  The first
`window + 500` symbols cost 12 bits each and are included in every
total; with different windows each coder pays its actual prefix.
Afterwards coefficients are frozen for 100 targets.  For each target:
form the mean from already decoded lags and the variance from earlier
errors; score; decode; then update the variance.  After the block,
absorb its rows exactly once and publish a new fit for the next
symbol.  The final partial block is scored.  The first fit uses the
500 warmup targets.  `order0` is exempt from the uniform prefix and
codes natively from the first symbol.

**Predictive distribution** (same rule for every predictive arm).
Gaussian cell code centered on the point prediction, mixed with a
uniform distribution over cells with weight $2^{-10}$.  The variance
is an exponentially weighted mean of that arm's own past squared
prediction errors on scored symbols (decay 0.99 per symbol), floored
at $\Delta^2/12$ when used.  It starts at the source's nominal
variance, is carried across refits and turnovers, and is never
initialized or reset from in-sample residuals.  The contrast therefore
measures the predictor together with this scale adapter.  Report the
codelength of the first block after each turnover and the frequency of
floor hits.  Totals are ideal codelengths, $-\log_2 P(\text{symbol})$:
no serialized bitstream, headers or entropy-coder overhead, and no
claim of bit-exact decoding across machines.

**Arms.**

- `order0`: adaptive categorical coder (context).
- `ar`: ridge linear autoregression on the window, same schedule
  (context).  For Hénon only, also `ar2`: the same with all monomials
  of degree at most two of the window, which contains the true
  recurrence (context: is the random-feature coder a good coder for
  this source at all?).
- `fixed-w`, $w \in \{200, 300, 400, 600, 800, 1200, 1600\}$: the
  leading $w$ neurons of one 1600-neuron hypersphere bank per model
  seed; `abs`; gains $U(0.5, 2)$; centers sampled from the 500 warmup
  windows.
- `turnover-200`: identical to `fixed-200` through the score
  immediately preceding the first bank change.  At every block
  boundary where the number of scored targets is a multiple of 1000:
  draw 200 candidates (hypersphere directions, gains $U(0.5,2)$,
  centers sampled from the most recent 1000 windows); rebuild the
  joint statistics of all 400 neurons over every row absorbed so far;
  prune to 200 with batched greedy OBS (10 % of the live bank per
  step, ties dropping lower indices first, ridge strength held at its
  joint-pool trace-scaled value during pruning); publish the
  trace-scaled fit of the retained bank.
- `randkeep-200` (descriptive mechanism control): the same candidates,
  centers, replay and schedule, retaining a uniformly random 200 of
  the 400.

Every fit is a trace-scaled ridge solve of the current bank's
statistics through `leenef.solvers` (a solve, not an explicit inverse,
except inside OBS).  Sufficient statistics are accumulated from
float64 activities, so the products themselves are float64.

**Hyperparameters.**  Per source and noise level, on the calibration
seeds: the window ($\{4, 8, 20\}$) and trace multiplier
($\{10^{-3}, 10^{-4}, 10^{-5}\}$) minimizing the mean codelength of
`fixed-200` are used unchanged by `fixed-200`, `turnover-200` and
`randkeep-200`.  This tunes for the baseline of contrast W, not for
the treatment.  `ar` and `ar2` choose their own window and ridge the
same way.

**Affordable fixed alternative** (contrast P).  At the common window,
every fixed width in the ladder is calibrated at each trace
multiplier.  With the same host, four threads, the same solver path, a
warmed harness, arms interleaved and no concurrent panel cells,
measure the end-to-end time of the actual scorer per stream, including
feature construction, every replay and OBS, and excluding stream
generation and artifact writes.  A fixed configuration is affordable
if its median standalone calibration time does not exceed that of
`turnover-200`.  The comparator is the affordable configuration with
the lowest mean calibration codelength, frozen before evaluation.  If
only width 200 is affordable, contrast P is undefined for that source
and reported as such.  Report calibration and evaluation time ratios,
the time of the next wider configuration, replay-row counts, Gram
dimensions and factorization counts.  Evaluation timing that does not
reproduce the match is reported; the comparator is not changed.

**Primary contrasts** (low noise; paired by seed; total ideal bits per
symbol over the whole stream, including the prefix):

- W: `turnover-200` − `fixed-200`.
- P: `turnover-200` − affordable fixed alternative.

**Gates** (declared separately; each an intersection–union test over
the four sources with one-sided 95 % paired Student-t upper bounds).

- *Width gate:* all four W bounds below zero.
- *Practical gate:* all four P bounds below zero, with P defined for
  every source.

A bound that crosses zero is a non-pass for its gate, not an
incomplete panel and not evidence of equivalence.  The wording of any
practical claim is limited to "the best tested fixed bank within the
calibration-time budget on this host, with this solver, at 20000
symbols"; it says nothing about untested widths, other solvers, or
longer streams, where full-history replay grows quadratically.  A
missing or failed cell leaves the panel incomplete; no replacement
settings.

**Secondary (descriptive).**  High-noise streams; second-half and
post-prefix codelength; `turnover-200` against `fixed-800`;
codelength per 1000-symbol segment against the number of turnovers;
`randkeep-200`; `ar`, `ar2`, `order0`; peak memory.

**Exploratory regime-switching arm (not in any gate).**  Mackey–Glass
only, window 32, low noise, `fixed-200` and `turnover-200` only.  Two
stream types from one continuous integration each: stationary
($\tau=17$) and switching ($\tau$ = 17, 30, 22, changing at one third
and two thirds of the stream; the coder is not told).  Every fit and
every replay uses the most recent 3000 absorbed targets only, in both
stream types.  Metric: the paired turnover advantage in the 2000
symbols after each switch minus the same quantity at the same
positions of the stationary stream.  This removes the confound of the
earlier probe, whose window excluded the delayed terms.

**Acceptance tests for the implementation.**  (i) Changing the unseen
suffix of a supplied symbol vector changes no prediction, variance or
selected index on the common past.  (ii) `fixed-200` and
`turnover-200` agree exactly through the score preceding the first
bank change.  (iii) A turnover that retains exactly the old bank
reproduces the fixed bank's fit (replay check).

**Execution.**  One worker, pinned code identity, results flushed per
completed stream with `code_identity`, the configuration hash and the
SHA-256 of the scored symbols.  Calibration files hold timing and
calibration-seed codelengths only.

### Design review

Reviewed before implementation by an independent model (GPT-6.2
Astra).  Changes adopted from the review: independent initial
conditions for all four sources; the finite-horizon wording; separate
width and practical gates; the affordable alternative chosen by
calibration codelength rather than by width; the explicit causal event
order and float64 products; the variance initialization and carry
rule; a single grid per source with headroom diagnostics; the repaired
switching arm; the random-retention and quadratic-AR controls; the
three acceptance tests.  Deferred as follow-ups: a fixed replay window
with matched forgetting, and a doubling turnover schedule, either of
which would bound replay work for long streams.

### Implementation conventions (before calibration)

- Default initial states are unchanged outside this panel. CT-1 adds
  independent uniform perturbations in `[-0.1, 0.1)` to each component of
  the default Lorenz, Rössler, and Hénon initial states. The two drift
  trajectories share the same 31-value initial history, noise draws, and
  low-noise Mackey–Glass alpha; only the delay schedule differs. They use
  a separate shared grid and nominal variance estimated from calibration
  seeds in both regimes, with the same high-noise extrema and 10% padding
  rule as the stationary panel. This avoids clipping the deeper switched
  troughs against bounds designed for the stationary regime alone.
- The order-0 pseudocount is 0.5 per symbol. AR includes an intercept
  and AR2 includes each distinct quadratic monomial once. Both use the
  same trace policy. Exact codelength ties in calibration break by
  lexicographic cell key. The 800-unit descriptive comparator uses the
  best calibrated alpha at the common window, irrespective of timing.
- The full width ladder runs in calibration. Evaluation scores only the
  frozen comparisons and descriptive arms, including the 800-unit
  reference. Row timings exclude diagnostic reduction; reported RSS is
  the worker's cumulative high-water mark, not a per-arm memory estimate.
  Rows report decoder solve counts and OBS stages/dimensions separately.
  Each timing stage warms the scorer before its first uncached row, also
  on resume. The manifest records the CPU model and PyTorch parallel
  backend alongside code identity, affinity and thread count.
- Raw and symbol SHA-256 per row hash canonical little-endian float64
  observations and unsigned 16-bit symbols. A result directory must be
  outside the pinned source worktree. Run from that worktree with its
  `src` and root on `PYTHONPATH`, using
  `python -u -m benchmarks.compression.turnover_panel --out <directory>`.

### Execution and registered outcomes

Completed on 2026-12-05 in about 25 minutes, on AC with one four-thread
worker (Ryzen 5 PRO 5650U, logical CPUs 0, 2, 4, 6). Source identity:
`f7e8d954a80d03375e87ecfa3766da73d82e6939`. The
[archive](../results/compression/ct1/) preserves all 1554 rows: 486
tuning, 528 timing, 500 evaluation, and 40 drift. None of the 124
distinct streams clipped. Reopening the journal on the pinned checkout
validated every registered cell and its provenance and regenerated the
calibration manifest and summary byte-for-byte without rescoring.

**Width gate passed; practical gate did not pass.** Below are low-noise
means and one-sided 95% paired upper bounds over ten seed pairs, in
whole-stream ideal bits per symbol. Negative favors turnover. The
calibration-selected practical control was fixed-800 for every source.

| Source | Turnover-200 mean | W mean | W upper | P mean | P upper |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mackey–Glass | 3.5614 | −1.8319 | −1.5814 | −0.2457 | −0.0857 |
| Lorenz | 3.1947 | −1.2781 | −1.1807 | −0.0338 | −0.0112 |
| Rössler | 3.4878 | −0.7236 | −0.5527 | −0.1521 | −0.0164 |
| Hénon | 3.8892 | −1.2854 | −1.2244 | +0.0519 | +0.0642 |

The control was within the turnover calibration budget, not an exact
time match. For low noise, the median calibration times for turnover
were 1.180–1.192 s, versus 1.010–1.027 s for the chosen fixed-800
cells and 2.284–2.368 s for the fastest settings at the next width
(1200). On evaluation, the median paired time ratio was 8.07–8.26
against fixed-200 and 1.16–1.19 against fixed-800. Each stationary
turnover run replayed 199500 targets in 19 joint 400-by-400 OBS stages
and used 195 decoder factorizations of the retained 200-by-200 Gram.
The worker's cumulative high-water RSS was 741 MiB; that is not a
per-arm memory estimate. Active width does not quantify working
memory or serialized bytes.

**Descriptive results.** At high noise, turnover scored 0.191–0.531
bits per symbol below fixed-200 and between 0.027 below and 0.009 above
fixed-800. Turnover had lower mean scores than random retention in
all eight source/noise cells. For low-noise Hénon, quadratic AR also
had a lower mean score than turnover (3.7501 versus 3.8892).
In the exploratory drift contrast, the mean switch-minus-stationary
difference in turnover advantage (turnover minus fixed) was +0.8710
and +0.3978 bits per symbol after the first and second switches,
respectively. Turnover still improved over fixed in the switched
segments, but by less than in the matched stationary segments.
These results do not establish faster adaptation. All scores are ideal
codelengths for quantized symbols, not encoded file sizes.
