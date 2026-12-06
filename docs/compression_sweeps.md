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

### Post hoc reading of CT-1 and exploratory probes 7–16 (2026-12-05)

Everything in this subsection is exploratory: descriptive readings of
the archived CT-1 rows, and unreviewed probe scripts
(`explorations/compression/probe7_frontier.py` …
`probe16_external_coders.py`, raw outputs in
`explorations/compression/results/`) on one fresh synthetic seed (200)
and two ECG records.  At CT-1 settings the generalized probe scorer
reproduces the reviewed CT-1 scorer bit-for-bit on a 6000-symbol
prefix.  No claim below is confirmatory; CT-2 registers the ones worth
testing.

**Known defects of CT-1.**

- *The ridge grid was truncated.*  Every source selected the smallest
  trace multiplier offered ($10^{-5}$).  Probe 10 (first 20000
  symbols): the synthetic sources prefer $10^{-7}$ to $10^{-8}$, which
  lowers every arm by 0.08–0.4 bits per symbol; ECG prefers $10^{-5}$ to
  $10^{-4}$, and wider banks prefer more regularization.  The
  truncation need not act equally on the arms: in the one-seed
  tuned-ridge probe below it penalized wide random banks more than the
  turnover bank, so the CT-1 contrasts against `fixed-800` may be
  biased toward turnover.  The probe does not establish the size of
  that bias for the ten-seed CT-1 contrasts.
- *Fixed banks take their centers from the first 500 windows.*  Probe
  12: replacing all 800 units once, after 4000 scored targets, by fresh
  units centered on the whole history so far (new directions, gains and
  centers, no selection) changes the whole-stream score at
  $10^{-5}$ from 3.456 / 2.849 / 3.362 / 3.508 to 3.544 / 2.834 /
  3.137 / 3.439 on Mackey–Glass / Lorenz / Rössler / Hénon and from
  3.286 / 3.913 to 3.312 / 3.945 on the ECG records: a real handicap on
  Rössler (0.22) and Hénon (0.07).
- *Wall-clock comparisons* charge fixed banks a solve every 100 targets
  although they stop improving early.

**Reading of the archived CT-1 rows.**  Fixed banks stop improving
after about 3000 symbols; the turnover bank is still improving, on
average though not monotonically, at its last turnovers.  On Hénon
turnover trails `fixed-800` for the first 8000 symbols and leads
afterwards (at the truncated ridge).  At high noise the leenef banks
are within 0.03–0.5 bits of each other (saturated).

**Probes at 100000 symbols, truncated ridge** ($10^{-5}$; whole-stream
ideal bits per symbol / seconds on three threads with other jobs
running; ECG is MIT-BIH signal 0, native 11-bit samples, window and
ridge tuned on the first 20000 samples of the same record):

| Arm | Mackey–Glass | Lorenz | Rössler | Hénon | ECG 100 | ECG 208 |
|---|---:|---:|---:|---:|---:|---:|
| fixed-200 | 5.096 / 1 | 4.168 / 1 | 3.829 / 1 | 5.034 / 1 | 3.661 / 3 | 4.156 / 1 |
| fixed-800 | 3.456 / 6 | 2.849 / 9 | 3.362 / 6 | 3.508 / 8 | 3.286 / 16 | 3.913 / 10 |
| fixed-1600 | 2.826 / 74 | 2.586 / 45 | 3.041 / 30 | 3.271 / 44 | 3.241 / 73 | 3.845 / 66 |
| fixed-3200 | 2.547 / 282 | 2.454 / 289 | 2.883 / 199 | 3.139 / 250 | — | — |
| turnover-100, full replay | 3.224 / 12 | 2.961 / 14 | 3.038 / 9 | 3.829 / 14 | — | — |
| turnover-200, full replay | 2.651 / 29 | 2.627 / 39 | 2.896 / 26 | 3.361 / 37 | 3.218 / 63 | 3.815 / 33 |
| turnover-200, front-loaded | 2.627 / 38 | 2.596 / 40 | 2.842 / 26 | 3.332 / 40 | 3.206 / 63 | 3.811 / 33 |
| turnover-200, 10k window | 2.647 / 12 | 2.615 / 6 | 2.849 / 6 | 3.341 / 9 | 3.261 / 18 | 3.834 / 9 |
| turnover-200, frozen at 20k | 2.751 / 4 | 2.635 / 2 | 2.873 / 2 | 3.364 / 3 | 3.238 / 4 | 3.836 / 3 |
| turnover-400, full replay | 2.418 / 204 | 2.482 / 130 | 2.815 / 81 | 3.190 / 124 | 3.189 / 201 | 3.799 / 174 |
| turnover-400, 10k window | 2.411 / 37 | 2.488 / 20 | 2.796 / 19 | 3.184 / 27 | 3.269 / 37 | 3.833 / 27 |
| turnover-800, full replay | 2.278 / 557 | 2.396 / 426 | 2.768 / 282 | 3.104 / 352 | 3.193 / 662 | 3.794 / 500 |
| linear AR | — | — | — | — | 4.014 / 2 | 4.240 / 1 |

The windowed and frozen rows are front-loaded (a turnover every 200
scored targets for the first 4000).  Turnover-800 with a 20000-target
window, also front-loaded and so not a pure replay comparison, scored
2.275 (Mackey–Glass), 2.397 (Lorenz) and 3.244 (ECG 100).  More
candidates per turnover (800) or a five times faster cadence gain
0.07–0.19 bits at 4–10 times the time; turnover at width 400 is better
and cheaper.  On ECG, bzip2 and xz need 3.87 / 4.60 bits per sample at
best (records 100 / 208; the differenced variant omitted the first
sample).

**Probe 13: a smaller ridge at 100000 symbols** (one value for all
arms of a source, $10^{-7}$, Hénon $10^{-8}$, taken from the
20000-symbol check; arms were not tuned individually; whole stream):

| Source | fixed-800 | turnover-200 | frozen at 20k | fixed-1600 | turnover-800 | fixed-3200 |
|---|---:|---:|---:|---:|---:|---:|
| Mackey–Glass | 3.162 | 2.345 | 2.423 | 2.534 | 2.198 | 2.330 |
| Lorenz | 2.668 | 2.486 | 2.524 | 2.445 | 2.327 | 2.371 |
| Rössler | 3.033 | 2.742 | 2.761 | 2.791 | 2.741 | 2.776 |
| Hénon | 3.129 | 3.161 | 3.182 | 3.047 | 3.040 | 3.048 |

At these values the turnover bank of 200 beats `fixed-800` on three
sources and loses on Hénon (its margin there moves from −0.175 at
$10^{-5}$ to +0.032), which saturates near 3.04 for every bank of 1600
or more.  Its position on the fixed ladder is source
dependent: near 3200 on Mackey–Glass and Rössler, between 800 and 1600
on Lorenz, below 800 on Hénon.

**Probes 14–15: a conditional variance from the same features.**  A
second decoder column fitted by ridge to the log of out-of-sample
squared errors, calibrated by the lagged EWMA, replaces the scalar
variance.  On ECG, with ridge $10^{-3}$ for that column (probe 15), it
lowers `fixed-800` from 3.286 / 3.913 to 3.161 / 3.800 and
turnover-200 from 3.206 / 3.811 to 3.091 / 3.716; the frozen bank
scores 3.113 / 3.739 and turnover-400 3.086 / 3.701.  With the column's
ridge equal to the mean ridge (probe 14), linear AR goes from 4.014 /
4.240 to 3.875 / 4.158, and Lorenz `fixed-800` gets 0.013 worse over
the whole stream (2.668 to 2.681) and 0.022 better after 20000 symbols
(2.557 to 2.535).

**External lossless coders on the same 100000 ECG samples** (real file
bits per sample including container, round trip verified): FLAC 1.5.0
`-8 -e -p` 4.683 / 4.983; WavPack 5.8.1 `-hh -x6` 3.872 / 4.315.  The
leenef figures above are ideal codelengths, not files.

Readings, to be tested rather than believed:

1. A turnover bank of 200 codes better than a random bank four times
   wider on most sources but not on a saturated one (Hénon).
2. A bank frozen after 20000 symbols keeps most of that advantage while
   running exactly like a fixed bank of 200.
3. Turnover at width 800 scores at or below a random bank of 3200; the
   margin is large only on Mackey–Glass.
4. Replaying only the most recent 10000 targets keeps nearly all of the
   gain on the synthetic sources; on ECG a 2000 / 5000 / 10000 window
   costs about 0.2 / 0.1 / 0.02–0.06 bits.
5. On ECG a random bank of 800 beats the tuned linear predictor by
   0.3–0.7 bits per sample, and the ideal codelengths of the leenef
   arms are 0.4–0.8 bits below the file size of the strongest external
   coder tried.

## Phase CT-2 — turnover at a long horizon, tuned ridge, real signal

### Pre-registration (written before any CT-2 result exists)

**Questions**, each asked separately for five source families
(Mackey–Glass, Lorenz, Rössler, Hénon, ECG), at 100000 symbols and with
every arm's ridge tuned:

- S: does a turnover bank of 200 code better than the registered random
  bank of 800?
- F: does a turnover bank of 200 whose turnover stops after 20000
  scored targets code the remaining symbols better than that random
  bank of 800?
- C: does a turnover bank of 800 code better than the registered random
  bank of 3200?

These are comparisons with registered comparators at one common window.
They do not establish a width-equivalence factor, a best achievable
rate, or a rate–time frontier.  Compression that is better but slower
is of interest here; time is reported, not tested.

**Streams.**

- *Synthetic:* the four CT-1 generators with seeded initial conditions,
  low observation noise and the CT-1 12-bit grids; 100000 symbols;
  evaluation seeds 300–309; calibration seeds 100–102 at 20000 symbols.
  High noise is dropped (saturated in CT-1).  Clipped observations are
  counted per stream; the grid is not changed.  Fresh seeds confirm on
  familiar generators, not on unseen source classes.
- *ECG:* MIT-BIH Arrhythmia Database 1.0.0 (PhysioNet), signal 0, the
  first 100000 samples of a record.  The native 11-bit ADC integers
  $a$ are the symbols (lossless).  Model values are $(a - 1024)/50$,
  i.e. an 11-bit grid from $-1024/50$ to $1023/50$; initial variance 1;
  prefix symbols cost 11 bits.  The reader must reproduce each header's
  initial value and full-record checksum; a mismatch is an error.
  Calibration records: 100, 112, 208 (first 20000 samples).  Evaluation
  records: the first ten of
  `random.Random(20261205).sample(pool, 44)`, where `pool` is the
  sorted list of the 48 record numbers without 100, 112, 208 and 202
  (same subject as 201): 101, 209, 230, 102, 231, 207, 212, 222, 114,
  107.  A record whose first 100000 samples leave $[0, 2047]$ is
  replaced by the next in that permutation (219, 105, 119, …), and the
  replacement is logged.  The model seed of record $r$ is the CT-1
  sub-seed of the integer $r$ for the `model` stream.  Inference on ECG is conditional on these records; all
  ten differences, each record's lead and pacing status, and
  leave-one-record-out means are reported.  Symbols are never treated
  as replicates.

**Scorer.**  The CT-1 blockwise scorer (uniform prefix of window + 500
symbols; coefficients refit every 100 targets from the reconstructed
past; float64 statistics; solves through `leenef.solvers`; the
$\Delta^2/12$ floor; the $2^{-10}$ uniform mixture) with one addition,
used by every leenef and AR arm unless marked `-ewma`:

- For each scored target $t$ the scorer stores
  $\ell_t = \log(e_t^2 + \Delta^2/12)$, where $e_t$ is the error of the
  prediction that coded it.
- A second decoder column is fitted by ridge (trace multiplier
  $10^{-3}$, not tuned; this tests one common procedure, not that the
  column helps everywhere) to $\ell$ on the scored targets absorbed so
  far, with the same features and at the same refit times.  Both its
  Gram matrix and its cross-product exclude the warmup rows, also in
  every replay.
- The shape is $s_t = \exp(\mathrm{clip}(\hat\ell_t,\ \log(\Delta^2/12)
  - 3,\ \log v_0 + 6))$ with $v_0$ the initial variance; $s_t = 1$ in
  the first block after the warmup.
- The coding variance is $\max(q_t s_t, \Delta^2/12)$, where $q$ is the
  strictly lagged EWMA (0.99) of $e^2/s$, started at $v_0$ and never
  reset.
- Under turnover or refresh the second column's statistics are rebuilt
  by re-encoding the eligible historical windows in the new bank with
  the stored $\ell$; historical errors are never recomputed.  Selection
  uses the mean target only.  A symbol is coded with the current $q$,
  which is then updated.

`-ewma` arms set $s \equiv 1$, which is the CT-1 scorer.

**Arms.**

- `fixed-n`, $n \in \{200, 400, 800, 1600, 3200\}$: leading $n$ units
  of one seeded 3200-unit bank (centers from the 500 warmup windows).
- `refresh-n`, $n \in \{800, 3200\}$: `fixed-n` until the block that
  brings the number of scored targets to 4000 has been scored and
  absorbed; then all units are replaced by $n$ fresh units (new
  directions, gains, and centers drawn from the lag windows of all
  absorbed targets), statistics are rebuilt by one replay of all
  absorbed targets, and the bank stays fixed.
- `recenter-800`: as `refresh-800` but keeping directions and gains and
  redrawing only the centers (descriptive attribution control).
- `T200`: 200 units (the same leading 200) and 200 candidates per
  turnover.  A turnover follows the absorption of the block that brings
  the number of scored targets to 200, 400, …, 4000 and then to 5000,
  6000, … (one turnover at 4000, none after the final block).  The
  $k$-th turnover draws candidate directions, and centers and gains,
  from RNG streams indexed by $k$ and derived from the model seed;
  centers are drawn with replacement from the lag windows of the most
  recent $\min(1000, \text{absorbed})$ targets, warmup included.  Joint
  statistics of the 400 units are rebuilt by replaying all absorbed
  targets in time order in chunks of 32768 rows; batched OBS follows
  the CT-1 convention (downdating, 10 % per round, ridge evaluated on
  the joint statistics); the retained bank is refit at its own
  trace-scaled ridge.
- `T200-freeze`: `T200` through the turnover at 20000 scored targets,
  none afterwards.  Decoder refits continue every 100 targets and no
  state is reset.
- `T200-rand`: `T200` with random retention; `T200-w10k`: `T200` with
  each replay restricted to the most recent
  $\min(10000, \text{absorbed})$ targets, the retained bank continuing
  from the window's statistics and accumulating normally until the next
  turnover.  All `T200` variants see the same candidate draws.
- `T100`, `T400`, `T800`: as `T200` at those widths with as many
  candidates as units.
- `T200-ewma` and the `-ewma` variant of the selected 800-unit
  comparator (descriptive: effect of the variance column), at the mean
  ridge and comparator identity of their counterparts.
- `ar` (own window from $\{4, 8, 20, 32\}$), `ar2` (Hénon only),
  `order0`.
- ECG only, external coders in real file bits: FLAC `-8 -e -p`, WavPack
  `-hh -x6`, xz `-9e`, bzip2 `-9`, applied to the same 100000 samples
  as signed 16-bit little-endian mono PCM of $a - 1024$ (WAV container
  for the first two); versions recorded, round trip verified, a missing
  coder recorded as unavailable.

**Tuning** (calibration streams only; mean whole-stream codelength at
20000 symbols; ties broken by lexicographic key).  The window is the
one in the best (window, ridge) pair for `fixed-800` over
$\{4, 8, 20\}$ (ECG: $\{8, 20, 32\}$) and the ridge grid, per synthetic
source and once across the three ECG calibration records; every leenef
arm uses it.  Each arm then selects its own trace multiplier from
$\{10^{-3}, \dots, 10^{-8}\}$ at that window, except that
`T200-freeze`, `T200-rand` and `T200-w10k` inherit the value selected
by `T200`.  A selected value at either end of the grid is reported; the
grid is not extended.  Calibrating at 20000 symbols for use at 100000
may misjudge the ridge of wide banks and undervalue `refresh`; the
direction of the net bias is unknown.  The shared window is the best
one for `fixed-800`, not necessarily for the 3200-unit banks.

**Comparators.**  `best-800` is whichever of `fixed-800` and
`refresh-800` has the lower calibration codelength for that source
family, each at its own ridge, frozen before evaluation; `best-3200`
likewise.  Both 800-unit arms are evaluated; at 3200 only the selected
arm is.

**Primary contrasts** (paired by seed or record; ideal bits per
symbol):

- S: `T200` − `best-800`, whole stream.
- F: `T200-freeze` − `best-800`, over symbols with index
  $\ge$ window + 500 + 20000 in both arms.
- C: `T800` − `best-3200`, whole stream.

**Tests.**  Fifteen one-sided paired Student-t tests (three contrasts,
five families, ten pairs each), Holm-adjusted at a family-wise 5 %.  A
claim is supported for a family only if Holm rejects for it; anything
else is a non-pass, not equivalence.  All fifteen hypotheses stay in
the correction even if a family is incomplete.  At the first Holm step
a mean improvement must exceed 1.11 paired standard deviations.  Expectation
from the probes, stated for the record and not a criterion: S and F
will not pass on Hénon, and C is close on Lorenz, Rössler and Hénon.

**Secondary (descriptive).**  The position of `T200` and `T200-freeze`
on the fixed ladder (log-linear interpolation of codelength against
width per seed or record over the evaluated `fixed-n` arms, i.e. up to
1600, or 3200 where `fixed-3200` is the selected comparator; the
reported width is the first crossing from the narrow side, censored
beyond either end);
`T200-freeze` − `T200` on the F segment; `T200-rand`; `recenter-800`;
`T200-w10k` − `T200`; `T100`, `T400`; the `-ewma` variants; `ar`,
`ar2`, `order0`; the external coders, worded as "ideal bits against
real lossless file bits" with no claim of smaller encoded files;
codelength per 5000-symbol segment; wall-clock time split into the
first 20000 symbols and the rest, with the caveat that every arm
re-solves every 100 targets; deployed state ($n^2$ statistics,
$n(w+1)$ predictor multiply–adds per symbol, both decoder columns
counted) separately from peak replay workspace, replayed rows and
factorizations.

**Not claimed.**  Encoded bytes, bit-exact decoding, time.

**Acceptance tests for the implementation.**  (i) With the variance
column off and CT-1 settings, archived CT-1 rows (fixed and turnover)
are reproduced exactly in every scored quantity.  (ii) Changing the
unseen suffix changes nothing on the common past, tested separately
with each option enabled (variance column, window, freeze, refresh,
recenter).  (iii) After the freeze point `T200-freeze` equals a fixed
bank built from the frozen units and their statistics.  (iv) After a
windowed turnover, and after a refresh or recenter, the statistics of
both columns equal a direct recomputation over the stated rows.
(v) Turnover boundaries: one turnover at each of 200, …, 4000, 5000, …,
none after the final block, the 20000 turnover performed before
freezing.  (vi) `T200` and `T200-rand` see identical candidates.
(vii) The variance column: its targets are the errors of the coding
predictions; a hand-computed small example.  (viii) The ECG reader
against an independent format-212 decoding, the header initial value
and the full-record checksum.  (ix) A hand-checkable Holm fixture.

**Execution.**  Pinned code identity; one journal per source family so
that families can run concurrently on disjoint cores; rows flushed per
completed cell with `code_identity`, configuration hash, raw-file and
symbol SHA-256.  A missing or failed cell leaves its family incomplete;
no replacement settings.

### Design review

Reviewed before implementation by an independent model (GPT-6.2 Astra)
on a first draft that had joint gates over the four synthetic sources,
the CT-1 scorer, and lowest-numbered ECG records.  Adopted: claims
worded as comparisons with registered comparators; the exact F segment;
joint (window, ridge) selection for `fixed-800`; no claim that short
calibration handicaps all arms equally; Holm rejection as the
criterion; a seeded draw of ECG records excluding a repeated subject;
the explicit ECG value mapping; "ideal bits against file bits" wording
for external coders; pinned turnover, refresh, window and freeze
semantics; the `recenter-800` control; the extended acceptance tests;
the split of time and state reporting; corrections to the post hoc
notes.  The review also prompted the tuned-ridge probe at 100000
symbols, which showed that the truncated CT-1 ridge had inflated the
turnover margins and reversed the sign on Hénon; the joint gates were
therefore replaced by per-family tests, and the conditional-variance
column was added to the scorer after probes 14–15.  A second pass by
the same reviewer found no remaining blocker to the primary contrasts;
its text changes (warmup rows excluded from the variance column,
sampling with replacement, the record seed, `-ewma` arms at fixed mean
ridge, all fifteen hypotheses kept under Holm, the ladder crossing
rule, and softened post hoc statements) are included above.

### Implementation conventions

- Synthetic grids and nominal variances come from the archived CT-1
  calibration manifest; ECG uses the header's native 360 Hz in WAV.
  FLAC and WavPack score WAV containers, while xz and bzip2 score the
  undifferenced PCM bytes. No external coder is used in calibration.
  The registered FLAC file size includes default padding and seektable
  blocks; the report also subtracts those optional blocks (headers
  included) so their size cannot be mistaken for coding overhead.
  `ar2` uses the same window and ridge grids as `ar`; order-0 retains
  the CT-1 pseudocount of 0.5 per symbol.
- The refresh and recenter controls sample centers with replacement.
  Both use the same center RNG stream; only refresh draws new directions
  and gains. Each candidate stream is keyed by the one-based turnover
  event number.
- End-to-end scorer time includes fitting and replay, not stream
  generation, result reduction, or writes. If symbol 20000 falls within
  a scored block, the entire block and its update are charged to startup;
  the exact split index is recorded. The two-ridge predictor counts
  $n(w+2)$ multiply–adds per symbol and two $n$-by-$n$ running Grams.
  Peak replay feature size is a tensor size, not measured process memory.
- In the descriptive fixed ladder, `T200` uses the whole stream and
  `T200-freeze` uses the F suffix. Incomplete families have no reported
  tests and occupy three conservative $p=1$ slots in Holm.
