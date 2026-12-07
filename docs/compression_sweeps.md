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

### Execution and registered outcomes (2026-12-06)

Run from the pinned worktree `run/ct-2` at code identity
`bb1e4864cca1b60fa375bf87328cf1b266093d17`: one journal per family, two
three-thread workers on disjoint physical cores, about 15.5 h in total.
2612 rows (ECG 514, Hénon 586, the others 504); no failed or replaced
cell, no clipped observation in any stream, no skipped ECG record.  The
pinned runner regenerates `summary.json` byte-for-byte from the journals
(SHA-256 `8cd76321…bf9f8`).  Archive: `results/compression/ct2/`.

**Calibration choices** (frozen before evaluation).

| family | window | best-800 | best-3200 | ridge T200 / fixed-800 / T800 / best-3200 | grid-end selections |
|---|---:|---|---|---|---|
| Mackey–Glass | 20 | refresh | refresh | $10^{-8}$ / $10^{-7}$ / $10^{-5}$ / $10^{-6}$ | T200, fixed-200, ar (low end) |
| Lorenz | 8 | refresh | refresh | $10^{-7}$ / $10^{-7}$ / $10^{-5}$ / $10^{-6}$ | T100, fixed-200, ar (low end) |
| Rössler | 20 | refresh | refresh | $10^{-7}$ / $10^{-7}$ / $10^{-5}$ / $10^{-5}$ | T100, fixed-200, fixed-400 (low end) |
| Hénon | 4 | refresh | fixed | $10^{-7}$ / $10^{-7}$ / $10^{-6}$ / $10^{-6}$ | fixed-400, ar2 (low end); ar (high end) |
| ECG | 8 | refresh | fixed | $10^{-4}$ / $10^{-4}$ / $10^{-3}$ / $10^{-3}$ | T800, fixed-3200, refresh-3200 (high end) |

**Primary contrasts** (ideal bits per symbol, negative favors turnover;
ten pairs; Holm over all fifteen).

| family | contrast | mean | paired sd | pairs won | Holm $p$ | verdict |
|---|---|---:|---:|---:|---:|---|
| Mackey–Glass | S | −0.558 | 0.254 | 10 | $3.0\times10^{-4}$ | supported |
| Mackey–Glass | F | −0.506 | 0.258 | 10 | $4.8\times10^{-4}$ | supported |
| Mackey–Glass | C | −0.060 | 0.029 | 10 | $4.2\times10^{-4}$ | supported |
| Lorenz | S | −0.086 | 0.032 | 10 | $7.6\times10^{-5}$ | supported |
| Lorenz | F | −0.051 | 0.037 | 9 | $4.4\times10^{-3}$ | supported |
| Lorenz | C | +0.013 | 0.005 | 0 | 1 | non-pass |
| Rössler | S | −0.198 | 0.043 | 10 | $8.6\times10^{-7}$ | supported |
| Rössler | F | −0.171 | 0.045 | 10 | $4.6\times10^{-6}$ | supported |
| Rössler | C | −0.059 | 0.007 | 10 | $3.5\times10^{-9}$ | supported |
| Hénon | S | +0.018 | 0.012 | 1 | 1 | non-pass |
| Hénon | F | +0.057 | 0.015 | 0 | 1 | non-pass |
| Hénon | C | −0.020 | 0.003 | 10 | $8.6\times10^{-8}$ | supported |
| ECG | S | −0.109 | 0.044 | 10 | $1.4\times10^{-4}$ | supported |
| ECG | F | −0.057 | 0.051 | 9 | $1.3\times10^{-2}$ | supported |
| ECG | C | −0.062 | 0.029 | 10 | $3.8\times10^{-4}$ | supported |

Twelve of fifteen hypotheses are supported.  The three non-passes are
real reversals, not underpowered ties: on Hénon the 200-unit turnover
bank is slightly worse than the 800-unit random bank, and on Lorenz the
800-unit turnover bank is slightly worse than the refreshed 3200-unit
bank.  The two Hénon non-passes were the stated expectation; the Lorenz
one was listed as close.

The non-passes are narrow.  They amount to +0.018 and +0.057 bits on
Hénon (0.6 % and 1.9 % of the rate) and +0.013 bits on Lorenz (0.6 %),
against supported differences of 0.02 to 0.56 bits.  They say that a
comparator of four times the width was not beaten in those cells, not
that selection has no effect there: on Hénon the 200-unit turnover bank
still codes like a random bank of 754–822 units (secondary outcomes
below).

**Mean codelength** (ideal bits per symbol, whole stream, ten streams).

| arm | Mackey–Glass | Lorenz | Rössler | Hénon | ECG |
|---|---:|---:|---:|---:|---:|
| order0 | 11.658 | 11.558 | 11.734 | 11.624 | 7.594 |
| ar | 4.677 | 5.089 | 4.379 | 11.595 | 4.010 |
| ar2 | | | | 3.166 | |
| fixed-200 | 4.433 | 3.711 | 3.666 | 4.439 | 3.900 |
| fixed-400 | 3.529 | 2.939 | 2.826 | 3.455 | 3.711 |
| fixed-800 | 2.818 | 2.579 | 2.388 | 3.045 | 3.625 |
| refresh-800 | 2.844 | 2.547 | 2.411 | 3.037 | 3.614 |
| recenter-800 | 2.779 | 2.561 | 2.396 | 3.037 | 3.627 |
| fixed-1600 | 2.433 | 2.432 | 2.246 | 2.912 | 3.559 |
| fixed-3200 / refresh-3200 | 2.262 (r) | 2.323 (r) | 2.225 (r) | 2.899 (f) | 3.557 (f) |
| T200-rand | 4.776 | 3.726 | 3.713 | 4.523 | 3.907 |
| T100 | 2.621 | 2.715 | 2.365 | 3.579 | 3.555 |
| T200 | 2.285 | 2.461 | 2.213 | 3.055 | 3.505 |
| T200-freeze | 2.349 | 2.495 | 2.241 | 3.096 | 3.552 |
| T200-w10k | 2.320 | 2.503 | 2.244 | 3.092 | 3.533 |
| T400 | 2.201 | 2.345 | 2.174 | 2.924 | 3.471 |
| T800 | 2.202 | 2.337 | 2.166 | 2.879 | 3.496 |
| T200-ewma | 2.311 | 2.506 | 2.248 | 3.156 | 3.576 |
| refresh-800-ewma | 2.958 | 2.595 | 2.470 | 3.144 | 3.768 |

**Secondary outcomes** (descriptive; no test).

- *Selection, not replacement, carries the effect.*  `T200-rand`
  equals or is slightly worse than `fixed-200` in every family.
- *Position on the fixed ladder.*  `T200` crosses the fixed ladder at
  754–822 units on Hénon and 1215–1518 on Lorenz (one stream beyond
  1600); it is beyond the widest evaluated fixed bank on 9 of 10
  Mackey–Glass streams (ladder to 1600), all Rössler streams (to 1600)
  and all ECG records (to 3200).  `T200-freeze` on the F segment: 706–761
  (Hénon), 894–1408 (Lorenz), beyond 1600 on 6 of 10 streams for
  Mackey–Glass and Rössler, beyond 3200 on 5 of 10 ECG records.
- *Against the unselected 800-unit arm.*  `refresh-800` was selected in
  every family but was the worse 800-unit arm at evaluation on
  Mackey–Glass and Rössler.  `T200` − `fixed-800` is −0.533, −0.118,
  −0.175, +0.010, −0.120 (Mackey–Glass, Lorenz, Rössler, Hénon, ECG), so
  the S verdicts do not depend on the comparator's identity.
- *Wider turnover saturates.*  `T800` − `T400` is +0.001, −0.008,
  −0.007, −0.045, +0.025.  `T400` − best-3200 is −0.061, +0.022,
  −0.052, +0.026, −0.086: a 400-unit turnover bank is within 0.03 bits
  of the 3200-unit comparator everywhere and better in three families.
- *Stopping turnover.*  On the F segment `T200-freeze` − `T200` is
  +0.080, +0.043, +0.036, +0.051, +0.059.  Turnover after 20000 targets
  is worth 0.04–0.08 bits and about 49 s of the 53 s.
- *Windowed replay.*  `T200-w10k` − `T200` is +0.034, +0.043, +0.032,
  +0.037, +0.027 at 12 s instead of 53 s.
- *Conditional variance.*  The second decoder column lowers the rate of
  `T200` by 0.025–0.101 and of `refresh-800` by 0.049–0.154 bits.
- *Learning curves.*  Per 5000-symbol segment the fixed banks are flat
  after about 15000 symbols; `T200` still improves at the end of the
  stream (Mackey–Glass: 2.39 at 5000–10000, 2.19 at 35000–40000, 2.12
  at 95000–100000, where `refresh-3200` is at 2.13).
- *Simple predictors.*  Linear `ar` is near the 200-unit random banks
  on Mackey–Glass (4.68 against 4.43) and 0.7–7 bits behind them on the
  other synthetic sources; on ECG it is 0.1 bits behind `fixed-200` and
  0.5 behind `T200`.
  On Hénon the quadratic `ar2` (3.166) is now worse than `fixed-800`
  (3.045) and `T200` (3.055); CT-1 had it ahead of both.

**ECG** (conditional on the ten records).  Per-record S differences:
101 −0.178, 209 −0.058, 230 −0.106, 102 −0.083 (V5, paced), 231 −0.110,
207 −0.149, 212 −0.052, 222 −0.067, 114 −0.127 (V5), 107 −0.161
(paced); the others are lead MLII, not paced.  Leave-one-record-out
means: S −0.115 to −0.101, F −0.066 to −0.048, C −0.064 to −0.053.  F
is positive on one record (101, +0.031).  All three 3200-wide and
800-turnover ECG arms selected the largest ridge of the grid, so the C
comparison on ECG, and any statement that a small turnover bank beats a
3200-unit bank there, holds only for this ridge grid; `T800` is also
worse than `T400` on 9 of 10 records.

Ideal bits against real lossless file bits, mean over the ten records
(bits per sample): FLAC 4.807 (4.110 without padding and seek table),
WavPack 4.093, bzip2 4.473, xz 5.407; `ar` 4.010, `fixed-800` 3.625,
`fixed-3200` 3.557, `T200-freeze` 3.552, `T200` 3.505, `T400` 3.471.
`T400` is below WavPack on every record (−0.37 to −0.74, mean −0.62,
15 %).  The leenef figures are ideal codelengths including the 11-bit
prefix; no encoded file exists, so this is not a file-size claim.

**Time** (median end-to-end scorer seconds per 100000-symbol stream,
three threads, synthetic and ECG alike within 5 % except Rössler, which
ran alone at the end and was about 28 % faster): `fixed-200` 1.7,
`fixed-400` 4.3, `T200-freeze` 4.5, `T200-w10k` 12, `fixed-800` 16,
`T100` 22, `T200` 53, `fixed-1600` 78, `T400` 152, `T800` 499,
3200-unit banks 525–540.  Deployed state: `T200` holds 2 × 200² Gram
entries and 1200 predictor multiply–adds per symbol at window 4; the
800- and 3200-unit banks hold 16 and 256 times the Gram entries.  These
times describe this scorer, which re-solves both columns every 100
targets (the dominant cost of the wide banks) and replays history twice
per turnover (once per column; the two Gram matrices differ only by the
warmup rows).  Neither is necessary, so the ratios are not properties
of the methods.

**Verdict.**  With every arm's ridge tuned and at 100000 symbols, a
200-unit bank under OBS turnover codes better than the registered
800-unit random bank on Mackey–Glass, Lorenz, Rössler and held-out ECG,
also when turnover stops after 20000 targets, and an 800-unit turnover
bank codes better than the registered 3200-unit bank on all families
but Lorenz.  It does not on Hénon at 200 units, where turnover is worth
slightly less than a fourfold width.  Nothing here establishes a
width-equivalence factor, a rate floor, a time advantage or a file
size.

### Post hoc reading of CT-2 and exploratory probes 17–20 (2026-12-07)

Everything in this subsection is exploratory.  The probes
(`explorations/compression/probe17…20`, shared code in `ct3lib.py`)
used non-evaluation streams only: calibration seeds 100–102 at 100000
symbols and ECG records 100, 112, 208.  These are not held-out streams:
the grids, windows and ridges were calibrated on the same identifiers,
and each number below rests on one or two test streams.  The probe
scorer reproduces archived CT-2 rows to rounding with CT-2 settings;
its other paths were reviewed for correctness after the runs (GPT-6.2
Sol: causality, replay, mutation and offline selection verified; the
findings that limit interpretation are stated where they apply).

**Reading of CT-2.**

- The effect is selection: random retention with the same candidates
  gives nothing, and the gain grows with time while random banks stop
  improving after about 15000 symbols.
- Turnover at 200 units is worth a random bank of roughly 4 (Hénon,
  window 4) to more than 8 times the width (Mackey–Glass and Rössler,
  window 20; ECG).  The ordering by window length is suggestive only
  (four sources, confounded with the source).
- Capacity is no longer the limit above about 400 units; `T800` adds at
  most 0.05 bits to `T400` and loses on ECG.
- Absolute level: the entropy of the observation noise alone is about
  1.8, 1.6, 1.8 and 2.0 bits (Mackey–Glass, Lorenz, Rössler, Hénon;
  quantized Gaussian of the registered noise scale), a bound no
  predictor from noisy lags can reach.  The best arms are at 2.06–2.22
  in the last segment on the first three and 2.78 on Hénon.  On Hénon
  `ar2`'s 3.17 is what the exact map applied to noisy lags gives
  (noise amplified by the map's derivative); the leenef arms beat it by
  filtering, and the remaining gap is largest there.

**Probe 17: what turnover needs** (whole-stream bits; mean of two test
streams, ECG records 112 / 208 shown separately).

| arm | Mackey–Glass | Lorenz | Rössler | Hénon | ECG 112 / 208 |
|---|---:|---:|---:|---:|---:|
| `fixed-800` | 2.889 | 2.609 | 2.364 | 3.036 | 3.401 / 3.796 |
| `T200` (CT-2) | 2.290 | 2.452 | 2.208 | 3.046 | 3.257 / 3.745 |
| `T200-freeze` | 2.372 | 2.492 | 2.242 | 3.073 | 3.276 / 3.761 |
| one-shot prune 3200→200 at 4000 | 2.674 | 2.637 | 2.370 | 3.156 | 3.333 / 3.838 |
| one-shot prune 3200→200 at 20000 | 2.562 | 2.539 | 2.326 | 3.069 | 3.329 / 3.827 |
| `T200`, events at 200…4000, then 8000, 16000, … | 2.455 | 2.549 | 2.274 | 3.123 | 3.282 / 3.793 |
| `T200`, mutation candidates | 2.173 | 2.418 | 2.197 | 3.027 | 3.222 / 3.706 |
| `T200`, half fresh, half mutation | 2.187 | 2.413 | 2.189 | 3.024 | 3.225 / 3.704 |
| `T200`, AGOP-shaped directions | 2.391 | 2.563 | 2.306 | 2.972 | 3.240 / 3.699 |
| `T200`, AGOP with power 1/2 | 2.228 | 2.456 | 2.223 | 3.000 | 3.241 / 3.700 |
| donor bank (other stream's `T200`), frozen | 2.181 | 2.398 | 2.164 | 3.008 | 3.250 / 3.878 |
| donor bank, CT-2 early events, then doubling | 2.268 | 2.483 | 2.228 | 3.082 | 3.242 / 3.761 |

- *Iteration matters.*  Pruning a 3200-unit random bank once to 200
  units after 20000 targets is worse than `T200-freeze` after that
  point in all ten comparisons (+0.03 to +0.31 bits), at about thirty
  times the time.  The earlier failed attempts at "remove the
  low-contributing neurons" were of this one-shot kind.
- *The number of screening events matters.*  Replacing the 96 late
  events by 4 loses more than freezing at 20000 does; the events
  between 4000 and 20000 targets carry most of the gain.
- *Where candidates come from matters.*  Perturbing surviving units
  (direction $e + 0.3u$, offset moved 30 % towards a recent center)
  beats fresh random candidates in all ten comparisons, by 0.004 to
  0.12 bits; with it a 200-unit bank reaches the CT-2 level of 400
  units on Mackey–Glass.  AGOP-shaped directions help at window 4 and
  on ECG record 208 and hurt at windows 8–20.
- *Selected banks transfer.*  The final `T200` bank of one stream,
  frozen and given a cold decoder on another seed of the same
  generator, beats `T200` run on that stream itself on all four
  synthetic sources, in the time of `fixed-200`.  From ECG record 100
  it transfers to record 112 (3.250 against 3.257 online) and fails on
  record 208 (3.878, worse than `fixed-800`).
- *Early turnover damages a good bank.*  Resuming turnover from the
  donor bank with CT-2's early schedule (every 200 targets from the
  start) is worse than leaving it frozen on the synthetic sources: OBS
  on a few hundred rows discards units that are good in the long run.

**Probes 18 and 20: banks selected offline on two other streams** (100
rounds of 200 mutation candidates and OBS on the pooled rows; frozen;
cold decoder).  Probe 18 completed only its first fold (test stream
100; a scripting error stopped the later arms); probe 20 covers test
stream 102 / record 208.

| test stream | arm | Mackey–Glass | Lorenz | Rössler | Hénon | ECG |
|---|---|---:|---:|---:|---:|---:|
| 100 | `T200` online (probe 17) | 2.273 | 2.461 | 2.220 | 3.047 | 3.124 |
| 100 | `T200` online, mutation | 2.168 | 2.442 | 2.235 | 3.020 | 3.081 |
| 100 | offline 200, fresh candidates | 2.199 | 2.381 | 2.169 | 2.998 | 3.225 |
| 100 | offline 200, mutation (`pre200`) | 2.131 | 2.368 | 2.166 | 2.969 | 3.157 |
| 100 | `pre200`, turnover resumed at 5000 | 2.135 | 2.381 | 2.170 | 2.969 | 3.062 |
| 100 | offline 400 (`pre400`) | 2.108 | 2.264 | 2.130 | 2.883 | 3.125 |
| 102 / 208 | `fixed-800` (probe 17) | 2.744 | 2.578 | 2.371 | 3.023 | 3.796 |
| 102 / 208 | `T200` online (probe 17) | 2.291 | 2.450 | 2.205 | 3.048 | 3.745 |
| 102 / 208 | `pre200` | 2.123 | 2.379 | 2.153 | 2.971 | 3.733 |
| 102 / 208 | `pre200`, turnover resumed at 5000 | 2.136 | 2.385 | 2.154 | 2.982 | 3.681 |
| 102 / 208 | backprop-trained 200 (best of three) | 2.980 | 2.575 | 2.252 | 3.251 | 3.875 |

- Offline selection on other streams gives, on the synthetic sources,
  a frozen 200-unit bank better than online turnover on the test stream
  and a frozen 400-unit bank at or below the CT-2 means of the
  3200-unit banks (which were measured on other seeds), in 5–13 s per
  100000 symbols.
- On ECG, pooling two records and using mutation repairs most of the
  failed transfer to record 208 (3.733 against 3.878 from one record),
  and resuming turnover from the pretrained bank is the best ECG arm on
  both records while doing nothing on the stationary synthetic sources.
  That is the pattern expected of adaptation to a stream that differs
  from the training streams.
- Decoder statistics carried over from the training streams lowered
  the whole-stream rate by about 0.05 bits on the synthetic sources and
  0.03 on ECG record 208 at a weight of 1000 rows, and raised it at
  100000 rows on ECG.  The probe also shortened the uncoded prefix from
  window + 500 to window + 100 in those arms, so the two effects are
  not separated.
- *The gradient comparison is not established.*  The hidden layer of a
  one-hidden-layer abs network trained by Adam with periodic exact
  readout solves, used as a frozen bank in the same scorer, was 0.10 to
  0.86 bits worse than `pre200` and improved with training length.  The
  reviewer showed the recipe to be weak: raw unstandardized lags, one
  rate for all parameters, no full-batch polish; adding a ridge and
  L-BFGS polish alone moved a short Hénon check from 4.60 to 3.89 bits.
  Nothing may be concluded yet about selection against gradient
  training.

**Probe 19: regime switch** (Mackey–Glass, delay 17 → 30 → 22 at thirds
of 150000 symbols, window 32 so that every delay is inside the window;
bits per third).  A first run at CT-2's window of 20 was discarded:
the later regimes are then limited by the missing delayed term for
every arm.

| stream | arm | first third (delay 17) | second (30) | third (22) |
|---|---|---:|---:|---:|
| switch | `fixed-800`, all history | 3.054 | 6.796 | 6.818 |
| switch | bank pretrained on delay 17, frozen | 2.235 | 7.553 | 6.907 |
| switch | pretrained, turnover resumed, full replay | 2.266 | 5.094 | 4.832 |
| switch | pretrained, turnover resumed, 10000-row replay | 2.285 | 3.940 | 3.194 |
| switch | `T200` with mutation, full replay | 2.388 | 4.997 | 4.801 |
| switch | `T200` with mutation, 10000-row replay | 2.410 | 3.879 | 3.140 |
| stationary | `fixed-800` | 3.054 | 2.827 | 2.812 |
| stationary | pretrained, frozen | 2.235 | 2.088 | 2.085 |
| stationary | pretrained, turnover resumed, full replay | 2.266 | 2.076 | 2.064 |
| stationary | pretrained, turnover resumed, 10000-row replay | 2.285 | 2.118 | 2.117 |
| stationary | `T200` with mutation, full replay | 2.388 | 2.101 | 2.077 |
| stationary | `T200` with mutation, 10000-row replay | 2.410 | 2.132 | 2.120 |

- A bank selected for one regime is specific to it: frozen, it is the
  worst arm after the switch, worse than the random 800-unit bank.
- Turnover with a bounded replay window recovers: 3.2 and 2.5 bits in
  the last 25000 symbols of the second and third regime, where every
  full-history arm stays above 4.4.  In the stationary control the
  bounded window costs 0.03–0.05 bits.
- Missing control: a fixed bank whose statistics forget at the same
  rate.  Without it the recovery cannot be divided between forgetting
  in the decoder statistics and replacement of units.  The run used the
  stationary grid; 1509 symbols of the switch stream fall in the two
  end cells (an upper bound on clipping, not a count of it).

**Implications for the next phase.**

- The object worth testing is a small bank *selected on other streams*
  and deployed frozen: it removes the time cost of turnover from the
  coder, and the probes put it at or beyond online turnover on
  stationary sources.
- Resumed turnover is then the adaptation mechanism for streams unlike
  the training streams (ECG patients, regime switches), started late
  enough that OBS has data.
- A comparison with gradient-trained features needs a properly trained
  comparator before anything is said.

**Defects and improvement opportunities noticed** (none changes a
registered CT-2 verdict).

- The CT-2 scorer replays history twice per turnover, once per decoder
  column, although the two Gram matrices differ only by the warmup rows;
  one pass suffices (the probe scorer does this and agrees to rounding).
- Re-solving both columns from scratch every 100 targets dominates the
  time of the wide banks; all CT-2 time ratios are properties of this
  scorer.
- Calibrating at 20000 symbols selected `refresh-800` in every family;
  at 100000 symbols it was the worse 800-unit arm on two.
- The ECG ridge grid ends at $10^{-3}$, which all wide ECG arms
  selected.
- CT-2's early turnover schedule (every 200 targets from the start) is
  a cold-start device and is harmful from a good initial bank.
- Probe library: exported decoder statistics omit the final block
  while counting its rows (a slight underweighting of the probe's
  priors); a prior is silently dropped by a later turnover; the first
  PhysioNet download attempt wrote empty files because redirects were
  not followed (caught by the checksum reader, not by the download).

## Phase CT-3 — banks selected on other streams, deployed frozen

### Pre-registration (written before any CT-3 result exists)

**Questions**, each asked separately for the five CT-2 families, on
streams never used for selection or tuning, at 100000 symbols:

- P: does a 200-unit bank selected offline on training streams and used
  frozen, with a decoder that starts cold, code better than the
  registered random bank of 800?
- W: does a 400-unit bank selected and used likewise code better than
  the registered random bank of 3200?
- O: does that frozen 200-unit bank code better than a 200-unit bank
  under online turnover from a random start (CT-2's `T200`)?
- M: does the mutation recipe for candidates improve that online
  turnover?
- A: does resuming turnover on the test stream, on the registered
  schedule, improve on the frozen pretrained bank?

These are comparisons of specified procedures with registered
comparators.  P and W address two width budgets, not a width law.  O
compares two deployment procedures; the offline arm also differs in
having seen other streams and in using mutation.  M tests the whole
recipe (inherited gains and offsets included).  The tests concern one
pretrained bank per family and width, fixed before evaluation: the ten
streams replicate the deployment of that bank, not pretraining.  The
ideal rates assume that coder and decoder share the bank; its
serialized size is reported separately.  No width-equivalence factor,
rate floor, time or file-size claim, and no claim about gradient
training.

**Streams.**

- *Synthetic.*  Training: seeds 100–102 at 100000 symbols (the CT-2
  calibration seeds, extended).  Evaluation: seeds 400–409.  CT-2
  grids, low noise; clipped observations counted, grid unchanged.
- *ECG.*  Training: the first 100000 samples of thirteen records, in
  this order: 100, 112, 208, 101, 209, 230, 102, 231, 207, 212, 222,
  114, 107.  Evaluation: the next ten records of the CT-2 permutation:
  219, 105, 119, 217, 121, 234, 115, 116, 210, 233.  Only a record
  whose first 100000 samples leave $[0, 2047]$ is replaced (next: 113,
  108, 203), and the replacement is logged; a failed fit is a failed
  cell.  Lead and pacing status are reported (217 is paced).
  Conclusions are limited to these generators and this database.

**Scorer.**  The CT-2 scorer.  Windows and ridges are CT-2's
calibration choices, fixed and not re-tuned (not claimed to be
conservative): every 200-unit turnover or pretrained arm uses `T200`'s
ridge, every 400-unit arm `T400`'s, comparators their own.  One
recalibration: all wide ECG arms selected the largest ridge of the CT-2
grid, so the ECG 3200-unit comparator is re-selected, arm and ridge
together, among `fixed-3200` and `refresh-3200` over
$\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ by mean whole-stream
codelength on the three calibration records at 20000 samples (ties by
lexicographic key), and reported as recalibrated; a selection at
$10^{-1}$ is reported, the grid not extended again.

**Offline selection (pretraining).**  For a family, a width $n$ and a
pretraining seed:

- rows: all lag windows of the training streams, none straddling two
  streams; if there are more than 300000, each round uses its own
  seeded sample of 300000 rows without replacement;
- round zero: $n$ random units (hypersphere directions, gains
  U(0.5, 2), centers from 1000 seeded random rows);
- 100 rounds; each draws 1000 seeded random rows as its center pool,
  appends $n$ mutation candidates, accumulates the joint statistics of
  the $2n$ units over the round's rows and prunes to $n$ by batched OBS
  on the mean target (CT-2 convention: downdating, 10 % per round, the
  arm's ridge evaluated on the joint statistics);
- *mutation*: a parent drawn uniformly with replacement from the bank
  before growth; direction $e' \propto e + \rho u$ with $u$ uniform on
  the unit sphere and $\rho = 0.3$; gain unchanged; offset
  $o' = o + \rho\,(x_c \cdot e' - o)$ with $o = -b/g$ and $x_c$ a
  random row of the center pool; RNG streams keyed by round.

Pretraining seed 0 gives the bank of the primary contrasts at each
width.  Two further 200-unit banks (seeds 1, 2) are scored on the same
streams and shown beside it, never pooled as replicates; W has no such
check.  Training identifiers, seeds and the SHA-256 of every bank are
fixed in the manifest before evaluation and carried by every row that
uses a bank.

**Arms** on every evaluation stream.

- `pre200`, `pre400`: pretrained bank, frozen; decoder refit every 100
  targets from the test stream only; CT-2 prefix (window + 500).
- `pre200+T`: `pre200` with turnover at 5000, 6000, … scored targets
  (mutation candidates, center pool the most recent 1000 windows, full
  replay, OBS as CT-2), none after the final block.
- `T200` (CT-2: fresh candidates, CT-2 schedule) and `T200-mut` (the
  same with mutation candidates; identical initial bank).
- Comparators: `refresh-800` (the CT-2 selection in every family) and
  `fixed-800`; the CT-2-selected 3200 arm (`refresh-3200` for
  Mackey–Glass, Lorenz, Rössler; `fixed-3200` for Hénon; the
  recalibrated arm for ECG).
- Descriptive: `init200` (the exact round-zero bank of `pre200`,
  frozen: separates selection from drawing centers on the training
  streams; it does not separate OBS from mutation); `pre200` at seeds
  1, 2; `pre200+prior` and the pair `pre200-p100`,
  `pre200+prior-p100` (prefix window + 100), so that prior and prefix
  are not confounded; `bp200`; `fixed-200`, `ar`, `order0`; on ECG the
  CT-2 external coders.

**Decoder prior** (descriptive arms).  The frozen bank is run through
the scorer over each training stream separately, each from its own
cold start with the CT-2 prefix.  The mean column's Gram and
cross-product are summed over all absorbed rows, final block included;
the variance column's over its eligible rows with that run's coding
errors.  Each column's sums are divided by its own row count,
multiplied by 1000, and added to the test stream's initial statistics;
the variance column is then active from the first scored block.  A
prior is never combined with turnover.

**Gradient comparator `bp200`** (descriptive; one recipe, not a tuned
frontier of gradient methods; it compares frozen representations under
one scorer).  A one-hidden-layer abs network with 200 hidden units and
a linear readout, squared error on the next value, lags standardized
by one scalar mean and scale from the fit rows (folded back into the
bank), hidden layer initialized from a random bank.  Stage 1: Adam,
batch 1024, hidden rate $\eta$, readout rate $10\eta$, cosine schedule
to zero over $E$ epochs; every 200 steps the readout is re-solved by
ridge (the arm's ridge) on all fit rows and its Adam state reset.
Stage 2: full-batch L-BFGS (strong Wolfe, history 20) on the hidden
parameters, minimizing the ridge objective with the readout re-solved
before every evaluation and the readout and ridge strength treated as
constants in the gradient (exact for a fixed ridge by the envelope
theorem, approximate for the trace-scaled one), until the relative
decrease is below $10^{-9}$ or 500 iterations.  $(\eta, E)$ from
$\{10^{-3}, 3\times10^{-3}\} \times \{40, 120\}$ by whole-stream
codelength of the resulting frozen bank on the last-listed training
stream, fitted on the others (seed 0, ties by lexicographic key); then
refitted with that configuration on all training streams at seeds 0,
1, 2.  All three are reported with their training time; no evaluation
stream influences any choice.

**Primary contrasts** (paired by stream; mean whole-stream ideal bits
per symbol): P `pre200` − `refresh-800`; W `pre400` − the 3200
comparator; O `pre200` − `T200`; M `T200-mut` − `T200`; A `pre200+T`
− `pre200`.

**Tests.**  Twenty-five one-sided paired Student-t tests (five
contrasts, five families, ten pairs each) of a nonnegative mean
difference, Holm-adjusted at a family-wise 5 %.  A claim is supported
for a family only if Holm rejects; a non-pass is not equivalence, harm
or absence of adaptation.  All twenty-five hypotheses stay in the
correction; a contrast with a missing or failed cell takes $p = 1$.
Reported for every contrast: all ten differences, mean, paired standard
deviation, unadjusted one-sided 95 % bound; for ECG also leave-one-
record-out means.  Expectations from the probes, for the record and not
criteria: P, W, O and M pass on the synthetic families; on ECG P and A
pass and O is open; A on the stationary synthetic families is small
and of either sign.

**Secondary (descriptive).**  `pre200` − `T200-mut`; `init200`; bank
seeds 1 and 2; `bp200` − `pre200` at each seed; prior and prefix arms
on identical symbol ranges; rates of the first 5000 symbols and per
5000-symbol segment; ECG per-record table with lead, pacing and one
similarity measure fixed here (Euclidean distance between the record's
autocorrelation at lags 1–32 over its first 20000 samples and the mean
of the training records' vectors; no subgroup test); external coders
as "ideal bits against real lossless file bits"; scorer time and
deployed state as in CT-2; pretraining time; serialized bank size.

**Acceptance tests for the implementation.**  (i) With fresh
candidates and the CT-2 schedule, archived CT-2 rows are reproduced
exactly.  (ii) Injecting a bank's own leading units reproduces
`fixed-n`; an injected bank without events never changes.  (iii)
Suffix causality with an injected bank, with resumed turnover and with
a prior.  (iv) Mutation: parents from the pre-growth bank, unit-norm
directions, the stated offset rule on a hand example, round- or
event-keyed RNG, `T200` and `T200-mut` share the initial bank.  (v)
Pretraining: deterministic; no window across a stream boundary; the
round statistics equal a direct recomputation; round-zero bank saved;
no dependence on evaluation streams.  (vi) The prior equals directly
recomputed and scaled statistics per column, final block included, and
is rejected in combination with turnover.  (vii) `bp200`: the bank
reproduces the network's hidden activations to rounding; explicit
generators only; the selection uses training streams only.  (viii) The
recalibration touches only the ECG 3200 comparator.

**Execution.**  As CT-2: pinned code identity; one journal per family;
rows flushed per cell with `code_identity`, configuration hash, input
hashes and bank hash; pretraining and all selections completed and
frozen in the manifest before the first evaluation cell.  Estimated
cost: about 730 scorer-seconds per evaluation stream, 530 of them the
3200-unit comparator; 50 streams on two three-thread workers, 5–6 h,
plus 2–3 h of pretraining, comparator recalibration and `bp200`
training.  The scorer may compute both columns' statistics in one
replay pass if acceptance test (i) still holds.

### Design review

The draft was reviewed before freezing by GPT-6.2 Astra, after a
correctness review of the probe code by GPT-6.2 Sol.  Adopted from the
design review: the explicit decision and failure rules; all five
contrasts kept with A also on the synthetic families, and their
wording as procedure comparisons; the artifact (one-bank) scope with
bank hashes frozen and seeds 1, 2 shown unpooled; "fixed" instead of
"conservative" for inherited ridges; re-selection of the ECG 3200
comparator's arm as well as its ridge; the `init200` attribution
control; the pinned `bp200` recipe and the bound on what it shows; the
per-column prior definition; one ECG similarity measure.  From the code
review: the prior and prefix arms on identical symbol ranges; the
stronger gradient recipe (standardization, separate rates, full-batch
polish); no prior with turnover.

### Amendment 1 (2026-12-07; before implementation, no CT-3 result exists)

Descriptive additions only; contrasts, tests and comparators are
unchanged.  Both were intended probes that did not run.

- *Selection length.*  The seed-0 200-unit bank is also saved after 25
  and 50 rounds and continued to 200 rounds; `pre200@25`, `pre200@50`
  and `pre200@200` are scored frozen like `pre200`.  This shows whether
  100 rounds is near saturation.
- *Mutation scale.*  Two further seed-0 200-unit banks are selected with
  $\rho = 0.1$ and $\rho = 0.6$ and scored frozen (`pre200-rho0.1`,
  `pre200-rho0.6`).

### Implementation and launch

- Center pools draw with replacement from the pooled training rows;
  the separate round-specific 300000-row statistics cap draws without
  replacement. Round snapshots and fits are checkpointed independently.
  Saved banks are encoder rows, biases, and gains in that order
  (little-endian float64); the reported size is for those tensors, not
  a standalone codec file.
- `bp200` initializes its readout with the full training ridge solve and
  includes the final partial minibatch in each shuffled epoch. L-BFGS
  uses the per-row ridge objective with the detached ridge and readout
  for its gradient; it checks relative decrease on accepted iterates.
  The ECG autocorrelations use centered samples and normalize every
  lag by the lag-zero sum of squares. Prefix/prior differences use a
  common suffix starting at `window + 500`, alongside per-segment rates
  that include the uniform prefix's cost.
- The commands `prepare`, `freeze`, `evaluate`, and `summarize` can
  run separately. `prepare` never reads evaluation streams. `freeze`
  verifies all five preparation journals and artifact hashes and seals
  them in `frozen.json`; `evaluate` refuses to score without that file.
  Numerical fit failures are persisted and affect only contrasts with
  a missing or failed pair. Checkpoint verification and unexpected
  errors stop the runner rather than being counted as statistical
  failures.

The pre-launch check revises the earlier cost estimate. With three
threads, a 200-unit, 100-round selection on unregistered Hénon streams
took 210 s; frozen and resumed-turnover scoring took 1.6 s and 66 s
per 100000 symbols, respectively. At the full ECG training-row count,
an unregistered recipe using shifted training prefixes took about
19 s per steady-state Adam epoch and 6 s per L-BFGS iteration after
startup, including extra line-search trials. Extrapolating those
measurements and CT-2 scorer times to the fixed two-lane schedule
suggests roughly 17–19 hours if most polishes approach the 500-iteration
cap; early convergence can shorten preparation, and later line-search
costs may vary. No CT-3 evaluation stream was used for these checks.

From the pinned `run/ct-3` checkout, launch on AC with output and ECG
data outside that checkout:

```bash
env -u LD_PRELOAD PYTHON=/absolute/path/to/leenef/venv/bin/python \
  bash benchmarks/compression/run_ct3.sh /absolute/path/to/ct3-output \
  /absolute/path/to/leenef/.worktrees/compression/data/physionet_mitdb
```

The driver uses two three-thread lanes on this host, runs all preparation
before any evaluation, and writes per-family stage logs. Resume with the same
command, checkout, affinity, and output directory. Run the watchdog separately
from the same pinned checkout; it watches the active phase, reports stalls,
and verifies the final summary against the journals:

```bash
env -u LD_PRELOAD PYTHONPATH="$PWD/src:$PWD" /absolute/path/to/leenef/venv/bin/python \
  -u -m benchmarks.compression.watch_ct3 --out /absolute/path/to/ct3-output \
  --identity "$(git rev-parse HEAD)"
```

### Queued after CT-3 (not registered)

- *Regime switch.*  Frozen and resumed banks crossed with full and
  10000-row statistics, rebuilt at identical times, including a fixed
  bank that forgets at the same rate; a window covering every delay; a
  grid calibrated on the drift streams; saturation counted from the
  raw values.
- *Codec.*  A range coder over the frozen pretrained model with the
  decoder prior on ECG: bit-exact round trip and real file sizes
  against the external coders.
