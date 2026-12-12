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
