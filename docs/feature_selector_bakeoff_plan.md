# Feature selector bake-off — plan (DRAFT, nothing run)

Status: approved by the user 2026-12-13 (selectors, tests, October referee). The winner replaces nothing until the
user has seen the results. Cost multipliers below are guesses, not measurements. Code: `featgen/selbake.py`,
`featgen/selbake_synth.py` (test 1), `featgen/selbake_real.py` (tests 2-3), config
`configs/feature_selector_bakeoff_v1.json`.
Origin: `configs/pipeline_redesign_v1.json` `future_work[0]` (2026-12-09) and `docs/STAN_PROJEKTU.md` §3 / §8.6:
replace the correction model of 8 shallow trees with something stronger; prepare variants for the user to choose.

## 1. Fixed by the user (2026-12-13)

- Feature selection stays a separate process. The Student (its architecture, metric, training) is **not** used
  inside the selector and **not** used to judge the selectors.
- The selection metric stays cross-entropy on the soft Oracle labels.
- Speed matters (the selector runs once per meta-study trial); this is why it is tree based.
- Several selectors are compared with short tests that still give decisive information; the best one is chosen.

## 2. Current selector (baseline) and its weak points

Greedy forward pass over the 9 generators in a fixed order (RP, VP, ADX, MACD, CHAIKIN, KC, BB, STOCH, MA); one TPE
study per generator, 1024 valid configurations in total (v4 split); sample 24 576 train / 4 096 validation rows per
inner fold, sequences of 128 minutes, seed 37 (`configs/trilevel_next_search_space.json`). Score per candidate
(`featgen/metric5.py`): reference F0 = 150 trees depth 4 on BASE+; correction D_X / D_XZ = 8 trees depth 3,
32 bins, min 2000 rows per leaf on top of F0; `score = s_0 - max(0, s_1..s_3)` (relative CE drop minus the
time-shift control). Accepted when score > 0. Wall time about 8.5 min per selection (12 threads,
`reports/meta5_selector_bench_20261208`).

Weak points:
1. Capacity: 8 trees with 8 leaves of >= 2000 rows see only strong, simple effects.
2. No noise threshold: any score > 0 is accepted. The t77 second pass added 69 columns with gains 0.0003-0.0036.
3. Order dependence and no removal: an early weak acceptance shapes every later decision and is never revisited.
4. F0 is fairly weak, so a candidate can score by re-expressing information already in BASE+ (the residual is
   not clean).

## 3. Candidate selectors

All are tree based, use soft-label CE, and keep the current generator domains, TPE, sample and calendar unless
stated. Exact capacities of variants 3-5 are fixed by a short pre-sweep on test 1 (synthetic) before the real tests.

| # | Name | Change against the baseline | Expected cost |
|---|------|-----------------------------|---------------|
| 1 | `baseline` | none (reference point) | 1x |
| 2 | `noise_gate` | same score; a configuration is accepted only if its score beats the 95th percentile of a null made from the same configuration's columns permuted in whole days inside each fold (keeps their distribution and autocorrelation, breaks the link to the labels), 16 null draws per accepted candidate | ~1.1-1.2x |
| 3 | `strong_correction` | `noise_gate` + correction 32-64 trees, depth 4-5, min 200-500 rows per leaf | ~2-4x |
| 4 | `strong_both` | `strong_correction` + stronger F0 (300-500 trees, depth 6; cached per BASE+) so the residual is cleaner | ~3-5x |
| 5 | `pool_shadow` | non-greedy: each generator's TPE runs against BASE25 only (order free, parallel) and keeps its top 4 distinct configurations; the pooled ~36 configurations plus one day-permuted "shadow" copy each go into one joint GBDT; a configuration is kept when its grouped drop-out CE loss beats the best shadow in >= 4 of 5 repeats (different sample seeds); then one backward pruning pass | ~3-6x |

Optional add-on for 2-4: a backward pruning pass (drop an accepted configuration when removing it does not raise
the CE beyond the noise threshold).

## 4. Tests (short, decisive, in this order; each needs approval of its budget)

### Test 1 — synthetic controls (minutes, CPU)
Restore the known-answer cases of the removed `featgen/mcmp_synth.py` (commit `3442b5e^`): pure noise, exact copy,
rescale, function of X, jointly redundant column, true signal, weak signals at noise 0.25-4, interaction (XOR),
pair, dependence that disappears or reverses over time, NaN patterns. Run every selector's accept / reject
decision on them. Measures: false accepts on the null cases, detection of the weak signals.
Also used for the capacity pre-sweep of variants 3-5.

### Test 2 — real null (about 1 h)
Real generator configurations of t70 with their columns permuted in whole days (link to the labels destroyed).
Measure the false-accept rate of every selector over 9 generators x 20 permutations. The baseline is expected to
accept a visible share; a good selector accepts about 5% or less.

### Test 3 — real bake-off with an independent referee (main test)
- Oracle trials: t70 (current leader), t77, and one mid-table trial.
- Each selector runs with the meta-study budget (1 pass, 1024 configurations) on data **before 2026-10-01**, with
  the meta-study inner layout shifted one month back (inner validation months July, August, September), for sample
  seeds 37 and 38.
- Referee (not used by any selector; separate code): LightGBM with a soft-label multiclass CE objective,
  trained on all admitted rows before 2026-09-17 on BASE25 + the selected columns, early stopping on
  2026-09-17 to 2026-10-01, scored on **October 2026**, which no selector saw.
- Main measure: relative CE drop on October against the same referee on BASE25 alone.
- Side measures: number of columns, wall time, agreement between seeds 37 and 38 (share of common
  configurations), referee spread between the seeds.
- Second month (September, selection before 2026-09-01) only if the October result is a tie.

### Decision rule (fixed before any result)
Best = highest mean referee gain over the 3 trials x 2 seeds. If two selectors are within the seed spread, take the
faster one, then the one with fewer columns. A selector with clearly worse false accepts in tests 1-2 needs a
clearly better referee gain to win.

## 5. Rough budget (to be measured on one generator first)

Test 1: under 30 min. Test 2: about 1 h. Test 3: 5 selectors x 3 trials x 2 seeds = 30 selections, about 9 min
(baseline) to about 50 min (`pool_shadow`) each, plus 33 referee fits: roughly 10-15 h of wall time on the local
machine. These are estimates, not measurements.

## 6. Decisions

- 2026-12-13: candidate list and tests accepted; October with an independent LightGBM referee accepted; the winner
  replaces nothing for now, the user decides after seeing the results.
- 2026-12-13 after test 1 (reports/selector_bakeoff/test1_synthetic.md): tests 2 and 3 compare three selectors:
  `baseline`, `noise_gate`, `strong_correction` (32 trees, depth 4, min 500 rows per leaf, with the gate).
  `strong_both` and `pool_shadow` are dropped. Heavy runs go on the user's machine.
- Open: the third (mid-table) trial of test 3; budget of tests 2 and 3 (after one-generator timing).
