# Selector bake-off, tests 2 and 3: real data (2026-12-13)

Plan: [docs/feature_selector_bakeoff_plan.md](../../docs/feature_selector_bakeoff_plan.md). Code:
`featgen/selbake_real.py` (commit ce21a9c). Run on the user's laptop (i7-13650HX, 20 logical cores, 12 selector
threads), 03:52-06:32 local time; inputs read from the meta-study trilevel_meta_v5 (no Oracle path or labels
recomputed). Selection on rows before 2026-10-01 (inner validation July / August / September), 1 pass x 1024
configurations (meta-study split). Raw files on the laptop: `data/results/featgen/selector_bakeoff/`
(`tests23_summary_final.json`, `tests23.log`, `runlogs*`).

Selectors: `baseline` (v5: 8 trees depth 3, accept score > 0), `noise_gate` (v5 + gate: winner must beat the 95th
percentile of 16 day-permuted copies of itself), `strong_correction` (32 trees depth 4, min 500 rows, with the gate).

## Test 2: generator outputs permuted in whole days (t70); every acceptance is false (9 generators)

| selector | permutation 1 | 2 | 3 | wall per run |
|---|---|---|---|---|
| baseline | 9 | 9 | 8 | 4.3-5.0 min |
| noise_gate | 9 | 8 | 7 | 4.4-5.2 min |
| strong_correction | 9 | 8 | 7 | 6.8-7.5 min |

## Test 3: LightGBM referee, relative CE drop on October 2026 against BASE25 alone (columns, configurations)

| trial / seed | baseline | noise_gate | strong_correction |
|---|---|---|---|
| t70 / 37 | 5.87 % (94, 9) | 5.54 % (90, 8) | 5.60 % (58, 8) |
| t70 / 38 | 5.09 % (134, 9) | 5.09 % (134, 9) | 6.19 % (134, 9) |
| t77 / 37 | 6.63 % (86, 9) | 7.04 % (106, 8) | 5.79 % (118, 9) |
| t77 / 38 | 6.83 % (86, 9) | 6.83 % (86, 9) | 7.39 % (126, 9) |
| t47 / 37 | 6.26 % (102, 9) | 6.27 % (97, 8) | 6.31 % (113, 8) |
| t47 / 38 | 6.31 % (102, 9) | 6.31 % (102, 9) | 5.97 % (118, 9) |
| mean | 6.16 % | 6.18 % | 6.21 % |

t47 = middle of the meta-study ranking (Y 0.1256, rank 38 of 76 complete trials with Y > -1, t70 and t77
excluded). Referee: best iteration 45-63 on BASE25 alone (14-16 s), 21-79 with a selection (19-38 s per fit).
Selection wall time in test 3: baseline 3.7-5.0 min, noise_gate 3.9-6.0 min, strong_correction 5.7-8.9 min.
The first four t70 runs hit a one-minute referee range bug (terminal minute without a label), fixed in ce21a9c and
resumed from the saved selections.

## Findings

1. **All three selectors accept almost every generator even when its output carries no aligned information**
   (7-9 of 9). The acceptance rule "best of ~100 TPE scores > 0" is not a filter on real data: the maximum of many
   noisy scores is positive. The gate compares the winner with copies of itself, not with the best of a study of
   junk, so it removes at most 2 of 9.
2. **The referee cannot tell the selectors apart**: means 6.16 / 6.18 / 6.21 %, seed spread up to 1.6 points. The
   decision rule of the plan (best mean unless within the seed spread, then the faster one) picks `baseline`.
3. Different selections with 58-134 columns reach about the same October gain, so which configuration is taken
   per generator seems to matter little for the referee.
4. Tests 2 and 3 together say the current acceptance step is the weak point, not the capacity of the correction
   trees. A useful next check is a threshold aware of the maximum (the winner must beat the best score of the same
   study run on permuted output), and whether generators help the referee at all compared with random
   configurations.

## Control: random configurations instead of a selection (2026-12-13, 11:21-11:32)

One uniformly drawn valid configuration of each of the 9 generators (`--random-control 5`, seeds 100001-100005,
the same configurations for every trial), no selection, same referee. Relative CE drop on October against BASE25
alone (columns in brackets):

| trial | draw 1 (94) | draw 2 (126) | draw 3 (142) | draw 4 (102) | draw 5 (102) | random mean | selection mean (test 3, 6 runs) |
|---|---|---|---|---|---|---|---|
| t70 | 5.33 % | 4.47 % | 3.75 % | 4.31 % | 4.65 % | 4.50 % | 5.56 % |
| t77 | 6.15 % | 5.83 % | 4.69 % | 5.10 % | 5.92 % | 5.54 % | 6.75 % |
| t47 | 4.70 % | 5.98 % | 5.98 % | 6.05 % | 5.72 % | 5.69 % | 6.24 % |
| all | | | | | | 5.24 % | 6.18 % |

- Generator columns as such give most of the gain (5.2 % with random configurations).
- The selection adds about 0.9 points on average (t70 +1.1, t77 +1.2, t47 +0.6); the best random draw still beats
  the worst selection run of every trial, so the ranges overlap.
- Referee fits 23-40 s, best iterations 23-125.

Conclusion of the bake-off: the selection is useful (about +0.9 points over random configurations), none of the
tested alternatives (noise gate, 32-tree correction; earlier dropped: stronger reference, pool with shadows) beats
the current v5 selector, and the current acceptance rule does not filter junk (test 2).
