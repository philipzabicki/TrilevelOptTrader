# Rounds selector vs the current (greedy) selector, and the rounds stopping threshold (2026-12-13)

Test 3 layout (selection on rows before 2026-10-01), three new meta-study trials t72 / t73 / t50 (upper, middle,
lower part of the COMPLETE ranking, see `configs/feature_selector_bakeoff_v1.json`, `real.rounds_comparison`) x
sample seeds 37 / 38 = 6 runs. Selectors: the current one (`baseline`: one generator after another, v5 decisions,
at most one configuration per generator) and the rounds selector (`rounds`: top_k 8 per generator into a common
pool, best-first rounds, no per-generator limit; run with threshold 0, other thresholds read off as prefixes of the
same run). Scores: relative CE drop of the referee (LightGBM) with the selected columns against BASE25 alone, in %.
Results: `data/results/featgen/selector_bakeoff/test3/<trial>/{baseline,rounds}/s<seed>/`; threshold scan by
`selbake_real --threshold-scan` (commit dc01f3a).

Noise level: the two sample seeds of the same trial and selector differ by up to about 1 point (t73 threshold 0:
5.54 vs 6.54); differences of a few tenths are within that.

## Part 1 - October: current selector vs rounds at threshold 0 and 0.002

cfg/cols = selected configurations / columns. Time = logged session wall time of the selection run; the 0.002
column is a prefix of the threshold-0 run, so it has no separate time (a real 0.002 run would stop earlier).

| run | current: Oct | cfg/cols | time min | rounds 0: Oct | cfg/cols | rounds 0.002: Oct | cfg/cols | rounds run time min |
|---|---|---|---|---|---|---|---|---|
| t72 seed 37 | 5.325 | 9/110 | 5.2 | 6.073 | 33/280 | 5.601 | 2/28 | 13.9 |
| t72 seed 38 | 5.098 | 9/110 | 4.6 | 6.101 | 39/620 | 5.411 | 4/81 | 24.6 |
| t73 seed 37 | 6.194 | 9/118 | 4.9 | 5.539 | 11/145 | 5.669 | 4/60 | 8.5 |
| t73 seed 38 | 5.721 | 9/102 | 5.1 | 6.539 | 33/281 | 6.188 | 4/56 | 17.3 |
| t50 seed 37 | 3.777 | 9/94 | 4.5 | 3.449 | 4/60 | 2.959 | 1/26 | 5.0 |
| t50 seed 38 | 3.825 | 9/86 | 4.2 | 3.873 | 30/308 | 3.327 | 2/31 | 13.9 |
| mean | 4.990 | 9.0/103 | 4.7 | 5.262 | 25.0/282 | 4.859 | 2.8/47 | 13.9 |

- Rounds at threshold 0 is on average 0.27 points above the current selector (4 of 6 runs higher), with 2.8x as
  many configurations (25 vs 9) and about 3x the selection time.
- Threshold 0.002 keeps only 1-4 configurations and is on average 0.13 points below the current selector.

## Part 2 - threshold scan on the inner months (July / August / September)

Rolling referee per month (trained before month start minus 14 days, early stopping on those 14 days, scored on the
month); value = mean of the three months; selection set in brackets (configurations/columns). The current selector
was not scored on these months.

| run | 0 | 0.0001 | 0.0002 | 0.0005 | 0.001 | 0.002 |
|---|---|---|---|---|---|---|
| t72 seed 37 | 5.941 (33/280) | 5.845 (20/223) | 5.690 (13/178) | 5.438 (10/147) | 5.849 (9/145) | 5.557 (2/28) |
| t72 seed 38 | 5.847 (39/620) | 5.951 (24/443) | 5.823 (16/290) | 5.823 (16/290) | 5.965 (10/178) | 5.641 (4/81) |
| t73 seed 37 | 5.878 (11/145) | 5.878 (11/145) | 5.878 (11/145) | 5.878 (11/145) | 5.904 (9/139) | 5.248 (4/60) |
| t73 seed 38 | 6.116 (33/281) | 6.142 (17/216) | 6.142 (17/216) | 5.775 (12/124) | 5.536 (10/122) | 5.568 (4/56) |
| t50 seed 37 | 3.233 (4/60) | 3.233 (4/60) | 3.233 (4/60) | 3.233 (4/60) | 3.200 (3/55) | 2.869 (1/26) |
| t50 seed 38 | 3.743 (30/308) | 3.691 (11/98) | 3.664 (8/94) | 3.664 (8/94) | 3.596 (3/33) | 3.203 (2/31) |
| **mean** | **5.126** | **5.123** | **5.072** | **4.969** | **5.008** | **4.681** |
| mean cfg / cols | 25.0 / 282 | 14.5 / 198 | 11.5 / 164 | 10.2 / 143 | 7.3 / 112 | 2.8 / 47 |
| mean July | 5.311 | 5.258 | 5.239 | 5.149 | 5.134 | 4.742 |
| mean August | 5.292 | 5.314 | 5.206 | 5.014 | 5.161 | 4.800 |
| mean September | 4.777 | 4.799 | 4.770 | 4.743 | 4.730 | 4.501 |

- From 0 to 0.0002 the mean changes by 0.05 points (within noise) while the selection shrinks from 25 to 11.5
  configurations; 0.0001 is practically equal to 0 with 14.5 configurations.
- From 0.0005 up the mean falls; at 0.002 it is 0.45 points below 0.
- In two runs (t73 seed 37, t50 seed 37) the threshold-0 run stopped with 11 and 4 configurations, so all thresholds
  up to 0.0005 give the same set.

**Decision (user, 2026-12-13):** threshold 0.0002 for stage 1 (`rounds.threshold_chosen` in the config). Threshold 0
is rejected because it selects too many configurations. The July/August/September windows were used only in this
study; production keeps the agreed calendar (3 validation months right before the holdout). Only the method (rounds,
top_k 8, no per-generator limit) and the value 0.0002 carry over; there is no referee in the pipeline.

## Part 3 - one clean October check of threshold 0.0002

October was not used to choose the threshold; this is its single check.

| run | cfg/cols | 0.0002: Oct | current: Oct | 0.0002 - current | threshold 0: Oct | 0.0002 - threshold 0 |
|---|---|---|---|---|---|---|
| t72 seed 37 | 13/178 | 5.919 | 5.325 | +0.593 | 6.073 | -0.154 |
| t72 seed 38 | 16/290 | 5.997 | 5.098 | +0.899 | 6.101 | -0.104 |
| t73 seed 37 | 11/145 | 5.539 | 6.194 | -0.656 | 5.539 | 0.000 |
| t73 seed 38 | 17/216 | 6.100 | 5.721 | +0.379 | 6.539 | -0.439 |
| t50 seed 37 | 4/60 | 3.449 | 3.777 | -0.328 | 3.449 | 0.000 |
| t50 seed 38 | 8/94 | 3.542 | 3.825 | -0.284 | 3.873 | -0.331 |
| **mean** | 11.5/164 | **5.091** | **4.990** | **+0.101** | **5.262** | **-0.171** |

- Against the current selector: +0.10 points on average, higher in 3 of 6 runs (both t72 runs and t73 seed 38),
  lower in 3; with about 1.3x as many configurations (11.5 vs 9). This is within the seed noise: October does not
  show that 0.0002 beats the current selector, nor that it loses to it.
- Against threshold 0: 0.17 points lower on average (never higher; equal in the two runs where both give the same
  set), with less than half the configurations (11.5 vs 25).
- t50 (lower-ranked trial) is the weak case for rounds at any threshold: both seeds below the current selector.
