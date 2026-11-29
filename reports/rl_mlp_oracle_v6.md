# rl_mlp_oracle_v6 — MLP HPO with July early stopping, adaptive clipping and monthly replays

Configuration `configs/rl_mlp_oracle_v6.json` (committed before the first trial), code `src/trilevel_v1/rl/mlp_oracle6.py`, branch `study/mlp-oracle-v6` (from v5 `ddc77c4`). Artefacts: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp6\data\rl\runs\mlp_oracle_v6` (optuna.db, ledger.json, runs/<cfg_id>/s<seed>/...).

**August, September and October 2026 are the period of economic selection**: every trial is replayed on them and the score steers the following TPE proposals, so the leader's numbers are not an out-of-sample result.

**Labels.** The t68 path and labels are the existing ones, computed on the whole development up to 2026-08-01. Training targets before 2026-07-01 can therefore depend on July prices (the Oracle saw the whole development); the July validation CE is not free of that dependence.

## Protocol

- Trials 0-2: v5 trials 0, 80, 96 (v5 ranks 1-3, parameters checked against the v5 ledger), each with clip_mode = adaptive, clip_tail = 0.01, enqueued; 3-27 RandomSampler; 28-102 TPESampler(n_startup_trials=0). Only hyperparameters come from v5.
- Training: targets t + 1 before 2026-07-01, scaler and 50/50 loss weights from those rows only; seeds 37, 38, 39 from random initialisation; AdamW, batch 256, float32; warm-up over the first 5 % of the first epoch, then constant LR; <= 15 epochs, July soft CE 50/50 after each epoch, strict improvement, patience 3, ties -> earlier; only the best checkpoint is replayed.
- Clipping: off (no clipping) or adaptive (from update 257 the 1 - tail quantile of <= 1024 previous raw norms; tail log-uniform in [0.005, 0.05]).
- Replays: per seed in order, months Aug / Sep / Oct 2026 separately from 10 000 USDC and FLAT, earlier candles as context, v5 execution and closed-position score, no forced close at the month end. The first seed x month without a real close prunes the trial (constraint zero_close_month = +1, PRUNED, no value); remaining months and later seeds are not run.
- Objective (complete trials): 0.5 x mean of the 9 cells + 0.5 x mean of the 3 lowest cells.
- Execution choices fixed in the configuration before the first trial (not stated in the instruction): clip_mode off = no clipping at all; a numerical error would end the trial as FAIL keeping its phase slot (did not occur); epoch e visits windows in the order default_rng([seed, 1, e]).

## Launcher-path checks (before the study)

Real Context, training, replays and driver on a small configuration (1 hidden layers [16 relu], history 2 min, lr 0.001, weight decay 0.0001, clipping adaptive, tail 0.01 (q 0.9900)) in `checks/` with their own Optuna databases; only the executed sides were set by a check hook.

- aggregation example 6 x +300, 3 x -300: mean 100.00, lowest tercile -300.00, objective -100.00 — OK
- prune (seed 37 August executed FLAT): state PRUNED, value None, constraints {'zero_close_month': 1.0}, reports {}; seed 37 Sep/Oct absent True, seeds 38/39 not trained True; resume kept the decision without new work True — OK
- complete (LONG 120 / FLAT 120 min): state COMPLETE, value -1 922.31 = objective of the 9 stored cells; month bounds / feature rows / start equity 10 000 True; reset seen True; best checkpoint (argmin with earliest tie, recomputed CE equal, stop rule) True; clipping thresholds = quantile of previous <= 1024 norms True; seed-37 training identical in both checks True — OK

## Outcome

- trials: 103 — admissible (COMPLETE) 77, rejected (PRUNED, zero-close month) 26, numerical errors (FAIL) 0
- per phase: v5_start complete 2, rejected 1; random complete 23, rejected 2; tpe complete 52, rejected 23
- place of the first rejection (seed, month): s37 2026-08: 18, s38 2026-08: 7, s39 2026-08: 1
- skipped trainings 43 of 309, skipped replays 181 of 927
- trainings run to the end 266; best epoch distribution: 1: 151, 2: 61, 3: 29, 4: 6, 5: 8, 6: 2, 7: 1, 9: 7, 10: 1
- stopped by the 15-epoch limit: 0 of 266 (0.0 %)

FLAT benchmark (0 closes in every month, so inadmissible under the rule; score 0 USDC): 2026-08 score 0.00 closes 0, 2026-09 score 0.00 closes 0, 2026-10 score 0.00 closes 0

## Leader overall

Rule: best objective 0.5 mean(9) + 0.5 mean(3 lowest) among COMPLETE trials (ties -> earlier); no admissible trial -> no winner. Optuna best_trial = 38 (agrees: True).

### Leader overall: trial 38 (tpe), cfg `2f9258e1492fad62`

- architecture: 7 hidden layers [35 silu dropout 0.2930; 118 silu; 241 silu dropout 0.1556; 237 gelu; 553 silu; 120 relu dropout 0.2134; 1004 relu dropout 0.0059], history 112 min, lr 0.00283991, weight decay 8.96619e-06, clipping adaptive, tail 0.0148208 (q 0.9852)
- objective -5 068.40 USDC = 0.5 x mean of 9 (-4 366.98) + 0.5 x mean of the 3 lowest (-5 769.82)

Closed-position score (USDC), seed x month:

| seed | 2026-08 | 2026-09 | 2026-10 | seed mean | best epoch / run | stop |
|---|---|---|---|---|---|---|
| 37 | -3 737.88 | -3 960.12 | -4 645.35 | -4 114.45 | 2 / 5 | patience |
| 38 | -5 020.78 | -4 140.90 | -7 404.14 | -5 521.94 | 3 / 6 | patience |
| 39 | -3 467.93 | -4 884.53 | -2 041.18 | -3 464.55 | 6 / 9 | patience |
| month mean | -4 075.53 | -4 328.52 | -4 696.89 | | | |

| seed | month | closes | openings | fees | funding (closed / open) | realised price closed | PnL mtm (open marked) | max DD (close) | open at end |
|---|---|---|---|---|---|---|---|---|---|
| 37 | 2026-08 | 592 | 593 | 4 134.96 | 3.12 (3.12 / 0.00) | 393.96 | -3 739.39 | -0.3794 | SHORT |
| 37 | 2026-09 | 516 | 517 | 3 677.23 | -1.58 (-2.26 / 0.68) | -280.63 | -3 942.59 | -0.4040 | SHORT |
| 37 | 2026-10 | 677 | 678 | 4 548.91 | 14.59 (14.59 / 0.00) | -111.03 | -4 643.62 | -0.4717 | LONG |
| 38 | 2026-08 | 875 | 876 | 5 662.37 | -3.27 (-2.77 / -0.50) | 644.86 | -5 019.83 | -0.5065 | LONG |
| 38 | 2026-09 | 561 | 562 | 3 797.57 | -3.45 (-4.11 / 0.66) | -339.22 | -4 121.31 | -0.4228 | SHORT |
| 38 | 2026-10 | 1356 | 1357 | 6 505.53 | 5.24 (4.36 / 0.88) | -902.98 | -7 423.54 | -0.7453 | SHORT |
| 39 | 2026-08 | 381 | 382 | 2 773.72 | 20.32 (20.97 / -0.65) | -714.53 | -3 478.47 | -0.3551 | LONG |
| 39 | 2026-09 | 673 | 674 | 4 430.79 | 24.35 (23.91 / 0.45) | -477.64 | -4 851.25 | -0.4923 | SHORT |
| 39 | 2026-10 | 280 | 281 | 2 312.61 | 42.23 (37.52 / 4.71) | 233.91 | -1 728.52 | -0.2240 | SHORT |

Daily-return diagnostics per seed (account value at 00:00 UTC, returns inside each month, jump at the reset skipped, threshold 0; N/A = zero denominator):

| seed | days | mean daily return | Sharpe (daily) | Sortino (daily) | Sharpe x sqrt(365) | Sortino x sqrt(365) |
|---|---|---|---|---|---|---|
| 37 | 92 | -0.0166 | -0.4861 | -0.4642 | -9.2873 | -8.8687 |
| 38 | 92 | -0.0269 | -0.7038 | -0.6017 | -13.4463 | -11.4960 |
| 39 | 92 | -0.0135 | -0.5245 | -0.4824 | -10.0207 | -9.2169 |

The overall leader is also the leader among the new trials (3-102).

Admissible configurations with a positive objective: 0; admissible with every one of the 9 cells > 0: 0.

## Start trials (v5 0, 80, 96 + adaptive clipping 0.01)

| trial | v5 trial | status | objective | first stop | v5 mean score (one epoch, whole Aug-Nov 3 replay) |
|---|---|---|---|---|---|
| 0 | 0 | complete | -7 131.62 | - | -5 734.31 |
| 1 | 80 | rejected | N/A | s38 2026-08 (replays before: s37 2026-08 -2 880.28 / 327 closes, s37 2026-09 -1 874.49 / 239 closes, s37 2026-10 -4 500.18 / 556 closes, s38 2026-08 -84.81 / 0 closes) | -6 989.50 |
| 2 | 96 | complete | -6 305.90 | - | -7 571.90 |

The v5 numbers come from a different protocol (one epoch on the whole development, one replay 2026-08-01..11-03) and are listed only for orientation.

## All trials

| # | phase | status | objective | mean 9 | mean 3 lowest | first stop | clip | best epochs | layers / H |
|---|---|---|---|---|---|---|---|---|---|
| 0 | v5_start | complete | -7 131.62 | -6 317.65 | -7 945.59 | - | 0.0100 | 6/4/2 | 6 / 113 |
| 1 | v5_start | rejected | N/A | N/A | N/A | s38 2026-08 | 0.0100 | 5/7 | 7 / 115 |
| 2 | v5_start | complete | -6 305.90 | -5 575.62 | -7 036.17 | - | 0.0100 | 2/1/1 | 7 / 116 |
| 3 | random | complete | -8 203.14 | -7 721.57 | -8 684.71 | - | off | 1/1/1 | 3 / 21 |
| 4 | random | complete | -8 165.50 | -7 912.97 | -8 418.03 | - | off | 1/1/2 | 2 / 39 |
| 5 | random | complete | -7 864.57 | -7 363.61 | -8 365.52 | - | 0.0143 | 1/1/1 | 3 / 35 |
| 6 | random | complete | -8 718.58 | -8 330.62 | -9 106.54 | - | 0.0090 | 1/1/1 | 1 / 65 |
| 7 | random | complete | -7 811.95 | -7 302.38 | -8 321.53 | - | 0.0266 | 1/1/1 | 6 / 62 |
| 8 | random | rejected | N/A | N/A | N/A | s37 2026-08 | off | 1 | 7 / 15 |
| 9 | random | rejected | N/A | N/A | N/A | s39 2026-08 | off | 2/3/4 | 6 / 3 |
| 10 | random | complete | -9 022.83 | -8 389.56 | -9 656.10 | - | off | 1/1/3 | 1 / 50 |
| 11 | random | complete | -8 760.31 | -8 465.35 | -9 055.27 | - | 0.0270 | 1/3/1 | 1 / 66 |
| 12 | random | complete | -7 457.58 | -6 979.23 | -7 935.93 | - | off | 1/1/2 | 3 / 85 |
| 13 | random | complete | -7 870.01 | -7 411.97 | -8 328.06 | - | 0.0259 | 1/1/1 | 4 / 40 |
| 14 | random | complete | -8 997.44 | -8 472.18 | -9 522.70 | - | off | 1/1/2 | 5 / 51 |
| 15 | random | complete | -8 027.97 | -7 494.06 | -8 561.87 | - | off | 1/1/1 | 6 / 55 |
| 16 | random | complete | -7 494.07 | -6 902.66 | -8 085.48 | - | off | 1/1/3 | 6 / 86 |
| 17 | random | complete | -7 815.55 | -7 219.27 | -8 411.83 | - | 0.0149 | 1/1/1 | 3 / 37 |
| 18 | random | complete | -8 835.32 | -8 348.64 | -9 322.01 | - | off | 1/1/2 | 1 / 14 |
| 19 | random | complete | -8 859.07 | -8 413.28 | -9 304.86 | - | 0.0118 | 1/1/1 | 7 / 4 |
| 20 | random | complete | -8 782.75 | -8 255.32 | -9 310.18 | - | off | 2/3/1 | 1 / 63 |
| 21 | random | complete | -8 088.25 | -7 533.49 | -8 643.00 | - | 0.0267 | 1/1/1 | 3 / 34 |
| 22 | random | complete | -8 570.96 | -8 092.18 | -9 049.75 | - | off | 1/1/1 | 7 / 47 |
| 23 | random | complete | -8 020.63 | -7 632.94 | -8 408.32 | - | off | 1/1/1 | 3 / 77 |
| 24 | random | complete | -6 985.76 | -6 652.64 | -7 318.89 | - | 0.0266 | 1/1/1 | 6 / 111 |
| 25 | random | complete | -9 298.44 | -9 035.64 | -9 561.24 | - | 0.0272 | 1/3/1 | 1 / 29 |
| 26 | random | complete | -7 350.87 | -6 692.95 | -8 008.79 | - | off | 4/1/3 | 4 / 111 |
| 27 | random | complete | -9 155.14 | -8 861.30 | -9 448.99 | - | 0.0367 | 1/1/1 | 3 / 1 |
| 28 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0059 | 9 | 6 / 100 |
| 29 | tpe | complete | -6 986.48 | -6 335.73 | -7 637.23 | - | 0.0061 | 2/1/1 | 7 / 115 |
| 30 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0063 | 3 | 7 / 114 |
| 31 | tpe | complete | -7 534.73 | -6 911.00 | -8 158.46 | - | 0.0075 | 1/1/1 | 6 / 104 |
| 32 | tpe | complete | -6 624.93 | -5 922.81 | -7 327.04 | - | 0.0176 | 1/1/1 | 6 / 110 |
| 33 | tpe | complete | -6 471.30 | -5 852.51 | -7 090.09 | - | 0.0190 | 2/1/1 | 7 / 107 |
| 34 | tpe | rejected | N/A | N/A | N/A | s38 2026-08 | 0.0183 | 1/9 | 7 / 97 |
| 35 | tpe | complete | -7 890.00 | -7 152.28 | -8 627.71 | - | 0.0189 | 2/1/1 | 7 / 92 |
| 36 | tpe | complete | -7 416.66 | -6 605.03 | -8 228.29 | - | 0.0196 | 1/2/2 | 6 / 93 |
| 37 | tpe | complete | -7 178.98 | -6 570.76 | -7 787.20 | - | 0.0485 | 2/2/1 | 7 / 107 |
| 38 | tpe | complete | -5 068.40 | -4 366.98 | -5 769.82 | - | 0.0148 | 2/3/6 | 7 / 112 |
| 39 | tpe | complete | -5 464.24 | -4 998.51 | -5 929.98 | - | 0.0137 | 4/3/3 | 7 / 99 |
| 40 | tpe | complete | -7 372.46 | -6 621.80 | -8 123.11 | - | 0.0133 | 1/1/2 | 7 / 90 |
| 41 | tpe | complete | -6 962.39 | -6 315.68 | -7 609.10 | - | 0.0160 | 1/2/1 | 7 / 112 |
| 42 | tpe | complete | -7 311.17 | -6 900.90 | -7 721.44 | - | 0.0117 | 2/3/2 | 7 / 98 |
| 43 | tpe | rejected | N/A | N/A | N/A | s38 2026-08 | 0.0215 | 2/9 | 6 / 84 |
| 44 | tpe | complete | -7 231.43 | -6 500.18 | -7 962.68 | - | 0.0167 | 2/1/1 | 6 / 111 |
| 45 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0127 | 3 | 7 / 103 |
| 46 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0098 | 9 | 7 / 111 |
| 47 | tpe | complete | -7 373.59 | -6 763.45 | -7 983.73 | - | 0.0081 | 2/2/2 | 6 / 110 |
| 48 | tpe | complete | -7 274.84 | -6 615.41 | -7 934.28 | - | 0.0109 | 1/1/2 | 6 / 111 |
| 49 | tpe | rejected | N/A | N/A | N/A | s38 2026-08 | 0.0215 | 1/3 | 6 / 117 |
| 50 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0137 | 5 | 7 / 72 |
| 51 | tpe | complete | -6 939.46 | -6 332.20 | -7 546.71 | - | 0.0164 | 2/1/2 | 6 / 112 |
| 52 | tpe | complete | -7 672.97 | -6 883.17 | -8 462.77 | - | 0.0153 | 1/1/2 | 7 / 104 |
| 53 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0222 | 5 | 7 / 90 |
| 54 | tpe | rejected | N/A | N/A | N/A | s38 2026-08 | 0.0178 | 3/9 | 7 / 100 |
| 55 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0108 | 9 | 7 / 99 |
| 56 | tpe | complete | -7 076.81 | -6 353.03 | -7 800.60 | - | 0.0147 | 1/1/1 | 6 / 105 |
| 57 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0165 | 3 | 7 / 89 |
| 58 | tpe | complete | -7 354.08 | -6 708.62 | -7 999.54 | - | 0.0092 | 1/1/2 | 6 / 116 |
| 59 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0139 | 9 | 7 / 94 |
| 60 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0122 | 5 | 6 / 112 |
| 61 | tpe | complete | -6 703.17 | -6 162.25 | -7 244.08 | - | 0.0162 | 2/2/3 | 7 / 106 |
| 62 | tpe | complete | -7 695.73 | -7 071.48 | -8 319.97 | - | 0.0204 | 1/3/1 | 7 / 115 |
| 63 | tpe | complete | -5 987.99 | -5 320.70 | -6 655.27 | - | 0.0239 | 1/1/1 | 6 / 117 |
| 64 | tpe | complete | -6 858.62 | -6 030.77 | -7 686.47 | - | 0.0230 | 1/1/2 | 7 / 106 |
| 65 | tpe | complete | -6 675.35 | -5 981.32 | -7 369.38 | - | 0.0306 | 1/2/1 | 7 / 120 |
| 66 | tpe | complete | -7 305.83 | -6 831.88 | -7 779.78 | - | 0.0306 | 1/1/1 | 7 / 116 |
| 67 | tpe | complete | -6 970.56 | -6 277.33 | -7 663.79 | - | 0.0307 | 2/2/1 | 6 / 97 |
| 68 | tpe | complete | -7 651.24 | -7 049.01 | -8 253.47 | - | 0.0373 | 1/1/2 | 6 / 112 |
| 69 | tpe | complete | -6 829.19 | -6 148.61 | -7 509.78 | - | 0.0251 | 1/4/4 | 7 / 117 |
| 70 | tpe | complete | -6 839.97 | -6 174.43 | -7 505.52 | - | 0.0319 | 2/3/2 | 6 / 115 |
| 71 | tpe | complete | -7 206.10 | -6 565.31 | -7 846.90 | - | 0.0176 | 1/1/1 | 7 / 106 |
| 72 | tpe | complete | -6 887.08 | -6 373.22 | -7 400.94 | - | 0.0051 | 2/1/2 | 7 / 97 |
| 73 | tpe | rejected | N/A | N/A | N/A | s38 2026-08 | 0.0240 | 1/10 | 7 / 114 |
| 74 | tpe | complete | -6 361.06 | -5 753.47 | -6 968.66 | - | 0.0198 | 2/1/3 | 7 / 108 |
| 75 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0201 | 5 | 7 / 103 |
| 76 | tpe | complete | -7 036.01 | -6 464.44 | -7 607.58 | - | 0.0278 | 1/2/1 | 6 / 118 |
| 77 | tpe | complete | -7 090.40 | -6 535.62 | -7 645.18 | - | 0.0187 | 1/1/1 | 6 / 107 |
| 78 | tpe | complete | -6 696.63 | -6 189.87 | -7 203.39 | - | 0.0362 | 1/2/3 | 7 / 117 |
| 79 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0150 | 3 | 7 / 118 |
| 80 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0283 | 3 | 7 / 104 |
| 81 | tpe | complete | -7 025.34 | -6 308.39 | -7 742.29 | - | 0.0337 | 2/1/1 | 7 / 117 |
| 82 | tpe | complete | -7 037.11 | -6 218.76 | -7 855.45 | - | 0.0407 | 1/2/3 | 7 / 120 |
| 83 | tpe | complete | -7 010.14 | -6 193.11 | -7 827.17 | - | 0.0425 | 1/1/2 | 7 / 120 |
| 84 | tpe | complete | -6 710.67 | -6 083.50 | -7 337.85 | - | 0.0363 | 2/2/2 | 7 / 120 |
| 85 | tpe | complete | -6 556.30 | -5 646.44 | -7 466.15 | - | 0.0207 | 2/1/1 | 7 / 108 |
| 86 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0237 | 3 | 7 / 105 |
| 87 | tpe | rejected | N/A | N/A | N/A | s38 2026-08 | 0.0214 | 2/3 | 7 / 100 |
| 88 | tpe | complete | -5 533.61 | -5 009.36 | -6 057.86 | - | 0.0080 | 1/1/1 | 7 / 115 |
| 89 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0088 | 5 | 7 / 109 |
| 90 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0070 | 3 | 7 / 92 |
| 91 | tpe | complete | -7 113.67 | -6 439.68 | -7 787.65 | - | 0.0078 | 1/5/2 | 7 / 108 |
| 92 | tpe | complete | -5 257.60 | -4 808.93 | -5 706.27 | - | 0.0174 | 1/2/3 | 7 / 113 |
| 93 | tpe | complete | -6 286.68 | -5 941.23 | -6 632.13 | - | 0.0177 | 1/1/2 | 7 / 109 |
| 94 | tpe | complete | -6 479.19 | -5 369.89 | -7 588.48 | - | 0.0191 | 2/1/1 | 7 / 96 |
| 95 | tpe | complete | -7 252.37 | -6 401.85 | -8 102.88 | - | 0.0191 | 2/1/2 | 7 / 91 |
| 96 | tpe | complete | -7 216.49 | -6 498.10 | -7 934.88 | - | 0.0170 | 1/1/2 | 7 / 110 |
| 97 | tpe | complete | -5 877.17 | -5 205.84 | -6 548.50 | - | 0.0153 | 2/1/1 | 7 / 98 |
| 98 | tpe | complete | -5 857.58 | -5 053.54 | -6 661.63 | - | 0.0128 | 1/1/1 | 7 / 114 |
| 99 | tpe | complete | -6 626.32 | -6 196.13 | -7 056.51 | - | 0.0130 | 1/1/1 | 7 / 107 |
| 100 | tpe | complete | -6 984.17 | -6 180.74 | -7 787.59 | - | 0.0115 | 1/1/3 | 7 / 101 |
| 101 | tpe | complete | -7 421.17 | -6 873.63 | -7 968.70 | - | 0.0154 | 1/1/2 | 7 / 109 |
| 102 | tpe | rejected | N/A | N/A | N/A | s37 2026-08 | 0.0142 | 5 | 7 / 118 |

## Data

Training rows 627191 (near 2211, far 624980), July validation rows 44640 (near 143, far 44497); month decision rows 2026-08 44639, 2026-09 43199, 2026-10 44639; features `1147e674ac7dd3ba` (354 columns).
