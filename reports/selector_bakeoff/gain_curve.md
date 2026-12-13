# Referee gain vs number of accepted generators (2026-12-13, 17:29-18:04)

`selbake_real --curve` (commit d6432d0), laptop, 34 min. Baseline (v5) passes of test 3 (selection before
2026-10-01); referee on October 2026 for BASE25 + the first k accepted configurations in pass order. Relative CE
drop against BASE25 alone, in %; study score of the added configuration in brackets (x1000).

| k (added) | t70 s37 | t70 s38 | t77 s37 | t77 s38 | t47 s37 | t47 s38 |
|---|---|---|---|---|---|---|
| 1 RP | 0.00 (1.0) | 0.10 (2.2) | 4.59 (4.2) | -0.14 (5.6) | 3.12 (7.3) | 3.66 (13.0) |
| 2 VP | 4.46 (15.7) | 3.49 (20.7) | 5.46 (6.9) | 5.73 (22.1) | 4.37 (7.9) | 5.47 (9.6) |
| 3 ADX | 4.94 (5.5) | 3.75 (7.6) | 5.39 (5.2) | 5.92 (6.5) | 5.17 (3.4) | 5.41 (5.9) |
| 4 MACD | 5.34 (8.2) | 4.50 (6.5) | 6.56 (4.3) | 6.56 (7.5) | 6.06 (5.1) | 6.25 (12.3) |
| 5 CHAIKIN | 5.23 (1.1) | 4.21 (3.9) | 6.61 (3.0) | 6.37 (2.8) | 5.80 (5.0) | 6.57 (5.3) |
| 6 KC | 5.81 (6.0) | 5.03 (2.9) | 6.57 (2.7) | 6.64 (3.4) | 5.80 (8.0) | 6.41 (3.5) |
| 7 BB | 5.98 (2.3) | 5.15 (2.1) | 6.68 (1.0) | 6.83 (3.9) | 6.47 (2.6) | 6.16 (0.9) |
| 8 STOCH | 6.14 (1.5) | 5.04 (2.2) | 6.94 (5.7) | 7.16 (2.6) | 6.02 (8.9) | 6.92 (4.5) |
| 9 MA | 5.87 (0.7) | 5.09 (1.2) | 6.63 (0.2) | 6.83 (1.8) | 6.26 (1.9) | 6.31 (2.6) |

Means over the 6 runs: after 4 generators 5.88 %, after 8 6.37 %, after all 9 6.17 %; the best prefix of each run
averages 6.46 %.

Findings:
1. Most of the gain comes from the first 2-4 accepted generators; steps 5-8 add about 0.5 points together, with
   step-to-step noise of about +-0.3 points.
2. The last generator (MA, the lowest study scores, 0.2-2.6 x 1e-3) lowers the referee in 4 of 6 runs (mean -0.20
   points).
3. Steps whose study score is below 0.002 change the referee by -0.11 points on average (9 steps: 4 up, 5 down);
   larger scores are mostly positive. This suggests an acceptance threshold of about 0.002 instead of 0, but the
   value is read off these 6 runs and must be checked on other trials before use.
4. The first generator in the order matters a lot and is unstable: RP alone gives 0-4.6 % depending on trial and
   sample seed.
