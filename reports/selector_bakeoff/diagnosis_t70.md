# Does the selector score predict what helps the referee? (t70, 2026-12-13)

`python -m trilevel_v1.featgen.selbake_real --trial t70 --diagnose MACD STOCH MA --n 30` (commit bad4cc9), laptop,
24 min 48 s. For each generator 30 configurations spread evenly over the score ranking of the test-3 baseline study
(seed 37). For each configuration: the v5 score against BASE25 alone on the selection range (`score_base25`), its
original study score (against the BASE+ of that step of the greedy pass, `study_score`), and the referee gain of
BASE25 + that configuration on October 2026 (LightGBM, all rows). Raw lines: laptop
`data/results/featgen/selector_bakeoff/diagnose/t70/*.jsonl`.

| generator (position in the pass) | Spearman score_base25 vs referee | s0_base25 vs referee | study_score vs referee |
|---|---|---|---|
| MACD (4th) | 0.85 | 0.88 | 0.47 |
| STOCH (8th) | 0.66 | 0.68 | 0.28 |
| MA (9th) | 0.77 | 0.77 | 0.18 |

Findings:
1. In the same context (BASE25) the v5 score ranks configurations well against the independent referee
   (0.66-0.88): the metric itself is not the main problem.
2. A single configuration alone gives the referee up to 3-4 % (MACD 4.1 %, STOCH 3.7 %, MA 3.8 %), while the whole
   selection of 9 generators gives 5.1-5.9 % on t70: the generators carry largely the same information.
3. Inside the greedy pass the study scores are small (mostly below 0.005) and of the same size as the time-shift
   penalty (often 0.001-0.004): late in the pass the remaining incremental signal is close to the noise level of
   the proxy on its 25k-row sample. The low study_score correlations are not a clean test of that, because the
   referee here measures stand-alone value (vs BASE25), not the increment over the step's BASE+.

Open check: the same comparison with the referee in the step's own context (BASE+ of that step vs BASE+ + the
configuration), which tests the incremental judgement directly.
