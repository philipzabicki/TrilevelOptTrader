# Selector bake-off, test 1: synthetic controls (2026-12-13)

Plan: [docs/feature_selector_bakeoff_plan.md](../../docs/feature_selector_bakeoff_plan.md). Code:
`featgen/selbake_synth.py`. Config: `configs/feature_selector_bakeoff_v1.json` (`test1_synthetic`). Run in the cloud
container (4 cores), seed 37, regimes iid and persistent (AR(1) 0.98); seed 38 was dropped by the user to save
time. 7 x 24 576 rows (one long block, then three validation blocks), sample 24 576 / 4 096 per fold in 128-minute
sequences, X = 25 columns. Raw lines: `data/results/featgen/selector_bakeoff/test1/` (not in git); summary:
[test1_summary.json](test1_summary.json).

Capacities: c0 = v5 (8 trees, depth 3, min 2000); c1 = 32 / 4 / 500; c2 = 64 / 4 / 500; c3 = 64 / 5 / 200;
c4 = c1 + reference 400 rounds depth 6; c5 = c3 + the same reference. Each case: v5 score; accepted by the v5 rule
(score > 0) and by the noise gate (also above the 95th percentile of 16 day-permuted copies).

## Scores (iid / persistent)

| case (expected) | c0 | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|---|
| noise (reject) | -0.0000 / -0.0005 | -0.0000 / -0.0008 | -0.0001 / -0.0013 | -0.0001 / -0.0019 | -0.0002 / -0.0002 | -0.0004 / -0.0006 |
| copy, rescale (reject) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| func_x (reject) | **+0.0001 / +0.0004** | **+0.0019 / +0.0014** | **+0.0019 / +0.0016** | **+0.0018 / +0.0012** | **+0.0015 / +0.0013** | **+0.0017 / +0.0012** |
| redundant_joint (reject) | **+0.0018 / +0.0021** | **+0.0020 / +0.0021** | **+0.0023 / +0.0024** | **+0.0020 / +0.0024** | **+0.0016 / +0.0019** | **+0.0023 / +0.0024** |
| pair_single (reject) | 0 / -0.0011 | -0.0001 / -0.0008 | -0.0002 / -0.0015 | -0.0000 / -0.0026 | -0.0001 / -0.0005 | -0.0001 / -0.0003 |
| t_off, dependence disappears (reject) | **+0.0248 / +0.0209** | -0.0405 / -0.0239 | -0.0635 / -0.0357 | -0.0655 / -0.0384 | -0.0220 / **+0.0224** | -0.0423 / **+0.0204** |
| t_flip (reject) | -0.0748 / -0.0746 | -0.2468 / -0.2424 | -0.3027 / -0.2875 | -0.3088 / -0.2955 | -0.2174 / -0.1400 | -0.2719 / -0.1730 |
| weak_4, weakest signal (accept) | 0.0039 / 0.0037 | 0.0045 / 0.0054 | 0.0048 / 0.0062 | 0.0049 / 0.0056 | 0.0049 / 0.0030 | 0.0049 / 0.0036 |
| signal (accept) | 0.0743 / 0.0676 | 0.0997 / 0.0974 | 0.1032 / 0.1037 | 0.1038 / 0.1067 | 0.0994 / 0.0753 | 0.1031 / 0.0846 |
| xor (accept) | 0.1769 / 0.1715 | 0.2804 / 0.2887 | 0.3155 / 0.3162 | 0.3100 / 0.3252 | 0.2496 / 0.2419 | 0.2993 / 0.2790 |
| mean seconds per evaluation | 0.13 | 0.56 | 1.09 | 1.34 | 0.60 | 1.39 |

Bold = wrongly accepted. Every positive case (signal, weak 0.25-4, width, NaN patterns, xor, pair, t_const) is
accepted by every capacity, with and without the gate.

## Findings

1. **The noise gate changed no decision** in either regime: pure noise, copies and the lone half of a pair are
   already rejected by the v5 rule (score > 0 with the time-shift penalty).
2. **Every capacity accepts columns that are only a function of the current X** (func_x, redundant_joint) with
   gains 0.001-0.0024, the same size as the 69 columns of the t77 second pass (0.0003-0.0036). Neither the gate nor
   a stronger reference removes this. The weakest true signal scores 0.0037-0.0062, so the two overlap little but
   are close.
3. **A stronger correction rejects a dependence that disappears** (t_off): v5 accepts it (+0.02), c1-c3 reject it in
   both regimes. With the stronger reference (c4, c5) it is accepted again in the persistent regime.
4. A stronger correction separates better: true signals gain 30-80 % more score, re-representations do not grow.
   c1 gives most of that gain at the lowest cost (about 4x the v5 evaluation time here); c2 / c3 add a little at
   2-2.5x the cost of c1.
5. The stronger reference (c4, c5) is not better than the same correction without it and costs a long F0 fit
   (about 2 min per stage here).
6. **pool_shadow** (joint GBDT 300 x depth 6, 3 shadows, 4 of 5 repeats): rejects noise, copies and t_flip, but
   keeps func_x, redundant_joint and t_off; in the joint pool it keeps several redundant versions of the same
   signal (signal, weak_0.25, weak_4, NaN variants) and both re-representations. About 30 s per single-case pool.

Times are from 4 shared cloud cores and only compare capacities with each other.
