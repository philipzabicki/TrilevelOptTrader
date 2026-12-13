# Meta-study v6: wall-time measurement (2026-12-13)

Read-only measurement from existing result files on the laptop (20 logical CPUs, RTX 4060 Laptop 8 GB).
Nothing was trained, solved or started. Plan: `docs/meta6_plan.md` (8547de5).

Sources (all under `.worktrees/rl-hyperliquid-env/data/results/trilevel/` unless noted):

- v5: `trilevel_meta_v5/trials.json`, `start-20261208b.stdout.log` (prefetch run, 5 trials prepared in parallel),
  `resume-20261208T1000.stdout.log` (sequential run), `prefetch_logs/t01..t27.log`.
- PnL rescoring: `meta5_pnl_v2/logs/t*.log` (77 trials with 3 folds), `meta5_pnl_v2/logs/run.log`.
- Seed runs: `meta5_sqn_seeds_v1/run.log` (17 complete runs: t70, t09, t57, t20, t55 x seeds 38-41).
- Rounds selector: `data/results/featgen/selector_bakeoff/test3/{t72,t73,t50}/{rounds,baseline}/{s37,s38}/` (main checkout).

Times are seconds unless stated. "p10/p90" = 10th/90th percentile.

## 1. Meta-study v5

The ledger has **80 COMPLETE trials** (not 100) and t80 PENDING: the run stopped at its time limit.
8 seed, 20 Latin-hypercube, 52 TPE trials. 2 trials ended with refused labels (Y = -1).

| Part | n | median | p10 | p90 | max |
|---|---|---|---|---|---|
| Oracle exact path, reported solve time | 69 | 2 | 1 | 1169 | 4298 |
| Labels (joint forward-backward) | 67 | 2 | 0 | 9 | 14 |
| v5 feature selection, sequential runs | 51 | 273 | 240 | 312 | 453 |
| v5 feature selection, 5 in parallel (prefetch) | 27 | 411 | 363 | 462 | 521 |
| Student CE fit, 3 folds (reported) | 78 | 42 | 24 | 150 | 178 |
| Student wall incl. loading, 3 folds | 78 | 66 | 46 | 168 | 197 |
| Sequential trial wall (Oracle start -> Y) | 25 | 393 | 291 | 2705 | 3835 |

Oracle path: the median is tiny because most (K, h) paths were already in the reference cache. A fresh solve is
expensive and grows with K (small h_min): 19 of 69 took > 60 s, 11 took > 10 min; mean 346 s. Slowest: t52
(K 40 908, h 4) 4298 s, t74 3393 s, t75 2690 s, t70 2243 s, t62 1983 s. All 14 threads in a separate process.

Elapsed: run 1 (prefetch of 5) 01:05 -> 07:52, 54 trials, **7.5 min per trial**; run 2 (sequential) 10:37 -> 17:20,
26 trials, **15.5 min per trial** (TPE had moved to small h_min, i.e. fresh long Oracle solves).
Together 80 trials in 13.5 active hours = **10.1 min per trial**. Running selections 5 at once made each one 1.5x
slower (273 -> 411 s), i.e. about 3.3x more selections per hour.

## 2. SQN rescoring cost per trial and seed

`meta5_pnl_v2` (existing selection reused; Student retrained with all checkpoints kept, then hlsim replay of all
(checkpoint, theta) pairs on the ES weeks and the validation month, 3 folds):

| Part (3 folds summed) | n | median | p10 | p90 | max |
|---|---|---|---|---|---|
| Student training | 77 | 123 | 63 | 347 | 517 |
| hlsim replay ES + validation | 77 | 97 | 83 | 121 | 141 |
| Whole trial (log file span, incl. loading) | 79 | 254 | | | |

About 3 trials ran at once (sum of trial spans / elapsed = 2.9); 79 trials in 130 min = **1.6 min per trial** of
throughput, close to linear scaling.

`meta5_sqn_seeds_v1` (one full seed run = labels + v5 selection + Student CE fit + PnL stage, sequential):

| Part | n | median | p10 | p90 | max |
|---|---|---|---|---|---|
| Whole seed run | 17 | 643 | 473 | 851 | 904 |
| Labels | 17 | 8 | 0 | 10 | 14 |
| v5 selection | 17 | 288 | 264 | 331 | 400 |
| Student CE fit, 3 folds | 17 | 121 | 18 | 198 | 224 |
| PnL stage (retrain + replay + loading) | 17 | 262 | 132 | 327 | 366 |
| of which retraining | 17 | 152 | 39 | 188 | 234 |
| of which replay ES + validation | 17 | 81 | 67 | 88 | 100 |

Replayed pairs per fold: median 108 (36-135). These seed runs train the Student twice (CE fit, then again in the
PnL stage); a v6 trial needs one training with the checkpoints kept, so the CE fit is not counted below.
The Oracle path was cached in the seed runs (no solve).

## 3. Rounds selector at threshold 0.0002

Stop round = first round whose best score <= 0.0002 (its configuration is not accepted).
Time = phase 1 + rounds up to and including the stop round. Session overhead beyond phase 1 + rounds is
18-90 s (median about 48 s), not included in the column "at 0.0002".

| Trial | Seed | Phase 1 | Rounds to stop | Stop round | At 0.0002 | Full run at 0 | v5 baseline |
|---|---|---|---|---|---|---|---|
| t72 | 37 | 170 | 278 | 14 | 448 | 835 | 310 |
| t72 | 38 | 206 | 463 | 17 | 669 | 1478 | 274 |
| t73 | 37 | 205 | 270 | 12 | 475 | 510 | 294 |
| t73 | 38 | 220 | 402 | 18 | 622 | 1035 | 309 |
| t50 | 37 | 185 | 98 | 5 | 284 | 301 | 268 |
| t50 | 38 | 192 | 184 | 9 | 376 | 831 | 249 |

Median at 0.0002: **462 s** (+ about 45 s overhead = **about 505 s, 8.4 min**), range 284-669 s.
v5 baseline on the same inputs: median 284 s. The rounds selector at 0.0002 costs about **1.8x** the v5 selection
(at threshold 0: median 833 s, 2.9x). Only 6 runs: a rough figure.

## 4. Estimate for one v6 trial

v6 trial = Oracle path + labels + 2 x (rounds selection + Student 3 folds + SQN replay).

Per seed, one process alone: selection 505 + Student training and replay with loading 254 (`meta5_pnl_v2` median)
= **about 760 s (12.7 min)**. For the stronger trials (t70, t57, t55 seed runs) the Student trains longer
(retraining median 152 s, up to 234 s).

| Scenario | Per trial | Hours per 10 trials |
|---|---|---|
| Fully sequential, Oracle cached | 2 x 760 + 5 = about 25.4 min | 4.2 |
| Fully sequential, mean Oracle cost of v5 (346 s) | about 31 min | 5.2 |
| Parallel as in v5/pnl_v2, Oracle cached | about 8.3 min | 1.4 |
| Parallel as in v5/pnl_v2, mean Oracle cost | about 14 min | **2.4** |

Parallel figures: selection throughput taken from the v5 prefetch (5 at once, each 1.5x slower:
505 x 1.5 / 5 = about 152 s per selection), Student + replay throughput from `meta5_pnl_v2` (about 98 s per
trial-seed at about 3 at once), Oracle counted as not overlapping (14 of 20 threads). The two seeds of one trial are
independent after the labels, so their selections can run at the same time. This combines throughputs measured
under different loads, so treat it as an approximation (+-30 %).

What overlaps and what limits:

- **CPU is the bottleneck, not the GPU.** Selection is about two thirds of a sequential seed run; hlsim replay is
  CPU (Rust). GPU work per trial is 2 x about 120-150 s of Student training, about 4-5 min, which is below the
  CPU time per trial even in the parallel scenario. Three Student trainings shared the GPU without visible slowdown
  in `meta5_pnl_v2`.
- **Oracle tail.** A fresh exact path for small h_min (K > 10 000) took 17-72 min in v5. If TPE again goes to
  that region (the v5 leaders t52, t70 sit there), 10 trials can cost several hours more than the mean figure.
  Paths already solved in v5 are in the reference cache (`trilevel_meta_v5/references`), so seed trials taken from
  v5 need no solve.
- Labels are negligible (median 2 s, max 14 s).

## 5. Final check: top 5 x 5 seeds

Oracle paths and labels are already there, so one seed run = about 760 s alone, about 250 s of throughput in
parallel.

| Variant | Seed runs | Sequential | Parallel |
|---|---|---|---|
| 5 new seeds per trial | 25 | 5.3 h | 1.7 h |
| reuse the 2 search seeds, 3 new | 15 | 3.2 h | 1.0 h |

Whether the 2 search seeds count toward the 5 is not decided (open for the user).

## Method notes

- Parser scripts were run from the session scratchpad over the files above; v5 start log is UTF-16.
- `meta5_sqn_seeds_v1/run.log` mixes UTC timestamps (with date) and local CET (time only); converted to UTC.
- `meta5_pnl_v2` concurrency estimated from log file creation/modification times (`--parallel` value not logged).

## 6. Where the selection time goes (speed-up analysis, 2026-12-14)

From the per-evaluation records of the 6 rounds runs (`studies/*.json`: `gen_s`, `fold_seconds`):

| Generator | Phase-1 wall (6 runs) | Evaluations | Generation CPU s | Fit CPU s | Generation s per evaluation |
|---|---|---|---|---|---|
| RP | 337 | 126 | 1431 | 41 | 11.4 |
| VP | 85 | 234 | 297 | 142 | 1.27 |
| ADX | 130 | 456 | 372 | 67 | 0.82 |
| MACD | 123 | 726 | 294 | 83 | 0.40 |
| BB | 121 | 870 | 281 | 98 | 0.32 |
| STOCH | 131 | 936 | 292 | 104 | 0.31 |
| CHAIKIN | 92 | 858 | 215 | 104 | 0.25 |
| KC | 91 | 876 | 209 | 101 | 0.24 |
| MA | 65 | 1062 | 106 | 127 | 0.10 |
| Total | 1177 | 6144 | 3496 | 867 | |

- Generating the columns is 80 % of the CPU time; the correction fit is 20 %. The generators are already Numba
  nopython/nogil kernels (`featgen/profiles.py`, `indicators.py`); porting them to Rust would not
  change the compiler backend (LLVM in both cases), so no large gain is expected from that alone.
- Phase 1 keeps only about 3.7 cores busy on average (CPU s / wall s) with 12 workers: the 9 generator studies run
  one after another and each TPE batch waits for its slowest configuration (RP takes about 11 s).
- **Rounds regenerate every pool configuration in every round** (`PermEvaluator._gen` -> `gen3.make(...).run`
  on the full range). A pool of 8 per generator costs about 8 x 15.1 = 121 CPU s of generation per round; at the
  0.0002 stop (5-18 rounds) that is about 600-2200 CPU s per selection, more than the whole of phase 1
  (about 730 CPU s). The generated columns of a configuration do not depend on the round. Only the train and
  validation rows of the 3 folds are read (`metric5.Stage.evaluate_fold`: `Z[tr]`, `Z[a:b]`) and the bin edges
  come from `Z[tr]`. Keeping those rows (or the uint8 codes) once per pool configuration would leave each
  round with the F0 refit and the small correction fits. This still has to be confirmed bit for bit (same rows
  and edges in every round).

Candidate speed-ups (not implemented; estimates only, each to be benchmarked):

1. Cache the pool configurations' fold rows/codes across rounds: removes most of the rounds CPU
   (selection CPU roughly 2500 -> 900 s, wall at 0.0002 about 8.4 -> 4-5 min).
2. Run the 9 phase-1 studies at the same time (independent, each seeded by its own identity): phase-1 wall about
   190 s -> about 60-70 s (RP is the critical path).
3. Pipeline per trial: the 2 seeds' selections in parallel, the next trial's Oracle/labels/selection in advance
   (as the v5 prefetch), the Student on the GPU one at a time, replay alongside.
4. Oracle exact path for small h_min (mean 346 s, up to 72 min with 14 threads) becomes the largest remaining
   cost after 1-3; it needs its own profile before any decision about a Rust port.
