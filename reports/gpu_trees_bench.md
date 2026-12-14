# GPU trees benchmark for the stage-1 rounds selector (2026-12-14)

**Conclusion: the prototype is not adopted.** On real data the GPU rounds (float32) are about 4x slower than the CPU
rounds and change the selection decisions.

## Setup

- Code: `cd71d87` (`featgen/gbdt_gpu.py`, `stage_gpu.py`, `rounds_gpu.py`, `extopt/meta6_gpu_bench.py`).
- Laptop: NVIDIA GeForce RTX 4060 Laptop GPU (driver 621.47), torch 2.14.1+cu130. Nothing else heavy was running.
- Command: `python -m trilevel_v1.extopt.meta6_gpu_bench --trial t57 --seed 37 --engine {cpu,gpu} --workers 12`
  with 12 threads for NUMBA, OMP and POLARS, and OPENBLAS_NUM_THREADS=1. Output was written to `data/scratch/gpu_bench/`.
- Checks run first:
  - `tests/test_stage_gpu.py` and `tests/test_rounds6.py`: 8 passed.
  - On synthetic data, the CUDA float32 scores match `metric5.Stage` to 1.7e-8; in float64 they match to 7e-16.
- Planned: 3 trials x 2 seeds x 2 engines, plus a run with two seed runs at once. This was stopped after the first
  pair (t57, seed 37) because that result was decisive. The t57 seed 38 CPU run was interrupted during phase 1 and
  has no result. The run with two seeds at once was not done.

## Results (t57, seed 37)

| engine | wall s | stage0 s | phase 1 s | pool codes s | rounds s | rounds | accepted | same as stored v6 |
|---|---|---|---|---|---|---|---|---|
| cpu (rounds6) | 207.6 | 1.3 | 95.3 | 13.9 | 58.0 | 15 | 14 | 14/14, identical, score diff 0.0 |
| gpu float32 (rounds_gpu) | 378.2 | 1.5 | 97.7 | 14.2 | 230.6 | 14 | 13 | 7/13 overlap; best differs from round 3 |

On the GPU, the card ran at about 54% average utilisation (nvidia-smi every 5 s). Memory peaked at 4.2 GB on the
card, of which torch allocated at most 1.0 GB.

Phase 1 and the pool codes run on the CPU in both engines. Only the rounds moved to the GPU.

## Per round

In the table, "round s" is the wall time of one round, and "F0 s" and "score s" are the two parts of a GPU round.
A score difference is shown only while both runs have accepted the same columns.

| round | cpu round s | gpu round s | gpu F0 s | gpu score s | candidates | cpu best | gpu best | max score diff |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.8 | 11.6 | 2.5 | 9.0 | 72 | MA 0.01388 | MA 0.01390 | 5.8e-5 |
| 2 | 1.7 | 11.1 | 2.1 | 8.8 | 71 | RP 0.01169 | RP 0.01156 | 2.4e-4 |
| 3 | 2.6 | 13.2 | 2.6 | 10.4 | 70 | RP 0.00298 | MACD 0.00363 | 5.9e-3 |
| 4 | 3.4 | 12.9 | 2.4 | 10.3 | 69 | CHAIKIN 0.00339 | VP 0.00827 | – |
| 5 | 3.6 | 15.3 | 3.0 | 12.1 | 68 | VP 0.00270 | ADX 0.00533 | – |
| 6–10 | 3.9–4.2 | 15.3–18.2 | 3.2–4.0 | 11.7–13.9 | 67–63 | | | – |
| 11–14 | 4.3–5.0 | 20.7–22.2 | 5.0–5.3 | 14.8–16.3 | 62–59 | | | – |
| 15 | 5.5 | – | – | – | 58 | MACD 0.00014 (stop) | – | – |

In round 3 both runs had accepted the same columns, yet the float32 score differences (up to 0.006) were larger
than the best score itself (0.003). The differences grow with the size of the context: 6e-5, then 2.4e-4, then 6e-3.

On the real data, the float32 GPU trees therefore do not give the scores and decisions of the CPU trees. The CPU
trees with the existing cache are already only about 2–5 s per round. The phases that cost the most (phase 1 about
95 s, pool codes about 14 s) are not on the GPU.

Raw `bench.json` files: `reports/gpu_trees_bench.json`.

## v2 / v3 (2026-12-14 evening): same work as the CPU, measured on the laptop

v1 above refitted every candidate in full on [X, Z]. v2 (868a202, 2c48f5e) and v3 (89e5b4a) implement the exact fast
path of `gbdt5.candidate_fit` (z_wins on the control trees; full fits only where Z wins), pool codes resident on the
GPU; v3 scores all candidates' Z columns as one column set with the 3 folds batched (launches 322k -> 46k per round).

t57 seed 37, each run alone (CPU reference: total 207.6 s, rounds 58.0 s, 15 rounds, 14 accepted):

| Variant | Total s | Rounds s | Round median s (F0 / score) | Accepted | Same as stored v6 |
|---|---|---|---|---|---|
| GPU v3 float64, F0 CPU | 447.6 | 292.7 | 19.6 (2.5 / 17.5) | 14 | yes (max score diff 7.4e-5) |
| GPU v3 float32, F0 CPU | 308.3 | 158.3 | 10.8 (2.4 / 8.3) | 14 | yes (max score diff 7.2e-4) |
| GPU v3 float32, F0 GPU | 330.7 | 189.0 | 10.6 (3.6 / 7.2) | 17 | no (9 of 17 shared, from round 3) |

Profile of round 1 (float32, F0 CPU): GPU busy 8.8 s of 9.3 s; scatter_add histograms 35 %, copies of expanded
tensors 26 %, elementwise gain arithmetic 35 %. Launch overhead is gone; the GPU work itself is the cost.

Conclusion: not adopted. The CPU round (1.7-5.5 s) is mostly the F0 refit (0.8-3.7 s, Numba); candidate scoring
on the CPU stops at the first winning node per candidate, so it is only about 1-2 s per round. Even a dedicated
CUDA histogram kernel could save at most about 15-30 s per selection run alone, and an F0 fitted in float32 changes
the selection. The GPU code stays in the repo as an unused prototype (featgen/gbdt_gpu.py, stage_gpu.py,
rounds_gpu.py, extopt/meta6_gpu_bench.py).
