# features2 audit — agent export

Machine-readable copy of `reports/rl_feature_audit_v1_html/` (built 2026-11-30 18:23:29 UTC). Same numbers as the HTML;
narrative causes and conclusions are in `reports/rl_feature_audit_v1.md`, train/July tables of the audit in
`reports/rl_feature_audit_v1/` (correlated pairs: `corr_pairs_strong.csv`, co-missing groups: `co_missing_groups.json`).

## Source
- features2 `rl-features-2.0`: `D:\Cloud\filips19\github\TrilevelOptTrader-rl\data\rl\features2\features.npz`, file SHA-256 `1147e674ac7dd3ba88e18ca94ba42c43aab5b0000fce219bce03fd4889467143`,
  X SHA-256 `3bce1fc64d06e249c9c21e6b3058dba16c12729b82e3ddd47e431cb8a837e59b`, 850392 rows × 354 columns, 60 s grid 2025-03-22 10:48 → 2026-11-02 23:59 UTC.
- Scaler `train_before_july.json` (SHA-256 `fbacfbb31955f1b5fd32746e26d2746d05449e8e4b06fe26579733a0dfb6e8dc`, identical in MLP v6 and
  TCN v2, prep sha `917c7021bf5d06e9`, fitted on the 627191 training rows). Replay rows are
  described only: they fit no scaler, threshold or flag.
- Model input = `prep.apply`: non-finite raw → training median, `z = float32((x − mean) / scale)`.

## Time
- Row `r` ↔ feature timestamp `t` (UTC minute start) = `2025-03-22 10:48 + r minutes`; information available at
  `t + 60 s`. Split by the launcher's target `t+1`. All times in UTC, `YYYY-MM-DD HH:MM`.

| period id | kind | rows | UTC | meaning |
|---|---|---|---|---|
| `warmup` | warmup | 0–43199 | 2025-03-22 10:48 → 2025-04-21 10:47 | Warm-up generatorów |
| `train` | train | 43200–670390 | 2025-04-21 10:48 → 2026-06-30 23:58 | Trening (cel t+1 < 2026-07-01) |
| `july` | july | 670391–715030 | 2026-06-30 23:59 → 2026-07-31 23:58 | Walidacja: lipiec (cel t+1 w lipcu) |
| `gap_jul` | none | 715031–715031 | 2026-07-31 23:59 → 2026-07-31 23:59 | Ostatnia minuta lipca (cel w sierpniu, poza podziałem) |
| `replay_2026-08` | replay | 715032–759670 | 2026-08-01 00:00 → 2026-08-31 23:58 | REPLAY 2026-08 (decyzje replayu) |
| `gap_2026-09` | none | 759671–759671 | 2026-08-31 23:59 → 2026-08-31 23:59 | Ostatnia minuta miesiąca (bez decyzji w replayu) |
| `replay_2026-09` | replay | 759672–802870 | 2026-09-01 00:00 → 2026-09-30 23:58 | REPLAY 2026-09 (decyzje replayu) |
| `gap_2026-10` | none | 802871–802871 | 2026-09-30 23:59 → 2026-09-30 23:59 | Ostatnia minuta miesiąca (bez decyzji w replayu) |
| `replay_2026-10` | replay | 802872–847510 | 2026-10-01 00:00 → 2026-10-31 23:58 | REPLAY 2026-10 (decyzje replayu) |
| `after` | none | 847511–850391 | 2026-10-31 23:59 → 2026-11-02 23:59 | Po replayach (koniec października + 1-2 listopada) |

Statistic periods in `period_stats.csv`: `warmup`, `train`, `july`, `train_YYYY-MM` (training rows of one month),
`replay_YYYY-MM`, `replay` (three replay months together). Monthly drift is against the training median / IQR.

## Files
| file | content |
|---|---|
| `features.csv` | one row per feature: metadata, audit flags, scaler, key stats for train / july / replay, notes, generator params |
| `features.jsonl` | one JSON line per feature with everything below (grep by name) |
| `period_stats.csv` | long table: feature × period × 31 statistics (raw and z) |
| `monthly.csv` | feature × calendar month (whole range incl. warm-up and replays): NaN share, median, drift, \|z\|>5 / >10 |
| `anomalies.csv` | top 15 \|z\| per feature after warm-up, ≥ 60 rows apart, with UTC, period, raw, z, imputed, synthetic |
| `nan_runs.csv` | the 8 longest NaN runs per feature (whole range, warm-up included) |
| `provenance.json` | hashes and checks, thresholds, periods, months, the 362 synthetic (repaired) minutes |
| `self_check.json` | decoder check of this export against features.npz / prep.apply |

Stat fields: `n, n_finite, share_nan, share_zero, n_unique, top_value_share, min, max, mean, std, p0.1, p1, p50, p99, p99.9, iqr, change_share, longest_const_run, longest_missing_run, longest_missing_run_start, z_share_imputed, z_min, z_max, z_p0.1, z_p50, z_p99.9, z_n_abs_gt5, z_n_abs_gt10, z_share_abs_gt5, z_share_abs_gt10, z_argmax_abs`. `share_*` are fractions of the period's rows; `n_unique` /
`top_value_share` over finite values; `z_*` are the model input (imputed values included, `z_share_imputed` = share
of rows imputed); `longest_*_run_start` / `z_argmax_abs` are rows (UTC columns added in the CSV).
Empty cell = not defined (e.g. z in warm-up, which the network never sees).

## Families and flags
| family | features | flags |
|---|---|---|
| BASE25 | 25 | drift_july 1, extreme_z 10, near_constant 1 |
| t221 | 137 | any_missing_after_warmup 16, drift_july 36, extreme_z 53, missing 6, spike_sd 13 |
| t68 | 192 | any_missing_after_warmup 8, drift_july 52, extreme_z 92, spike_sd 30 |

Flag thresholds (from the audit, fitted on train / July only):

| threshold | value |
|---|---|
| `missing_material` | 0.001 |
| `near_constant_top_share` | 0.99 |
| `near_constant_unique` | 10 |
| `z_extreme` | [5.0, 10.0] |
| `z_extreme_feature` | 0.0001 |
| `spike_tail_share` | 0.5 |
| `spike_sd_ratio` | 3.0 |
| `drift_median_iqr` | 0.5 |
| `drift_iqr_ratio` | [0.5, 2.0] |
| `drift_ks` | 0.2 |
| `freeze_change_ratio` | 0.25 |
| `redundant_r` | 0.95 |
| `redundant_r_strict` | 0.99 |
| `corr_min_common` | 10000 |
| `corr_sample_rows` | 200000 |

## Minute values
Exact float64 raw values and model input for any window, read from the HTML package (no full-table load):

```
$env:PYTHONPATH = "src"
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.feature_audit_agent find adx_9adb
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.feature_audit_agent query adx_9adb17f5e72c56e1_d_plus_di --around "2025-05-04 22:36" --pm 5
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.feature_audit_agent query log_return_1m --from "2026-08-01 00:00" --to "2026-08-01 02:00" --csv out.csv
```
Columns: `row, utc, period, raw, z, imputed, synthetic`; `raw` is `nan` for a missing value, `imputed=1` means the
model saw the training median. `--max-rows` (default 2000) guards the terminal.

Regenerate: `.venv-rl\Scripts\python.exe -m trilevel_v1.rl.feature_audit_agent export` (after the HTML build).
