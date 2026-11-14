# TrilevelOptTrader – Hyperliquid BTC history

Reproducible acquisition of Hyperliquid **native BTC perpetual** history for backtests:

- 1-minute OHLCV rebuilt from trade-level S3 archives (`hl-mainnet-node-data`, requester pays)
- full `fundingHistory` event log (public API)
- BTC `asset_ctxs` snapshots incl. oracle price (`hyperliquid-archive`)
- dated fee-schedule history and a resolver for backtest costs

- V1 research layer (`src/trilevel_v1`): single entry -> hold -> exit (no adding, constant BTC quantity),
  1x sizing of each new entry (no forced drift reduction), fees/funding, gap-aware features, integration
  harness. Execution liquidity / market impact deliberately ignored. No strategy, no live trading.

OHLCV time profile (activity, candle shape, tick stagnation, daily API history since 2023, charts):
[`reports/hyperliquid_ohlcv_time_profile.md`](reports/hyperliquid_ohlcv_time_profile.md).

Control backtest FLAT / HOLD_LONG / HOLD_SHORT (perp accounting, fees, funding, independent analytic check):
[`reports/hyperliquid_control_backtest.md`](reports/hyperliquid_control_backtest.md).

Oracle V1 (offline hindsight target generator, not the Hyperliquid price oracle): contract
[`docs/oracle_v1_contract.md`](docs/oracle_v1_contract.md), exact O(N log N) DP solver + exhaustive control + replay in
the stage-4 accounting: [`reports/oracle_v1_solver_audit.md`](reports/oracle_v1_solver_audit.md); family experiment
(own feature-fit and Student per Oracle, Pareto/knee selection, final test):
[`reports/oracle_population_oos.md`](reports/oracle_population_oos.md). Reproduce: `scripts/run_oracle_v1.ps1`.

BASE features (11 frozen core features + audited extensions, one formula/state contract for history and live,
bounded public live test without orders): contract [`docs/base_features_contract.md`](docs/base_features_contract.md),
report [`reports/base_features_history_live.md`](reports/base_features_history_live.md). Reproduce: `scripts/run_base_features.ps1 [-Live]`.

V1 readiness (event classes, API comparison, 1x definition, cost status, verdict):
[`reports/hyperliquid_v1_1x_readiness.md`](reports/hyperliquid_v1_1x_readiness.md).
Coverage, gaps, limitations and the latest run results: [`reports/hyperliquid_btc_history_coverage.md`](reports/hyperliquid_btc_history_coverage.md).
Source formats and decisions: [`docs/sources.md`](docs/sources.md).

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m hlhist diagnose      # STS identity, S3 list/get per source, public API
```

AWS access uses the local profile `hyperliquid-agent` (override with `HLHIST_AWS_PROFILE`). No keys are
stored in the repo. S3 reads are **requester pays**: the account pays egress (~390 GB for a full run).

## Pipeline

| step | command | output (under `data/hyperliquid/`, git-ignored) |
|---|---|---|
| inventory | `python -m hlhist inventory` | `manifests/inventory_*.parquet`, `inventory_summary.json` |
| funding | `python -m hlhist funding` | `BTC/funding_events/funding_events.parquet` |
| trades | `python -m hlhist trades --source node_fills_by_block` | `BTC/trades_v2/<source>/date=YYYY-MM-DD/HH.parquet` + sidecar JSON |
| oracle | `python -m hlhist oracle` | `BTC/oracle/asset_ctxs_YYYYMMDD.parquet` |
| bars (full) | `python -m hlhist bars --build --workers 8`, `bars-promote` | `BTC/ohlcv_1m_market/<version>/date=YYYY-MM-DD/part-0.parquet` + `_meta.json`, pointer `BTC/datasets.json` |
| bars (tail) | `python -m hlhist bars` | rebuilds tail days of the promoted version |
| checks | `candles-check`, `audit-events`, `readiness`, `tardis-compare`, `overlap` | `manifests/*.json`, `audit/*.parquet` |
| report | `python -m hlhist report` | `reports/hyperliquid_btc_history_coverage.md` |
| OHLCV profile | `python -m hlhist ohlcv-profile [--no-fetch]` | `reports/hyperliquid_ohlcv_time_profile.md`, `reports/figures/…`, `reports/tables/…` |
| control backtest | `python -m hlhist control-backtest [--equity 10000] [--slippage-bps 0]` | `reports/hyperliquid_control_backtest.md`; ledger/paths in `data/results/control_backtest/` |
| Oracle V1 reference | `python -m hlhist oracle-reference` | `reports/oracle_v1_solver_audit.md`; targets/trades/ledger/equity in `data/results/oracle_v1/reference/` |
| Oracle population | `python -m hlhist oracle-population --stage validate\|test\|report [--workers 6]` | `reports/oracle_population_oos.md`; task results/checkpoints in `data/results/oracle_v1/population/` |
| BASE features | `python -m hlhist base-features --stage inputs\|build\|check\|resume\|audit`, `base-live --stage record\|compare`, `base-report` | `reports/base_features_history_live.md`; Parquet/manifest/checkpoint in `data/results/base/base-1.0/`, live recordings in `data/results/base/live/` |
| BASE25 + soft feature selection v5 | `scripts/run_feature_selection_soft.ps1` (no switch = Tests, Base, Sensitivity, Pilot, Verify, Plan, Report; `-Status`; resumable) | `reports/base25_raw_20261114.md`, `reports/soft_v5_sensitivity_20261114.md`, `reports/soft_v5_pilot_20261114.md`; data `data/results/base/base-2.0/`, `data/results/featgen/soft_v5/` (full 216-teacher campaign only with `-Family -PlanFile <prepared plan>`) |
| Gap repair + BASE25 on repaired input + EXPERIMENTAL metric comparison | `scripts/run_gap_repair_metric_comparison.ps1` (no switch = Repair, Controls, Features, Compare, Scaling, Report; `-Status`, `-Tests`; resumable) | `reports/market_gap_repair_mc_20261114.md`, `reports/feature_metric_comparison_20261114.md`, small tables / figures `reports/metric_comparison/`; data `data/results/repair/market_feature_repair_mc_v1/`, `data/results/base/base-2.1-mc/`, `data/results/featgen/metric_comparison/`. The new input (`market_feature_repair_mc_v1`, `base-2.1-mc`) is versioned next to `base-2.0`; the compared scores are experimental, not a production metric (the v5 driver is unchanged) |

`BTC/trades/` and `BTC/ohlcv_1m/` are the v1 audit version (kept read-only, all trades incl. backstops).

`scripts/run_full.ps1` runs everything; re-running resumes (committed hour files are skipped by
sidecar manifest; `-Update` re-lists the live source for the tail; `--reprocess-changed` re-extracts
source objects whose ETag/size changed).

## Using the data

```python
from hlhist.bars import load_bars, grid_view
from hlhist.fees import FeeResolver, AccountState

b = load_bars("2025-08-01", "2025-09-01")       # Polars DataFrame of the promoted market bars; OHLC only where status == "trades"
g = grid_view(b)                                  # explicit fill policy, flagged `filled`
# modules still on pandas (trilevel_v1, reports): hlhist.pandas_compat.load_bars_pandas(...) gives the legacy dtypes
fee = FeeResolver().rate("2025-08-01T12:00Z", "taker", AccountState(volume_14d_usd=0)).rate
```

Bar `status`: `trades`, `no_trades_confirmed`, `source_gap` (`gap_kind`: `no_source_data`,
`blocks_without_fills`, `degraded_source`), `before_first_source`, `after_last_source`. Mask `quality`:
`valid`, `classification_uncertain`, `no_trades_confirmed`, `source_gap`, ... Never treat `source_gap` as a
quiet market; use `trilevel_v1.features.window_valid` for rolling features.

## Performance

Tabular work uses Polars (pandas only in the legacy modules listed in `docs/performance_exceptions.md`). Architecture,
before/after measurements, backend choices and reproduction commands: `docs/PERFORMANCE.md`; rules: `AGENTS.md`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
