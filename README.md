# TrilevelOptTrader – Hyperliquid BTC history

Reproducible acquisition of Hyperliquid **native BTC perpetual** history for backtests:

- 1-minute OHLCV rebuilt from trade-level S3 archives (`hl-mainnet-node-data`, requester pays)
- full `fundingHistory` event log (public API)
- BTC `asset_ctxs` snapshots incl. oracle price (`hyperliquid-archive`)
- dated fee-schedule history and a resolver for backtest costs

- V1 research layer (`src/trilevel_v1`): 1x gross-exposure limit, sizing, fees/funding, gap-aware features,
  synthetic integration harness. No strategy, no live trading.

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

`BTC/trades/` and `BTC/ohlcv_1m/` are the v1 audit version (kept read-only, all trades incl. backstops).

`scripts/run_full.ps1` runs everything; re-running resumes (committed hour files are skipped by
sidecar manifest; `-Update` re-lists the live source for the tail; `--reprocess-changed` re-extracts
source objects whose ETag/size changed).

## Using the data

```python
from hlhist.bars import load_bars, grid_view
from hlhist.fees import FeeResolver, AccountState

b = load_bars("2025-08-01", "2025-09-01")       # promoted market bars; OHLC only where status == "trades"
g = grid_view(b)                                  # explicit fill policy, flagged `filled`
fee = FeeResolver().rate("2025-08-01T12:00Z", "taker", AccountState(volume_14d_usd=0)).rate
```

Bar `status`: `trades`, `no_trades_confirmed`, `source_gap` (`gap_kind`: `no_source_data`,
`blocks_without_fills`, `degraded_source`), `before_first_source`, `after_last_source`. Mask `quality`:
`valid`, `classification_uncertain`, `no_trades_confirmed`, `source_gap`, ... Never treat `source_gap` as a
quiet market; use `trilevel_v1.features.window_valid` for rolling features.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
