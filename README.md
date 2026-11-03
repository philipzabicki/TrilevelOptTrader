# TrilevelOptTrader – Hyperliquid BTC history

Reproducible acquisition of Hyperliquid **native BTC perpetual** history for backtests:

- 1-minute OHLCV rebuilt from trade-level S3 archives (`hl-mainnet-node-data`, requester pays)
- full `fundingHistory` event log (public API)
- BTC `asset_ctxs` snapshots incl. oracle price (`hyperliquid-archive`)
- dated fee-schedule history and a resolver for backtest costs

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
| trades | `python -m hlhist trades --source node_fills_by_block` | `BTC/trades/<source>/date=YYYY-MM-DD/HH.parquet` + sidecar JSON |
| oracle | `python -m hlhist oracle` | `BTC/oracle/asset_ctxs_YYYYMMDD.parquet` |
| bars | `python -m hlhist bars` | `BTC/ohlcv_1m/date=YYYY-MM-DD/part-0.parquet` + `_meta.json` |
| checks | `python -m hlhist overlap`, `python -m hlhist candles-check` | `manifests/*.json` |
| report | `python -m hlhist report` | `reports/hyperliquid_btc_history_coverage.md` |

`scripts/run_full.ps1` runs everything; re-running resumes (committed hour files are skipped by
sidecar manifest; `-Update` re-lists the live source for the tail; `--reprocess-changed` re-extracts
source objects whose ETag/size changed).

## Using the data

```python
from hlhist.bars import load_bars, grid_view
from hlhist.fees import FeeResolver, AccountState

b = load_bars("2025-08-01", "2025-09-01")       # strict: OHLC only where status == "trades"
g = grid_view(b)                                  # explicit fill policy, flagged `filled`
fee = FeeResolver().rate("2025-08-01T12:00Z", "taker", AccountState(volume_14d_usd=0)).rate
```

Bar `status`: `trades`, `no_trades_confirmed`, `source_gap` (`gap_kind`: `no_source_data`,
`blocks_without_fills`, `degraded_source`), `before_first_source`. Never treat `source_gap` as a
quiet market.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
