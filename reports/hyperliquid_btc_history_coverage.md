# Hyperliquid BTC perp: history coverage report

Generated 2026-11-03 16:41 UTC by `python -m hlhist report`. Coin: native BTC perpetual (`coin="BTC"`), no spot/UBTC/index/oracle mixing.

## 1. Summary / status per dataset

| dataset | status | range claimed | notes |
|---|---|---|---|
| OHLCV 1m (from trades) | COMPLETE_FOR_REQUESTED_RANGE for available S3 trade data; **BLOCKED** for 2023-02-26..2025-03-22 | 2025-03-22T10:00:00+00:00 .. 2026-11-03T13:00:00+00:00 (+1h) | no official trade-level archive before 2025-03-22; internal source gaps listed below |
| funding events | COMPLETE_FOR_REQUESTED_RANGE | 2023-05-12T00:00:00.048000+00:00 .. 2026-11-03T14:00:00.009000+00:00 (frozen end 2026-11-03T14:47:03.792000+00:00) | API history starts 2023-05-12; earlier funding (if any) not served |
| oracle/asset_ctxs | COMPLETE | 2023-05-20T00:00:00+00:00 .. 2026-11-02T00:00:00+00:00 | daily files; missing ['2026-07-08T00:00:00+00:00'] |
| fee schedule history | PARTIAL | 2023 closed alpha .. 2026-11-03 | exact start days of 2023-06 and boundary hours are unknown and encoded as uncertainty windows |

## 2. Does the 1m history reach BTC's debut?

**No.** Evidence, kept separate:

- *Documented launch*: docs say mainnet closed alpha ran ~3 months with zero fees before fees were introduced in June 2023; no official BTC listing timestamp was found.
- *First day with trades in the API daily candles*: **2023-02-26** (n=2,514). Daily candles before that date (back to 2020-08-19) have volume 0 and n=0, i.e. synthetic backfill. This is API evidence, not a trade-level proof (`data/hyperliquid/BTC/api_candles_1d_snapshot_20261103.parquet`).
- *Earliest archive artefacts*: `market_data` l2Book BTC from 2023-04-15; `asset_ctxs` from 2023-05-20; `fundingHistory` from 2023-05-12T00:00:00.048Z.
- *First available trade*: 2025-03-22T10:00:00+00:00 hour file of `node_trades` (first BTC trade 2025-03-22 10:48 UTC).
- *Start of continuous verified coverage*: see section 3 (gaps exist at both source hand-overs and inside `node_fills_by_block`). The `candleSnapshot` API serves only the latest 5000 candles (1m: ~3.5 days, 1h: ~7 months), so it cannot fill 2023-2025.
- `explorer_blocks` (from block 0) and `replica_cmds` contain transactions/commands, not fills; reconstructing trades would require replaying the matching engine and is out of scope.

## 3. OHLCV 1m

Sources (precedence when overlapping: node_trades > node_fills_by_block > node_fills):

| source | objects | GB compressed | first hour | last hour | missing hours |
|---|---|---|---|---|---|
| node_trades | 1542 | 15.1 | 2025-03-22T10:00:00+00:00 | 2025-06-21T09:00:00+00:00 | 642 |
| node_fills_by_block | 11142 | 331.3 | 2025-07-27T08:00:00+00:00 | 2026-11-03T13:00:00+00:00 | 0 |
| node_fills | 1507 | 31.8 | 2025-05-25T14:00:00+00:00 | 2025-07-27T08:00:00+00:00 | 0 |
| asset_ctxs | 1262 | 10.3 | 2023-05-20T00:00:00+00:00 | 2026-11-02T00:00:00+00:00 | 1 |

`node_trades` effectively ends 2025-05-25 14:23:41 (a few empty stub files exist up to 2025-06-21); hourly keys from 2025-05-25 15:00 to 2025-06-15 are absent.

- Minutes in covered range: **851,232** (2025-03-22 10:48:00+00:00 .. 2026-11-03 13:59:00+00:00)
- Status counts: `trades`=850,871, `source_gap`=341, `no_trades_confirmed`=20
- Bars with trades: 850,871; trades aggregated: 230,759,339; BTC volume 19,995,344.99; quote volume $1,748,248,682,252
- Bars by source: `node_fills_by_block`=668,284, `node_trades`=92,338, `node_fills`=90,249
- `order_uncertain` bars (equal-timestamp trades with different prices at open/close and no block-level order): 52,549; `thin_source_minute` bars with trades: 56; `adjacent_to_gap`: 202
- Source-gap minutes: 341 in 105 runs; by kind: `no_source_data`=177, `degraded_source`=118, `blocks_without_fills`=46

Largest gap runs (UTC, inclusive minute starts):

| start | end | minutes | kinds |
|---|---|---|---|
| 2025-03-24 11:25 | 2025-03-24 11:27 | 3 | {'degraded_source': 2, 'no_source_data': 1} |
| 2025-03-30 14:57 | 2025-03-30 14:59 | 3 | {'no_source_data': 2, 'degraded_source': 1} |
| 2025-04-06 14:32 | 2025-04-06 14:34 | 3 | {'no_source_data': 2, 'degraded_source': 1} |
| 2025-04-13 14:27 | 2025-04-13 14:29 | 3 | {'no_source_data': 2, 'degraded_source': 1} |
| 2025-04-24 09:18 | 2025-04-24 09:20 | 3 | {'degraded_source': 2, 'no_source_data': 1} |
| 2025-04-30 10:29 | 2025-04-30 10:32 | 4 | {'no_source_data': 2, 'degraded_source': 2} |
| 2025-05-04 09:17 | 2025-05-04 09:20 | 4 | {'no_source_data': 3, 'degraded_source': 1} |
| 2025-05-18 14:47 | 2025-05-18 14:50 | 4 | {'no_source_data': 2, 'degraded_source': 2} |
| 2025-05-25 14:24 | 2025-05-25 14:31 | 8 | {'no_source_data': 8} |
| 2025-06-01 11:17 | 2025-06-01 11:20 | 4 | {'no_source_data': 4} |
| 2025-06-08 09:45 | 2025-06-08 10:26 | 42 | {'no_source_data': 42} |
| 2025-06-08 10:28 | 2025-06-08 10:32 | 5 | {'no_source_data': 4, 'degraded_source': 1} |
| 2025-06-14 09:03 | 2025-06-14 09:06 | 4 | {'no_source_data': 3, 'degraded_source': 1} |
| 2025-06-21 09:18 | 2025-06-21 09:30 | 13 | {'no_source_data': 13} |
| 2025-06-28 03:39 | 2025-06-28 03:43 | 5 | {'no_source_data': 4, 'degraded_source': 1} |
| 2025-06-28 08:16 | 2025-06-28 08:26 | 11 | {'no_source_data': 9, 'degraded_source': 2} |
| 2025-07-08 10:31 | 2025-07-08 10:34 | 4 | {'no_source_data': 3, 'degraded_source': 1} |
| 2025-07-12 08:48 | 2025-07-12 08:53 | 6 | {'no_source_data': 6} |
| 2025-07-19 09:54 | 2025-07-19 10:15 | 22 | {'no_source_data': 22} |
| 2025-07-27 08:46 | 2025-07-27 08:49 | 4 | {'no_source_data': 3, 'blocks_without_fills': 1} |
| 2025-07-27 11:54 | 2025-07-27 12:01 | 8 | {'no_source_data': 7, 'blocks_without_fills': 1} |
| 2025-08-02 09:16 | 2025-08-02 09:20 | 5 | {'no_source_data': 2, 'blocks_without_fills': 2, 'degraded_source': 1} |
| 2025-08-23 08:48 | 2025-08-23 08:57 | 10 | {'no_source_data': 8, 'blocks_without_fills': 2} |
| 2025-09-06 08:31 | 2025-09-06 08:33 | 3 | {'blocks_without_fills': 2, 'degraded_source': 1} |
| 2025-10-16 10:02 | 2025-10-16 10:07 | 6 | {'blocks_without_fills': 4, 'degraded_source': 2} |
| 2025-12-20 07:47 | 2025-12-20 07:49 | 3 | {'no_source_data': 1, 'degraded_source': 1, 'blocks_without_fills': 1} |
| 2026-01-03 07:05 | 2026-01-03 07:07 | 3 | {'degraded_source': 2, 'blocks_without_fills': 1} |
| 2026-01-17 07:05 | 2026-01-17 07:07 | 3 | {'blocks_without_fills': 2, 'no_source_data': 1} |
| 2026-01-24 08:02 | 2026-01-24 08:04 | 3 | {'degraded_source': 3} |
| 2026-01-31 08:04 | 2026-01-31 08:06 | 3 | {'degraded_source': 3} |
| 2026-02-21 07:34 | 2026-02-21 07:36 | 3 | {'degraded_source': 3} |
| 2026-03-21 09:33 | 2026-03-21 09:35 | 3 | {'degraded_source': 3} |
| 2026-04-04 07:35 | 2026-04-04 07:37 | 3 | {'degraded_source': 2, 'blocks_without_fills': 1} |
| 2026-05-02 07:37 | 2026-05-02 07:39 | 3 | {'degraded_source': 3} |
| 2026-06-13 09:01 | 2026-06-13 09:03 | 3 | {'degraded_source': 2, 'blocks_without_fills': 1} |
| 2026-07-11 07:20 | 2026-07-11 07:22 | 3 | {'degraded_source': 2, 'blocks_without_fills': 1} |
| 2026-07-25 07:35 | 2026-07-25 07:37 | 3 | {'degraded_source': 2, 'blocks_without_fills': 1} |
| 2026-08-01 09:05 | 2026-08-01 09:07 | 3 | {'degraded_source': 2, 'blocks_without_fills': 1} |
| 2026-08-08 08:35 | 2026-08-08 08:37 | 3 | {'degraded_source': 3} |
| 2026-08-15 08:05 | 2026-08-15 08:07 | 3 | {'degraded_source': 3} |

- Days with zero gap minutes: 509 of 592; days with >60 gap minutes: 0
- Longest gap-free stretch: 2026-05-07 09:48:00+00:00 .. 2026-05-23 08:23:00+00:00 (22,956 minutes)
- Duplicate trades dropped while building bars (cross-file): 0

### Source overlaps / hand-overs

- `node_trades` -> `node_fills`: last `node_trades` data and first `node_fills` data do not overlap (window ['2025-05-25 14:35:44.120000+00:00', '2025-05-25 14:23:41.017455121+00:00']); matched trades 0. Hand-over gap is recorded as `source_gap`.
- `node_fills` -> `node_fills_by_block`: last `node_fills` data and first `node_fills_by_block` data do not overlap (window ['2025-07-27 08:50:10.273000+00:00', '2025-07-27 08:45:47.062000+00:00']); matched trades 0. Hand-over gap is recorded as `source_gap`.
- Format notes: node_trades = one JSON trade per line, ns timestamps, both sides in `side_info`, no `tid`; node_fills = `[user, fill]` per line, maker+taker rows share `tid`, ms timestamps; node_fills_by_block = one block per line with `block_number`, `block_time`, `events`. `tid` is not monotonic in execution order (verified on samples), so ordering uses block/event index or file line order.
- Execution order check: node_trades 2025-04-10 00-06h: {'groups_oid0': 10312, 'monotone_frac_oid0': 1.0, 'groups_oid1': 13644, 'monotone_frac_oid1': 1.0}; node_fills 2025-06-20 00-06h: {'groups_oid0': 5740, 'monotone_frac_oid0': 1.0, 'groups_oid1': 3716, 'monotone_frac_oid1': 1.0}; node_fills_by_block 2025-07-28 00-06h: {'groups_oid0': 5168, 'monotone_frac_oid0': 1.0, 'groups_oid1': 1984, 'monotone_frac_oid1': 1.0}. file/event order is consistent with execution order within an order; ordering across different orders at the same timestamp relies on file order (not independently verified) -> bars keep order_uncertain flag for file-ordered sources.
- `node_fills_by_block` contains runs of blocks with zero events in every coin while block numbers remain continuous (e.g. 2025-07-27 10:05-10:06). These are treated as `source_gap` (`blocks_without_fills`), and minutes with <20% of normal all-coin activity and no BTC trade as `degraded_source`.

### Comparison with candleSnapshot

```json
{
 "common_minutes": 4936,
 "range": [
  "2026-10-31 03:38:00+00:00",
  "2026-11-03 13:58:00+00:00"
 ],
 "open_mismatch": 0,
 "open_max_abs_diff": 0.0,
 "high_mismatch": 5,
 "high_max_abs_diff": 5.0,
 "low_mismatch": 8,
 "low_max_abs_diff": 264.0,
 "close_mismatch": 2,
 "close_max_abs_diff": 3.0,
 "volume_mismatch_gt_1e-6": 1,
 "volume_rel_diff_p99": 0.0,
 "volume_total_own": 65710.94194,
 "volume_total_api": 65710.93492,
 "trade_count_exact_match_frac": 0.9997974068071313,
 "trade_count_ratio_api_over_own_median": 1.0,
 "ohlc_mismatch_with_order_uncertain": 0,
 "api_candles": 5100,
 "api_range": [
  "2026-10-31 03:38:00+00:00",
  "2026-11-03 16:37:00+00:00"
 ],
 "own_last_minute": "2026-11-03 23:59:00+00:00",
 "fetched_at": "20261103T163851Z"
}
```
Mismatch sample:
```json
[
 {
  "minute_start": "2026-11-01 04:32:00+00:00",
  "open": "77800.0",
  "o": "77800.0",
  "high": "77800.0",
  "h": "77800.0",
  "low": "77505.0",
  "l": "77769.0",
  "close": "77785.0",
  "c": "77785.0",
  "order_uncertain": "False",
  "source": "node_fills_by_block"
 },
 {
  "minute_start": "2026-11-01 08:35:00+00:00",
  "open": "78065.0",
  "o": "78065.0",
  "high": "78175.0",
  "h": "78174.0",
  "low": "78064.0",
  "l": "78064.0",
  "close": "78158.0",
  "c": "78158.0",
  "order_uncertain": "False",
  "source": "node_fills_by_block"
 },
 {
  "minute_start": "2026-11-01 23:39:00+00:00",
  "open": "78337.0",
  "o": "78337.0",
  "high": "78413.0",
  "h": "78410.0",
  "low": "78312.0",
  "l": "78312.0",
  "close": "78312.0",
  "c": "78312.0",
  "order_uncertain": "False",
  "source": "node_fills_by_block"
 },
 {
  "minute_start": "2026-11-02 00:00:00+00:00",
  "open": "78326.0",
  "o": "78326.0",
  "high": "78405.0",
  "h": "78405.0",
  "low": "78326.0",
  "l": "78326.0",
  "close": "78397.0",
  "c": "78395.0",
  "order_uncertain": "False",
  "source": "node_fills_by_block"
 },
 {
  "minute_start": "2026-11-02 00:01:00+00:00",
  "open": "78397.0",
  "o": "78397.0",
  "high": "78410.0",
  "h": "78409.0",
  "low": "78341.0",
  "l": "78341.0",
  "close": "78386.0",
  "c": "78386.0",
  "order_uncertain": "False",
  "source": "node_fills_by_block"
 },
 {
  "minute_start": "2026-11-02 03:24:00+00:00",
  "open": "78559.0",
  "o": "78559.0",
  "high": "78687.0",
  "h": "78683.0",
  "low": "78558.0",
  "l": "78558.0",
  "close": "78676.0",
  "c": "78676.0",
  "order_uncertain": "False",
  "source": "node_fills_by_block"
 },
 {
  "minute_start": "2026-11-02 03:25:00+00:00",
  "open": "78676.0",
  "o": "78676.0",
  "high": "78748.0",
  "h": "78743.0",
  "low": "78658.0",
  "l": "78658.0",
  "close": "78658.0",
  "c": "78658.0",
  "order_uncertain": "False",
  "source": "node_fills_by_block"
 },
 {
  "minute_start": "2026-11-02 13:17:00+00:00",
  "open": "77677.0",
  "o": "77677.0",
  "high": "77682.0",
  "h": "77682.0",
  "low": "77625.0",
  "l": "77626.0",
  "close": "77639.0",
  "c": "77639.0",
  "order_uncertain": "False",
  "source": "node_fills_by_block"
 }
]
```

**All OHLC mismatches involve liquidation fills** (inspected in the raw by_block files): e.g. 2026-11-01 04:32 low 77,505 vs API 77,769 is a single 0.00702 BTC *backstop* liquidation (`liquidation.method=backstop`, off-book transfer to the liquidator at a price far from the book); the one volume mismatch equals exactly that size, so `candleSnapshot` excludes backstop liquidations from OHLCV, volume and trade count. Other mismatches (1-5 USD in high/low/close) coincide with `method=market` liquidation fills. The extracted trades do not yet carry the `liquidation` field, so own bars include these fills (more extreme highs/lows in ~0.3% of minutes). Flagging/excluding them requires re-extracting the fills archives (another ~360 GB requester-pays read); not done.

## 4. Funding

- Events: 29949, 2023-05-12T00:00:00.048000+00:00 .. 2026-11-03T14:00:00.009000+00:00; duplicates 0; fetched 2026-11-03T14:47:03.792776+00:00; frozen end 2026-11-03T14:47:03.792000+00:00.
- Interval kinds: {'1h': 29864, '8h': 81, 'missing_1h_slots': 3}. 8-hourly records until 2023-06-08T00:00:00.254000+00:00, hourly from 2023-06-08T01:00:00.054000+00:00; 8h intervals after the switch: 0.
- Missing single hourly slots: 2023-07-02 19:00:00.235+00:00 -> 2023-07-02 21:00:00.180+00:00, 2023-08-23 19:00:00.029+00:00 -> 2023-08-23 21:00:00.190+00:00, 2024-08-15 12:00:00.001+00:00 -> 2024-08-15 14:00:00.074+00:00
- Timestamp jitter: max |jitter| 1433.0s, 14 intervals with >5s jitter (kept as recorded).
- **Interpretation of old records**: in the 8h era the modal `fundingRate` is `0.0001` (= the 0.01%/8h interest component), after 2023-06-08 01:00 it is `0.0000125` (= 0.01%/8h ÷ 8). So each 8h-era record is the full rate for an 8h settlement and each later record is an hourly rate; no record should be rescaled. No official dated announcement of the switch was found (the announcement channel starts 2023-09); the interpretation is based on the data and today's docs.
- Stored as fraction (`funding_rate_str` exact, `funding_rate_f64`), plus `premium`. Payment = position_size × oracle_price × rate (current docs). Historical BTC `oracle_px` snapshots are in `data/hyperliquid/BTC/oracle/` (asset_ctxs, from 2023-05-20); they are snapshots, not necessarily the exact settlement-time oracle, so funding PnL from them is **approximate**.
- Leakage: a funding rate is known only at/after its timestamp; do not use it as a feature earlier.

## 5. Fees

| version | effective_from | effective_to | base taker | base maker | confirmation |
|---|---|---|---|---|---|
| v0_closed_alpha_zero_fees | None | 2023-06-01T00:00:00Z | 0.0000% | 0.0000% | documented month only ('Trading fees were introduced in June 2023'); exact day/time unknown |
| v1_flat_2023 | 2023-06-01T00:00:00Z | 2024-03-11T00:00:00Z | 0.0250% | -0.0020% | start: month only; end: announcement says 'begin March 10', docs say 'Starting on March 11' (volume counted from Feb 26) |
| v2_vip_tiers_2024 | 2024-03-11T00:00:00Z | 2025-05-05T03:00:00Z | 0.0350% | 0.0100% | end: announced 'Monday, May 5 at approximately 03:00 UTC' (tg 351, 355); post-hoc 'went live on May 5' (tg 360). Exact block/time not verified from fills (node_fills archive starts 2025-05-25). |
| v3_staking_tiers_2025 | 2025-05-05T03:00:00Z | None | 0.0450% | 0.0150% | announced approx. 03:00 UTC 2025-05-05 and confirmed live on May 5; perps table identical in every sampled snapshot 2025-04-20, 2025-06-05, 2025-07-28, 2025-10-27, 2026-01-22, 2026-06-01, 2026-10-22 and live docs 2026-11-03 (changes between snapshots cannot be excluded) |

Full tiers, staking discounts, rebates and sources: `src/hlhist/fee_schedule_history.json`. Resolver: `hlhist.fees.FeeResolver` (raises inside uncertainty windows unless a policy is chosen). Cross-check: BTC taker fills on 2025-05-25 and 2025-07-27 cluster at 4.50 / 4.32 / 4.00 / 3.00 / 1.68 bps and maker fills at 1.50 / 1.20 / -0.1 / -0.2 / -0.3 bps of notional (fee minus builderFee), consistent with the v3 table incl. referral (-4%) and staking discounts. These are other accounts' fills and only support the hypothesis; they do not set a universal rate.

## 6. Transfer, disk, time, cost

- Pre-run estimate: 388.5 GB compressed, ~$34.97 egress at list price (uncertain: free tier/region/discounts not verified).
- Bytes read by the last run of each extractor (resumed runs count only their own reads): node_trades=14.7 GB, node_fills_by_block=330.2 GB, node_fills=30.7 GB, asset_ctxs=10.3 GB; total 385.8 GB. Pilot reads (~3 GB) are additional.
- Elapsed per extractor (s): node_trades=313, node_fills_by_block=5101, node_fills=589, asset_ctxs=None
- Local disk: {'trades': 8.91, 'ohlcv_1m': 0.09, 'oracle': 0.16, 'funding': 0.001}; free 231.7 GB. No temporary files on disk (decompression in memory).
- AWS-side storage/compute: none created.

## 7. PowerShell commands

```powershell
cd D:\Cloud\filips19\github\TrilevelOptTrader
$env:PYTHONPATH = "$PWD\src"
$py = ".\.venv\Scripts\python.exe"
# diagnostics (STS, S3 list/get per source, public API)
& $py -m hlhist diagnose
aws sts get-caller-identity --profile hyperliquid-agent
# full run / resume (skips committed files), detached:
Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\run_full.ps1','-Workers','16' -WindowStyle Hidden -RedirectStandardOutput logs\run_full.out.log -RedirectStandardError logs\run_full.err.log
# tail update (re-list node_fills_by_block, fetch new hours, rebuild changed days):
powershell -ExecutionPolicy Bypass -File scripts\run_full.ps1 -Update
# reprocess source files whose ETag/size changed
& $py -m hlhist trades --source node_fills_by_block --reprocess-changed
# single steps
& $py -m hlhist funding
& $py -m hlhist bars --start 2025-08-01 --end 2025-09-01
# validation
& $py -m pytest -q
& $py -m hlhist overlap
& $py -m hlhist candles-check
# status
& $py -m hlhist status
Get-Content logs\run_full.status
Get-Content logs\trades.log -Tail 5
& $py -m hlhist report
```

