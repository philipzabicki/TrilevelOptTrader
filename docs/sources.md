# Sources, formats and design decisions

Verified 2026-11-03 on samples from several periods. See the coverage report for numbers.

## S3 (`--request-payer requester`, profile `hyperliquid-agent`)

| prefix | key layout | content | range (inventory 2026-11-03) |
|---|---|---|---|
| `hl-mainnet-node-data/node_trades/` | `hourly/YYYYMMDD/H.lz4` (H not zero-padded) | JSONL, one trade per line, all coins; `time` ISO with ns, no zone (UTC); `side` = aggressor; `side_info[0]` buyer, `[1]` seller (oid, user, start_pos); no `tid`; `hash` | 2025-03-22 10h .. 2025-05-25 14:23:41 (stubs to 2025-06-21) |
| `hl-mainnet-node-data/node_fills/` | same | JSONL `[user, fill]`; fill has `tid`, `time` (ms), `crossed` (taker), `fee`, `feeToken`, `builderFee`, `oid`, `dir`, `closedPnl`, `startPosition` | 2025-05-25 14:35:44 .. 2025-07-27 08:45:47 |
| `hl-mainnet-node-data/node_fills_by_block/` | same | JSONL, one block per line: `local_time`, `block_time`, `block_number`, `events=[[user, fill], ...]`; empty blocks included | 2025-07-27 08:50 .. live |
| `hyperliquid-archive/asset_ctxs/` | `YYYYMMDD.csv.lz4` | CSV snapshots all coins: `time,coin,funding,open_interest,prev_day_px,day_ntl_vlm,premium,oracle_px,mark_px,mid_px,impact_bid_px,impact_ask_px` | 2023-05-20 .. 2026-11-02 (2026-07-08 missing) |
| `hyperliquid-archive/market_data/` | `YYYYMMDD/H/l2Book/<COIN>.lz4` | L2 book snapshots (not used: books are not trades) | from 2023-04-15 |
| `explorer_blocks/`, `replica_cmds/`, `misc_events_by_block/` | | transactions / commands / misc events; not fills | probed only |

All files are lz4 frames, decompressed in memory (all frames: `io.lz4_decompress_all`; `lz4.frame.decompress`
returns only the first frame of a concatenated file; all sampled objects were single-frame).
`asset_ctxs` objects are truncated at the source on many days of 2026 (e.g. 20261002: 1.1 MB, snapshots end
02:24 UTC); this is visible as missing oracle snapshots, not an extraction error. Files contain every market; BTC perp is
`coin == "BTC"` exactly (spot is `@N` / `UBTC/USDC`). ETags of multipart uploads are not MD5.

## Trades -> bars

- One trade = one row. node_fills/by_block: maker+taker rows merged on `tid` (verified: always exactly 2 rows,
  identical px/sz/time). node_trades: already one row. Cross-file dedup keys: `tid` / `(time_ns, oid0, oid1, px, sz, side)`.
  `(time, px, size)` is *not* unique (hundreds of genuine collisions per hour).
- Exact prices/sizes: source strings + int64 fixed point 1e-8 (`px_e8`, `sz_e8`). `volume_quote = Σ px·sz` in float64.
- Execution order: `tid` is not monotonic. Order = `(time, block_number, event index)` for by_block, `(time, file, line)`
  otherwise. Within one sweeping order the file order is 100% price-monotone (manifests/order_check.json).
- A trade can sit in the neighbouring hour's file: bars read ±1 hour of files and filter on trade time.
- Coverage evidence per minute = all-coin records in that minute. by_block shows blocks with zero events in all coins
  while block numbers are continuous (e.g. 2025-07-27 10:05–10:06) → `source_gap/blocks_without_fills`.
  Minutes with < 20% of the local median all-coin activity and no BTC trade → `source_gap/degraded_source`;
  with BTC trades → kept, `thin_source_minute=True`.
- Source hand-overs do not overlap; the gaps are real (12 min on 2025-05-25, 4 min on 2025-07-27).

## Event classification (parser 2.0, `trades_v2/`)

Classification is re-applied when trades are loaded (`parsers.reclassify`, `CLASSIFIER_VERSION`), so rule changes need no S3 re-read.
Each normalized trade carries `event_class`, `class_basis` and the raw markers needed to re-classify without
re-reading S3 (`liq_method`, `liq_mark_px`, `liquidated_side`, `dir_taker`, `dir_maker`, `trade_dir_override`,
`involves_system_addr`, `fee_*`, `builder_fee_*`, `block_time_ns`). User addresses are not stored.

| class | node_fills / node_fills_by_block | node_trades | in market bars |
|---|---|---|---|
| `ordinary_trade` | no `liquidation`, `dir` in Open/Close Long/Short, Long>Short, Short>Long | `trade_dir_override=Na`, no system address | yes |
| `liquidation_on_book` | `liquidation.method=market` (liquidation market order matched on the book) | `trade_dir_override=LiquidatedMarket` | yes |
| `backstop_transfer` | `liquidation.method=backstop`, `dir=Liquidated Cross/Isolated Long/Short`; counterparty = liquidator vault `0xb0a5…9540` | not observed | no (counted) |
| `adl` | `dir=Auto-Deleveraging` | not observed | no (counted) |
| `vault_netting` | `dir=Net Child Vaults` (HLP internal, fee 0) | `trade_dir_override=NetChildVaultPositions` (classifier 2.1) | no (counted) |
| `unknown` | any other `dir` or `liquidation.method` | any other override, or `Na` with the liquidator vault as party | yes, flagged; minute → `classification_uncertain` if it changes OHLC |

Measured on the API window (pilot 2026-11-01..03, 696 minutes, `audit/` evidence): `candleSnapshot` OHLC is built
from `ordinary_trade` only (no liquidation fills at all), `v`/`n` from all trades except backstop transfers. The main
bars keep on-book liquidations (they are real book trades); `*_nonliq_e8` columns reproduce the API OHLC for
validation only.

## Bar versions

`BTC/ohlcv_1m/` = v1 audit (parser 1.x, all trades incl. off-book). `BTC/ohlcv_1m_market/<version>/` = market bars;
a full rebuild goes to `_build_<version>/`, is validated (`bars-validate`: every trade day present, 1440 unique
minutes, sha256 = meta, inputs unchanged, single version) and becomes current only via `bars-promote`, which
atomically rewrites `BTC/datasets.json` (`current`, `previous`; `bars-rollback` swaps them). `bars` without
`--build` (tail update) writes only into a promoted version whose definition equals the code's `BAR_DEFINITION`.

## Funding

`fundingHistory` paginated with `startTime = max(time)+1`, frozen `endTime`, stop on empty page / end. The 8-hourly
records (until 2023-06-08 00:00) are full 8h rates, hourly records afterwards. Evidence (manifests/readiness_checks.json):
every 8h-era record equals `premium + clamp(0.01% - premium, +-0.03%)` (not /8); every record since 2025-03-22 equals
`(premium + clamp(0.01% - premium, +-0.05%)) / 8`. Do not rescale. Rates are fractions.

## Fees

`src/hlhist/fee_schedule_history.json` – reconstructed from Wayback snapshots of the official fees page
(incl. the 2024 "Fee Tiers.png"), live docs and @hyperliquid_announcements posts 132, 329, 351, 355, 360.
The fill `fee` field already includes `builderFee` (measured: `fee - builderFee` gives the standard tier rates),
so a builder fee must never be added on top of `fee`.
