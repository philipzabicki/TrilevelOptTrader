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

All files are lz4 frames, decompressed in memory. Files contain every market; BTC perp is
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

## Funding

`fundingHistory` paginated with `startTime = max(time)+1`, frozen `endTime`, stop on empty page / end. The 8-hourly
records (until 2023-06-08 00:00) are full 8h rates (modal 0.0001 = interest component), hourly records afterwards
(modal 0.0000125). Do not rescale. Rates are fractions.

## Fees

`src/hlhist/fee_schedule_history.json` – reconstructed from Wayback snapshots of the official fees page
(incl. the 2024 "Fee Tiers.png"), live docs and @hyperliquid_announcements posts 132, 329, 351, 355, 360.
