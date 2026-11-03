"""Generate reports/hyperliquid_btc_history_coverage.md from manifests and data."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import pandas as pd

from . import bars, config, status
from .fees import FeeResolver
from .io import atomic_write_text

log = logging.getLogger(__name__)
REPORT = config.REPO_ROOT / "reports" / "hyperliquid_btc_history_coverage.md"


def _j(name):
    p = config.manifests_dir() / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def runs(mask: pd.Series, ts: pd.Series) -> list[tuple]:
    """Contiguous True runs -> (start, end_inclusive, n)."""
    out, start, n, prev = [], None, 0, None
    for m, t in zip(mask.values, ts.values):
        if m:
            if start is None:
                start, n = t, 0
            n += 1
            prev = t
        elif start is not None:
            out.append((pd.Timestamp(start, tz="UTC"), pd.Timestamp(prev, tz="UTC"), n))
            start = None
    if start is not None:
        out.append((pd.Timestamp(start, tz="UTC"), pd.Timestamp(prev, tz="UTC"), n))
    return out


def bars_section(L: list[str]) -> dict:
    try:
        b = bars.load_bars()
    except Exception as e:  # no bars yet
        L.append(f"_No bars built yet ({e!r})._\n")
        return {"state": "NOT_RUN"}
    b = b[~b.status.isin(["before_first_source", "after_last_source"])].reset_index(drop=True)
    st = b.status.value_counts().to_dict()
    tr = b[b.status == "trades"]
    L.append(f"- Minutes in covered range: **{len(b):,}** "
             f"({b.minute_start.min()} .. {b.minute_start.max()})")
    L.append(f"- Status counts: " + ", ".join(f"`{k}`={v:,}" for k, v in st.items()))
    L.append(f"- Bars with trades: {len(tr):,}; trades aggregated: {int(tr.trade_count.sum()):,}; "
             f"BTC volume {tr.volume_btc.sum():,.2f}; quote volume ${tr.volume_quote.sum():,.0f}")
    L.append(f"- Bars by source: " + ", ".join(f"`{k}`={v:,}" for k, v in tr.source.value_counts().items()))
    L.append(f"- `order_uncertain` bars (equal-timestamp trades with different prices at open/close and no "
             f"block-level order): {int(tr.order_uncertain.sum()):,}; `thin_source_minute` bars with trades: "
             f"{int(tr.thin_source_minute.sum()):,}; `adjacent_to_gap`: {int(b.adjacent_to_gap.sum()):,}")
    gaps = runs(b.status.eq("source_gap"), b.minute_start)
    kinds = b[b.status == "source_gap"].gap_kind.value_counts().to_dict()
    L.append(f"- Source-gap minutes: {sum(g[2] for g in gaps):,} in {len(gaps):,} runs; by kind: "
             + ", ".join(f"`{k}`={v:,}" for k, v in kinds.items()))
    big = sorted(gaps, key=lambda g: -g[2])[:40]
    if big:
        L.append("\nLargest gap runs (UTC, inclusive minute starts):\n")
        L.append("| start | end | minutes | kinds |\n|---|---|---|---|")
        for s, e, n in sorted(big):
            k = b[(b.minute_start >= s) & (b.minute_start <= e)].gap_kind.value_counts().to_dict()
            L.append(f"| {s:%Y-%m-%d %H:%M} | {e:%Y-%m-%d %H:%M} | {n} | {k} |")
    # per-day completeness
    day = b.assign(d=b.minute_start.dt.date).groupby("d").status.apply(lambda s: (s == "source_gap").sum())
    L.append(f"\n- Days with zero gap minutes: {int((day == 0).sum())} of {len(day)}; "
             f"days with >60 gap minutes: {int((day > 60).sum())}")
    # continuous verified coverage: longest stretch without gaps
    longest = None
    ok = runs(~b.status.eq("source_gap"), b.minute_start)
    if ok:
        longest = max(ok, key=lambda r: r[2])
        L.append(f"- Longest gap-free stretch: {longest[0]} .. {longest[1]} ({longest[2]:,} minutes)")
    dup = 0
    for p in config.ohlcv_dir().glob("date=*/_meta.json"):
        m = json.loads(p.read_text())
        dup += sum(v.get("duplicates_dropped", 0) for v in m.get("sources", {}).values())
    L.append(f"- Duplicate trades dropped while building bars (cross-file): {dup:,}")
    return {"first": b.minute_start.min(), "last": b.minute_start.max(), "gap_runs": len(gaps)}


def run() -> int:
    now = datetime.now(timezone.utc)
    inv = _j("inventory_summary.json") or {}
    fund = _j("funding_summary.json") or {}
    ov = _j("overlap_check.json") or []
    cc = _j("candles_check.json") or {}
    est = _j("download_estimate.json") or {}
    st = status.collect()
    L: list[str] = []
    L.append("# Hyperliquid BTC perp: history coverage report\n")
    L.append(f"Generated {now:%Y-%m-%d %H:%M} UTC by `python -m hlhist report`. Coin: native BTC perpetual "
             f"(`coin=\"BTC\"`), no spot/UBTC/index/oracle mixing.\n")

    L.append("## 1. Summary / status per dataset\n")
    ex = {s: st.get(f"extract_{s}", {}) or {} for s in list(config.TRADE_SOURCES) + ["asset_ctxs"]}
    L.append("| dataset | status | range claimed | notes |\n|---|---|---|---|")
    trades_ok = all(ex[s].get("state") == "COMPLETE" for s in config.TRADE_SOURCES)
    L.append(f"| OHLCV 1m (from trades) | {'COMPLETE_FOR_REQUESTED_RANGE' if trades_ok else 'PARTIAL'} for "
             f"available S3 trade data; **BLOCKED** for 2023-02-26..2025-03-22 | "
             f"{inv.get('node_trades', {}).get('first')} .. {inv.get('node_fills_by_block', {}).get('last')} (+1h) | "
             f"no official trade-level archive before 2025-03-22; internal source gaps listed below |")
    L.append(f"| funding events | COMPLETE_FOR_REQUESTED_RANGE | {fund.get('first')} .. {fund.get('last')} "
             f"(frozen end {fund.get('run_end_utc')}) | API history starts 2023-05-12; earlier funding (if any) not served |")
    L.append(f"| oracle/asset_ctxs | {ex['asset_ctxs'].get('state', 'NOT_RUN')} | "
             f"{inv.get('asset_ctxs', {}).get('first')} .. {inv.get('asset_ctxs', {}).get('last')} | "
             f"daily files; missing {inv.get('asset_ctxs', {}).get('missing_periods')} |")
    L.append("| fee schedule history | PARTIAL | 2023 closed alpha .. 2026-11-03 | exact start days of 2023-06 and "
             "boundary hours are unknown and encoded as uncertainty windows |")

    L.append("\n## 2. Does the 1m history reach BTC's debut?\n")
    L.append("**No.** Evidence, kept separate:\n")
    L.append("- *Documented launch*: docs say mainnet closed alpha ran ~3 months with zero fees before fees were "
             "introduced in June 2023; no official BTC listing timestamp was found.")
    L.append("- *First day with trades in the API daily candles*: **2023-02-26** (n=2,514). Daily candles before "
             "that date (back to 2020-08-19) have volume 0 and n=0, i.e. synthetic backfill. This is API evidence, "
             "not a trade-level proof (`data/hyperliquid/BTC/api_candles_1d_snapshot_20261103.parquet`).")
    L.append("- *Earliest archive artefacts*: `market_data` l2Book BTC from 2023-04-15; `asset_ctxs` from "
             "2023-05-20; `fundingHistory` from 2023-05-12T00:00:00.048Z.")
    L.append(f"- *First available trade*: {inv.get('node_trades', {}).get('first')} hour file of `node_trades` "
             "(first BTC trade 2025-03-22 10:48 UTC).")
    L.append("- *Start of continuous verified coverage*: see section 3 (gaps exist at both source hand-overs and "
             "inside `node_fills_by_block`). The `candleSnapshot` API serves only the latest 5000 candles "
             "(1m: ~3.5 days, 1h: ~7 months), so it cannot fill 2023-2025.")
    L.append("- `explorer_blocks` (from block 0) and `replica_cmds` contain transactions/commands, not fills; "
             "reconstructing trades would require replaying the matching engine and is out of scope.\n")

    L.append("## 3. OHLCV 1m\n")
    L.append("Sources (precedence when overlapping: node_trades > node_fills_by_block > node_fills):\n")
    L.append("| source | objects | GB compressed | first hour | last hour | missing hours |\n|---|---|---|---|---|---|")
    for s in config.TRADE_SOURCES + ("asset_ctxs",):
        v = inv.get(s, {})
        L.append(f"| {s} | {v.get('n_objects')} | {v.get('total_bytes', 0) / 1e9:.1f} | {v.get('first')} | "
                 f"{v.get('last')} | {v.get('n_missing_periods')} |")
    L.append("\n`node_trades` effectively ends 2025-05-25 14:23:41 (a few empty stub files exist up to 2025-06-21); "
             "hourly keys from 2025-05-25 15:00 to 2025-06-15 are absent.\n")
    bars_section(L)

    L.append("\n### Source overlaps / hand-overs\n")
    for r in ov:
        L.append(f"- `{r['a']}` -> `{r['b']}`: last `{r['a']}` data and first `{r['b']}` data do not overlap "
                 f"(window {r.get('common_window_utc')}); matched trades {r.get('matched')}. "
                 "Hand-over gap is recorded as `source_gap`.")
    L.append("- Format notes: node_trades = one JSON trade per line, ns timestamps, both sides in `side_info`, "
             "no `tid`; node_fills = `[user, fill]` per line, maker+taker rows share `tid`, ms timestamps; "
             "node_fills_by_block = one block per line with `block_number`, `block_time`, `events`. "
             "`tid` is not monotonic in execution order (verified on samples), so ordering uses block/event index "
             "or file line order.")
    oc = _j("order_check.json")
    if oc:
        L.append("- Execution order check: " + "; ".join(f"{k}: {v}" for k, v in oc["results"].items())
                 + ". " + oc["conclusion"] + ".")
    L.append("- `node_fills_by_block` contains runs of blocks with zero events in every coin while block numbers "
             "remain continuous (e.g. 2025-07-27 10:05-10:06). These are treated as `source_gap` "
             "(`blocks_without_fills`), and minutes with <20% of normal all-coin activity and no BTC trade as "
             "`degraded_source`.\n")

    L.append("### Comparison with candleSnapshot\n")
    if cc:
        L.append("```json\n" + json.dumps({k: v for k, v in cc.items() if "sample" not in k}, indent=1, default=str)
                 + "\n```")
        if cc.get("ohlc_mismatch_sample"):
            L.append("Mismatch sample:\n```json\n" + json.dumps(cc["ohlc_mismatch_sample"][:8], indent=1) + "\n```")
    else:
        L.append("_Not run yet._")
    L.append("\n**All OHLC mismatches involve liquidation fills** (inspected in the raw by_block files): e.g. "
             "2026-11-01 04:32 low 77,505 vs API 77,769 is a single 0.00702 BTC *backstop* liquidation "
             "(`liquidation.method=backstop`, off-book transfer to the liquidator at a price far from the book); the "
             "one volume mismatch equals exactly that size, so `candleSnapshot` excludes backstop liquidations from "
             "OHLCV, volume and trade count. Other mismatches (1-5 USD in high/low/close) coincide with "
             "`method=market` liquidation fills. The extracted trades do not yet carry the `liquidation` field, so "
             "own bars include these fills (more extreme highs/lows in ~0.3% of minutes). Flagging/excluding them "
             "requires re-extracting the fills archives (another ~360 GB requester-pays read); not done.")

    L.append("\n## 4. Funding\n")
    L.append(f"- Events: {fund.get('n_events')}, {fund.get('first')} .. {fund.get('last')}; duplicates "
             f"{fund.get('duplicate_times')}; fetched {fund.get('fetched_at')}; frozen end {fund.get('run_end_utc')}.")
    L.append(f"- Interval kinds: {fund.get('gap_kinds')}. 8-hourly records until "
             f"{fund.get('last_8h_interval_end')}, hourly from {fund.get('first_1h_interval_end')}; "
             f"8h intervals after the switch: {fund.get('n_8h_after_first_1h')}.")
    L.append(f"- Missing single hourly slots: " + ", ".join(
        f"{x['prev']} -> {x['time']}" for x in fund.get("irregular_intervals", []) if x["kind"] != "sub_hour"))
    L.append(f"- Timestamp jitter: max |jitter| {fund.get('max_abs_jitter_s'):.1f}s, "
             f"{fund.get('n_jitter_over_5s')} intervals with >5s jitter (kept as recorded).")
    L.append("- **Interpretation of old records**: in the 8h era the modal `fundingRate` is `0.0001` "
             "(= the 0.01%/8h interest component), after 2023-06-08 01:00 it is `0.0000125` (= 0.01%/8h ÷ 8). "
             "So each 8h-era record is the full rate for an 8h settlement and each later record is an hourly rate; "
             "no record should be rescaled. No official dated announcement of the switch was found (the announcement "
             "channel starts 2023-09); the interpretation is based on the data and today's docs.")
    L.append("- Stored as fraction (`funding_rate_str` exact, `funding_rate_f64`), plus `premium`. Payment = "
             "position_size × oracle_price × rate (current docs). Historical BTC `oracle_px` snapshots are in "
             "`data/hyperliquid/BTC/oracle/` (asset_ctxs, from 2023-05-20); they are snapshots, not necessarily the "
             "exact settlement-time oracle, so funding PnL from them is **approximate**.")
    L.append("- Leakage: a funding rate is known only at/after its timestamp; do not use it as a feature earlier.\n")

    L.append("## 5. Fees\n")
    fr = FeeResolver()
    L.append("| version | effective_from | effective_to | base taker | base maker | confirmation |\n|---|---|---|---|---|---|")
    for v in fr.versions:
        if v["kind"] == "flat":
            tk, mk = v["taker"], v["maker"]
        else:
            tk, mk = v["tiers"][0]["taker"], v["tiers"][0]["maker"]
        L.append(f"| {v['id']} | {v['effective_from']} | {v['effective_to']} | {tk * 100:.4f}% | {mk * 100:.4f}% | "
                 f"{v['date_confirmation']} |")
    L.append("\nFull tiers, staking discounts, rebates and sources: `src/hlhist/fee_schedule_history.json`. "
             "Resolver: `hlhist.fees.FeeResolver` (raises inside uncertainty windows unless a policy is chosen). "
             "Cross-check: BTC taker fills on 2025-05-25 and 2025-07-27 cluster at 4.50 / 4.32 / 4.00 / 3.00 / 1.68 bps "
             "and maker fills at 1.50 / 1.20 / -0.1 / -0.2 / -0.3 bps of notional (fee minus builderFee), consistent "
             "with the v3 table incl. referral (-4%) and staking discounts. These are other accounts' fills and only "
             "support the hypothesis; they do not set a universal rate.\n")

    L.append("## 6. Transfer, disk, time, cost\n")
    tot_read = sum((ex[s].get("bytes_read") or 0) for s in ex)
    L.append(f"- Pre-run estimate: {est.get('total_gb')} GB compressed, ~${est.get('cost_usd_estimate', {}).get('transfer_out_internet_at_0.09_per_GB')} "
             f"egress at list price (uncertain: free tier/region/discounts not verified).")
    L.append(f"- Bytes read by the last run of each extractor (resumed runs count only their own reads): "
             + ", ".join(f"{s}={(ex[s].get('bytes_read') or 0) / 1e9:.1f} GB" for s in ex)
             + f"; total {tot_read / 1e9:.1f} GB. Pilot reads (~3 GB) are additional.")
    L.append(f"- Elapsed per extractor (s): " + ", ".join(f"{s}={ex[s].get('elapsed_s')}" for s in ex))
    L.append(f"- Local disk: {st['disk_gb']}; free {st['free_gb']} GB. No temporary files on disk "
             "(decompression in memory).")
    L.append("- AWS-side storage/compute: none created.\n")

    L.append("## 7. PowerShell commands\n")
    L.append("```powershell\ncd D:\\Cloud\\filips19\\github\\TrilevelOptTrader\n$env:PYTHONPATH = \"$PWD\\src\"\n"
             "$py = \".\\.venv\\Scripts\\python.exe\"\n"
             "# diagnostics (STS, S3 list/get per source, public API)\n& $py -m hlhist diagnose\n"
             "aws sts get-caller-identity --profile hyperliquid-agent\n"
             "# full run / resume (skips committed files), detached:\n"
             "Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\\run_full.ps1','-Workers','16' "
             "-WindowStyle Hidden -RedirectStandardOutput logs\\run_full.out.log -RedirectStandardError logs\\run_full.err.log\n"
             "# tail update (re-list node_fills_by_block, fetch new hours, rebuild changed days):\n"
             "powershell -ExecutionPolicy Bypass -File scripts\\run_full.ps1 -Update\n"
             "# reprocess source files whose ETag/size changed\n& $py -m hlhist trades --source node_fills_by_block --reprocess-changed\n"
             "# single steps\n& $py -m hlhist funding\n& $py -m hlhist bars --start 2025-08-01 --end 2025-09-01\n"
             "# validation\n& $py -m pytest -q\n& $py -m hlhist overlap\n& $py -m hlhist candles-check\n"
             "# status\n& $py -m hlhist status\nGet-Content logs\\run_full.status\nGet-Content logs\\trades.log -Tail 5\n"
             "& $py -m hlhist report\n```\n")
    atomic_write_text("\n".join(L) + "\n", REPORT)
    log.info("wrote %s", REPORT)
    return 0
