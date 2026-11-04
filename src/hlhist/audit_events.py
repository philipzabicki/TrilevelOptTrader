"""Impact of the event classification on the whole history: v1 audit bars (all trades) vs the v2
market bars, event counts by class and source, consistency of volume/count after excluding off-book
events, and reproducible evidence rows for every minute where own bars differ from the API.

Output: manifests/audit_events.json, audit/evidence_api_mismatch.parquet, audit/v1_v2_diff_top.parquet"""
from __future__ import annotations

import json
import logging
from collections import Counter

import numpy as np
import pandas as pd

from . import bars, config, parsers
from .pandas_compat import load_bars_pandas  # legacy pandas module (docs/performance_exceptions.md)
from .io import atomic_write_json, atomic_write_parquet

log = logging.getLogger(__name__)


def _root():
    staged = bars.build_dir(bars.dataset_version())
    return staged if staged.exists() else bars.current_root()


def sidecar_class_stats() -> dict:
    """Event classes, raw markers and backstop counterparties summed over all v2 sidecars."""
    out = {}
    for s in config.TRADE_SOURCES:
        cls, basis, markers, cp = Counter(), Counter(), Counter(), Counter()
        files = versions = 0
        vset = Counter()
        for js in config.trades_dir(s).glob("date=*/*.json"):
            sc = json.loads(js.read_text())
            files += 1
            vset[sc.get("parser_version")] += 1
            st = sc["stats"]
            cls.update(st.get("event_class_counts", {}))
            basis.update(st.get("class_basis_counts", {}))
            markers.update(st.get("raw_marker_counts", {}))
            cp.update(st.get("backstop_counterparties", {}))
        # extraction-time classes (classifier 2.0); apply later rule changes visible in the raw markers
        moved = markers.get("trade_dir_override=NetChildVaultPositions", 0) if s == "node_trades" else 0
        if moved:
            cls["unknown"] -= moved
            cls["vault_netting"] += moved
        out[s] = {"files": files, "parser_versions": dict(vset), "event_class_counts": dict(cls),
                  "reclassified_at_load": {"NetChildVaultPositions->vault_netting": moved},
                  "class_basis_counts": dict(basis), "raw_marker_counts": dict(markers),
                  "backstop_counterparties": dict(cp.most_common(10))}
    return out


def v1_v2_impact(v2: pd.DataFrame, v1: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    j = v2.merge(v1, on="minute_start", suffixes=("", "_v1"))
    both = j[(j.status == "trades") & (j.status_v1 == "trades")]
    res = {"minutes_compared": int(len(j)), "minutes_both_trades": int(len(both))}
    diffs = {}
    for k in ("open", "high", "low", "close"):
        d = (both[f"{k}_e8"].astype("float64") - both[f"{k}_e8_v1"].astype("float64")) / 1e8
        nz = d[d != 0].abs()
        diffs[k] = {"minutes_changed": int(len(nz)),
                    "abs_diff_quantiles_of_changed": {q: float(nz.quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)} if len(nz) else {},
                    "rel_diff_max": float((nz / (both.loc[nz.index, f"{k}_e8_v1"].astype("float64") / 1e8)).max()) if len(nz) else 0.0}
    res["ohlc_change_v1_to_v2"] = diffs
    changed = np.zeros(len(both), bool)
    for k in ("open", "high", "low", "close"):
        changed |= (both[f"{k}_e8"] != both[f"{k}_e8_v1"]).values
    res["minutes_with_any_ohlc_change"] = int(changed.sum())
    # consistency: v1 included every trade once (maker/taker merged), v2 excludes only off-book events
    vol_gap = (j["volume_btc_e8_v1"].fillna(0).astype("int64") - j["volume_btc_e8"].fillna(0).astype("int64")
               - j["offbook_volume_btc_e8"].astype("int64"))
    cnt_gap = (j["trade_count_v1"].fillna(0).astype("int64") - j["trade_count"].fillna(0).astype("int64")
               - j["n_offbook"].astype("int64"))
    same_src = j["source"].astype(str) == j["source_v1"].astype(str)
    res["consistency"] = {
        "minutes_volume_v1_minus_v2_ne_offbook": int((vol_gap[same_src] != 0).sum()),
        "minutes_count_v1_minus_v2_ne_offbook": int((cnt_gap[same_src] != 0).sum()),
        "minutes_with_different_source_assignment": int((~same_src).sum()),
        "note": "zero means: after maker/taker merge and dedup both versions saw exactly the same trades; "
                "v2 removed only the off-book events"}
    j2 = both.assign(max_abs_ohlc_change=np.max(np.abs(np.stack(
        [(both[f"{k}_e8"].astype("float64") - both[f"{k}_e8_v1"].astype("float64")) / 1e8
         for k in ("open", "high", "low", "close")])), axis=0))
    top = j2.sort_values("max_abs_ohlc_change", ascending=False).head(25)
    cols = ["minute_start", "source", "open", "open_v1", "high", "high_v1", "low", "low_v1", "close", "close_v1",
            "volume_btc", "volume_btc_v1", "n_offbook", "n_backstop_transfer", "n_adl", "n_vault_netting",
            "max_abs_ohlc_change"]
    return res, top[cols]


def evidence_for_minutes(minutes: list[pd.Timestamp], api: pd.DataFrame) -> pd.DataFrame:
    """For each minute: the trades at the own extreme/close prices with their class and source key."""
    rows = []
    a = api.set_index("minute_start")
    for m in minutes:
        for source in config.TRADE_SOURCES:
            tr = bars.load_trades(source, m, m + pd.Timedelta(minutes=1))
            if tr.is_empty():
                continue
            tr, _ = bars.dedup(tr, source)
            tr = bars.order_trades(tr, source).to_pandas()   # legacy pandas module (docs/performance_exceptions.md)
            main = tr[tr.event_class.isin(bars.MAIN_CLASSES)]
            if main.empty:
                continue
            ext = {"high": main.px_e8.max(), "low": main.px_e8.min(), "close": main.px_e8.iloc[-1],
                   "open": main.px_e8.iloc[0]}
            sel = tr[tr.px_e8.isin(set(ext.values())) | ~tr.event_class.isin(parsers.BOOK_CLASSES)]
            for r in sel.itertuples():
                hour = pd.Timestamp(r.file_hour)
                rows.append({"minute_start": m, "source": source,
                             "s3_key": f"{source}/hourly/{hour:%Y%m%d}/{hour.hour}.lz4",
                             "tid": r.tid, "block_number": r.block_number, "time_ns": r.time_ns, "px": r.px, "sz": r.sz,
                             "side": r.side, "event_class": r.event_class, "class_basis": r.class_basis,
                             "liq_method": r.liq_method, "liq_mark_px": r.liq_mark_px,
                             "own_extreme": ",".join(k for k, v in ext.items() if v == r.px_e8),
                             "api_o": a.loc[m, "o"] if m in a.index else None, "api_h": a.loc[m, "h"] if m in a.index else None,
                             "api_l": a.loc[m, "l"] if m in a.index else None, "api_c": a.loc[m, "c"] if m in a.index else None})
            break
    return pd.DataFrame(rows)


def run() -> int:
    from . import candles_check
    root = _root()
    v2 = load_bars_pandas(root=root)
    v1 = load_bars_pandas(root=config.ohlcv_v1_dir())
    res = {"v2_root": str(root), "dataset_version": bars.dataset_version(), "sidecars": sidecar_class_stats()}
    res["v2_event_counts"] = {c: int(v2[c].sum()) for c in bars.COUNT_COLUMNS}
    res["v2_minutes_with_offbook"] = int((v2.n_offbook > 0).sum())
    res["v2_minutes_offbook_changes_ohlc"] = int(v2.offbook_changes_ohlc.sum())
    res["v2_minutes_with_liq_book"] = int((v2.n_liq_book > 0).sum())
    res["v2_minutes_unknown_class"] = int((v2.n_unknown_class > 0).sum())
    res["v2_minutes_classification_uncertain"] = int(v2.classification_uncertain.sum())
    res["v2_quality_counts"] = v2.quality.value_counts().to_dict()
    res["v2_quality_by_source"] = v2.groupby(v2.source.astype(str)).quality.value_counts().unstack(fill_value=0).to_dict("index")
    imp, top = v1_v2_impact(v2, v1)
    res["v1_vs_v2"] = imp
    atomic_write_parquet(top, config.DATA_ROOT / "audit" / "v1_v2_diff_top.parquet")
    api = candles_check.load_api_snapshots()
    if len(api):
        own = v2[v2.minute_start >= api.minute_start.min()]
        chk = candles_check.compare(own, api)
        mm = sorted({pd.Timestamp(r["minute_start"]) for r in chk.get("mismatch_minutes", [])})
        ev = evidence_for_minutes(mm, api)
        atomic_write_parquet(ev, config.DATA_ROOT / "audit" / "evidence_api_mismatch.parquet")
        res["api_mismatch_minutes_main"] = len(mm)
        res["api_mismatch_evidence_rows"] = int(len(ev))
        if len(ev):
            res["api_mismatch_minutes_explained_by_liq_book"] = int(
                ev[ev.event_class == parsers.LIQ_BOOK].minute_start.nunique())
    atomic_write_json(res, config.manifests_dir() / "audit_events.json")
    log.info("audit-events: %s", {k: v for k, v in res.items() if k not in ("sidecars", "v1_vs_v2")})
    return 0
