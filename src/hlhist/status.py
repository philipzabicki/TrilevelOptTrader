"""Collect pipeline status from manifests (used by `status` and `report`)."""
from __future__ import annotations

import json
from pathlib import Path

from . import bars, config
from .io import free_gb


def _j(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None


def dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.exists() else 0.0


def collect() -> dict:
    md = config.manifests_dir()
    st = {"data_root": str(config.DATA_ROOT), "free_gb": round(free_gb(config.DATA_ROOT), 1)}
    run_status = config.logs_dir() / "run_full.status"
    st["run_full"] = run_status.read_text(encoding="utf-8-sig").strip() if run_status.exists() else None
    for s in list(config.TRADE_SOURCES) + ["asset_ctxs"]:
        e = _j(md / f"extract_status_{s}.json")
        if e:
            e.setdefault("bytes_read", e.get("bytes_read_this_run"))
            st[f"extract_{s}"] = {k: e.get(k) for k in ["state", "files_in_range", "files_todo", "done", "bytes_read",
                                                          "last_committed", "mb_per_s", "eta_h", "errors",
                                                          "started_at", "finished_at", "elapsed_s"]}
    st["funding"] = {k: v for k, v in (_j(md / "funding_summary.json") or {}).items() if k != "irregular_intervals"}
    cc = _j(md / "candles_check.json") or {}
    st["candles_check"] = {k: {kk: vv for kk, vv in v.items() if kk != "mismatch_minutes"}
                           for k, v in (cc.get("variants") or {}).items()}
    st["bars_version"] = (bars.read_pointer().get("ohlcv_1m") or {}).get("current")
    st["bars_code_version"] = bars.dataset_version()
    rb = config.logs_dir() / "rebuild_v2.status"
    st["rebuild_v2"] = rb.read_text(encoding="utf-8-sig").strip() if rb.exists() else None
    st["disk_gb"] = {"trades_v1_audit": round(dir_size_gb(config.btc_dir() / config.TRADES_LAYOUT_V1), 2),
                     "trades_v2": round(dir_size_gb(config.btc_dir() / config.TRADES_LAYOUT), 2),
                     "ohlcv_1m_v1_audit": round(dir_size_gb(config.ohlcv_v1_dir()), 2),
                     "ohlcv_1m_market": round(dir_size_gb(config.ohlcv_market_root()), 2),
                     "oracle": round(dir_size_gb(config.btc_dir() / "oracle"), 2),
                     "funding": round(dir_size_gb(config.btc_dir() / "funding_events"), 3)}
    return st
