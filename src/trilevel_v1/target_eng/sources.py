"""Existing teacher position paths as sources of change moments (contract §4). Read-only; nothing is solved here.

The file-selection layer addresses a teacher by its id (provenance only). It returns the trade list, the file
sha256 and the code key / status of the stored reference. It never returns f, K, h_min, epsilon, budgets or
masks: those are not inputs of target engineering. No reference is regenerated when one is missing."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from ..students import common as C

NS_MIN = 60_000_000_000
SOURCE_REFERENCE_POLICY = {
    "kind": "exact mtm_v2 optimum of the stored teacher (oracle_budget.solve_family via students/teacher.reference)",
    "arithmetic": "lot-rounded q, dated fee, settlement minutes and fee-uncertain minutes NOT executable (market.horizon exe)",
    "role": "source of change moments only; its score is NOT reused (the base schedule is re-scored by the new policy)",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _trades_of(df: pl.DataFrame):
    from ..oracle_budget import _trades
    return _trades(list(zip(df["entry_idx"].to_list(), df["exit_idx"].to_list(), df["side"].to_list(),
                            df["terminal"].to_list())))


def development_source(cfg: dict, oracle: str) -> dict:
    """Development path [history start, 2026-08-01) of `oracle` exactly as used by the finished refit campaign
    (oracles/<id>/references.json or control.json -> development_reference)."""
    t0 = time.perf_counter()
    run = C.ROOT / cfg["sources"]["refit_run"]
    od = run / "oracles" / oracle
    fr, fc = od / "references.json", od / "control.json"
    if fr.exists():
        d = json.loads(fr.read_text())["development_reference"]
        src, key, status = d["source"], d.get("key"), d.get("status")
    elif fc.exists():
        d = json.loads(fc.read_text())
        src, key, status = d.get("development_reference"), None, "CONTROL"
        if not src:
            raise FileNotFoundError(f"{oracle}: control without a development reference path")
    else:
        raise FileNotFoundError(f"{oracle}: no development reference in {od} (not regenerated)")
    if key is not None and key != cfg["sources"]["teacher_key"]:
        raise RuntimeError(f"{oracle}: reference code key {key} != {cfg['sources']['teacher_key']}")
    if status not in ("EXACT", "TRIVIAL_FLAT", "CONTROL"):
        raise RuntimeError(f"{oracle}: reference status {status}")
    p = C.ROOT / src
    sha = sha256_file(p)
    tr = _trades_of(pl.read_parquet(p))
    return {"oracle_id": oracle, "range": "development", "range_ns": [C.iso_to_ns(cfg["periods"]["history_start"]),
                                                                      C.iso_to_ns(cfg["periods"]["holdout_start"])],
            "source": src.replace("\\", "/"), "source_sha256": sha, "teacher_code_key": key, "source_status": status,
            "n_trades": int(len(tr)), "trades": tr, "source_reference_policy": SOURCE_REFERENCE_POLICY,
            "seconds": time.perf_counter() - t0}


def fold_source(cfg: dict, oracle: str, kind: str, a_ns: int, b_ns: int) -> dict | None:
    """A cached expanding fold path (train prefix / validation block) of `oracle` on [a_ns, b_ns): its future ends at
    b_ns. None when not cached (never computed here)."""
    nm = f"{kind}_{C.ns_iso(a_ns).replace(':', '').replace('-', '')}_{C.ns_iso(b_ns).replace(':', '').replace('-', '')}"
    rd = C.ROOT / cfg["sources"]["fold_cache"]
    fj, fp = rd / f"ref_{nm}_{oracle}.json", rd / f"ref_{nm}_{oracle}.parquet"
    if not (fj.exists() and fp.exists()):
        return None
    r = json.loads(fj.read_text())
    if r.get("key") != cfg["sources"]["teacher_key"] or not r.get("complete"):
        return None
    return {"oracle_id": oracle, "range": kind, "range_ns": [int(a_ns), int(b_ns)],
            "source": str(fp.relative_to(C.ROOT)).replace("\\", "/"), "source_sha256": sha256_file(fp),
            "teacher_code_key": r["key"], "source_status": r["status"], "trades": _trades_of(pl.read_parquet(fp)),
            "n_trades": int(r["n_trades"]), "source_reference_policy": SOURCE_REFERENCE_POLICY}


class DevMarket:
    """Development market slice (rows of [history start, 2026-08-01)), the same data hash as the targets / v2
    teacher calibration grid; the terminal minute L is the one of the source paths' period (old horizon)."""

    def __init__(self, cfg: dict):
        from .. import oracle_common as oc
        from ..market import horizon, load_frozen
        from ..students.teacher import CAL_DATA_HASH
        t0 = time.perf_counter()
        P = cfg["periods"]
        m_full = load_frozen()
        s, e = C.iso_to_ns(P["history_start"]), C.iso_to_ns(P["holdout_start"])
        i0, i1 = m_full.index_of(s), m_full.index_of(e)
        self.m = m_full.slice(i0, i1)
        del m_full
        self.t_load = time.perf_counter() - t0
        if oc.data_hash(self.m) != CAL_DATA_HASH:
            raise RuntimeError("development data hash differs from the targets / registry")
        if int(self.m.t_ns[0]) != s or int(self.m.t_ns[-1]) + NS_MIN != e:
            raise RuntimeError("development bounds")
        self.data_hash = CAL_DATA_HASH
        self.n = len(self.m)
        self.L = int(horizon(self.m).L)        # terminal minute the source paths were valued at
        self.seconds = time.perf_counter() - t0

    def slice(self, a: int, b: int):
        from ..market import horizon
        m = self.m.slice(a, b)
        return m, int(horizon(m).L)
