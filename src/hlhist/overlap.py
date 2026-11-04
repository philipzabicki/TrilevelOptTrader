"""Compare trade sources on their overlapping windows (node_trades/node_fills on 2025-05-25,
node_fills/node_fills_by_block on 2025-07-27). Matching is on the multiset of
(time_ms, px, sz, sorted order ids); file order is compared for same-timestamp trades."""
from __future__ import annotations

import logging

import pandas as pd

from . import bars, config
from .io import atomic_write_json

log = logging.getLogger(__name__)


def _key(df: pd.DataFrame) -> pd.DataFrame:
    o0, o1 = df.oid0.astype("Int64"), df.oid1.astype("Int64")
    out = pd.DataFrame({"time_ms": df.time_ns // 1_000_000, "px": df.px, "sz": df.sz,
                        "oid_lo": pd.concat([o0, o1], axis=1).min(axis=1),
                        "oid_hi": pd.concat([o0, o1], axis=1).max(axis=1), "side": df.side})
    return out


def compare(a_src: str, b_src: str, t0: pd.Timestamp, t1: pd.Timestamp) -> dict:
    a = bars.load_trades(a_src, t0, t1).to_pandas()   # legacy pandas module (docs/performance_exceptions.md)
    b = bars.load_trades(b_src, t0, t1).to_pandas()
    res = {"a": a_src, "b": b_src, "window": [str(t0), str(t1)], "a_rows": len(a), "b_rows": len(b)}
    if a.empty or b.empty:
        res["note"] = "one side empty in window"
        return res
    # common window = where both sources actually have data
    lo = max(a.time_ns.min(), b.time_ns.min())
    hi = min(a.time_ns.max(), b.time_ns.max())
    a = a[(a.time_ns >= lo) & (a.time_ns <= hi)]
    b = b[(b.time_ns >= lo) & (b.time_ns <= hi)]
    ka, kb = _key(a), _key(b)
    cols = ["time_ms", "px", "sz", "oid_lo", "oid_hi"]
    ka["n"] = ka.groupby(cols).cumcount()
    kb["n"] = kb.groupby(cols).cumcount()
    m = ka.merge(kb, on=cols + ["n"], how="outer", indicator=True, suffixes=("_a", "_b"))
    both = m[m._merge == "both"]
    res.update({
        "common_window_utc": [str(pd.Timestamp(lo, tz="UTC")), str(pd.Timestamp(hi, tz="UTC"))],
        "a_in_common": len(ka), "b_in_common": len(kb), "matched": len(both),
        "only_a": int((m._merge == "left_only").sum()), "only_b": int((m._merge == "right_only").sum()),
        "side_mismatch": int((both.side_a != both.side_b).sum()),
        "only_a_sample": m[m._merge == "left_only"].head(5).astype(str).to_dict("records"),
        "only_b_sample": m[m._merge == "right_only"].head(5).astype(str).to_dict("records"),
    })
    # ms-truncation of ns timestamps: does fill time == floor(node_trades ns / 1e6)?
    if a_src == "node_trades":
        sub_ms = (a.time_ns % 1_000_000)
        res["a_ns_submillisecond_nonzero_frac"] = float((sub_ms != 0).mean())
    # ordering within identical ms: compare rank of matched trades in each file order
    a2 = a.assign(**{c: v.values for c, v in _key(a)[cols].items()})
    b2 = b.assign(**{c: v.values for c, v in _key(b)[cols].items()})
    a2["rank"] = a2.sort_values(["file_hour", "seq"]).groupby("time_ms").cumcount()
    b2["rank"] = b2.sort_values(["file_hour", "seq"]).groupby("time_ms").cumcount()
    a2["n"] = a2.groupby(cols).cumcount()
    b2["n"] = b2.groupby(cols).cumcount()
    j = a2.merge(b2, on=cols + ["n"], suffixes=("_a", "_b"))
    multi = j[j.groupby("time_ms")["rank_a"].transform("size") > 1]
    res["same_ms_trades_compared"] = len(multi)
    res["same_ms_order_disagreements"] = int((multi.rank_a != multi.rank_b).sum())
    return res


WINDOWS = [
    ("node_trades", "node_fills", "2025-05-25T13:00Z", "2025-05-25T16:00Z"),
    ("node_fills", "node_fills_by_block", "2025-07-27T07:00Z", "2025-07-27T10:00Z"),
]


def run(hours: int = 24) -> int:
    out = []
    for a, b, t0, t1 in WINDOWS:
        r = compare(a, b, pd.Timestamp(t0), pd.Timestamp(t1))
        log.info("overlap %s vs %s: %s", a, b, {k: v for k, v in r.items() if "sample" not in k})
        out.append(r)
    atomic_write_json(out, config.manifests_dir() / "overlap_check.json")
    return 0
