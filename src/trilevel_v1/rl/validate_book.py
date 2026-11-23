"""Fidelity of the historical L2 book replay (no agent orders).

For every pair of consecutive l2Book snapshots (k, k+1) the engine starts from snapshot k, applies the
historical trades in (t_k, t_k+1] with its own book rule and is compared with the independent snapshot k+1.
A "static" baseline (snapshot k carried forward) shows how much the trade updates add. L2 has no adds or
cancels between snapshots and no order identities, so a residual error is expected; this measures it.

    python -m trilevel_v1.rl.validate_book --fragment btc_20260701
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

import hlsim
from hlhist.io import atomic_write_json, atomic_write_parquet

from . import data as rldata


def run(fragment: str, cmp_levels: int = 5) -> dict:
    arrays, meta = rldata.load_fragment(fragment)
    m = hlsim.HlMarket(arrays, meta)
    v = {k: np.asarray(x) for k, x in hlsim.validate_l2(m, cmp_levels).items()}
    df = pl.DataFrame(v)
    out_dir = rldata.RL_ROOT / "fragments" / fragment / "validation"
    atomic_write_parquet(df, out_dir / f"l2_replay_levels{cmp_levels}.parquet")
    gap = v["gap_ns"] / 1e9
    normal = gap <= 30.0
    has_tr = v["n_trades"] > 0

    def frac(x):
        return float(np.mean(x)) if len(x) else float("nan")

    def stats(sel):
        bb = v["pred_bid"][sel] == v["act_bid"][sel]
        ba = v["pred_ask"][sel] == v["act_ask"][sel]
        err, err0, depth = v["abs_err"][sel], v["abs_err_static"][sel], v["act_depth"][sel]
        vx, vu = v["vol_explained"][sel].sum(), v["vol_unexplained"][sel].sum()
        return {"pairs": int(sel.sum()),
                "best_bid_exact": frac(bb), "best_ask_exact": frac(ba), "both_best_exact": frac(bb & ba),
                "rel_level_error_engine": float(err.sum() / max(depth.sum(), 1)),
                "rel_level_error_static": float(err0.sum() / max(depth.sum(), 1)),
                "pairs_engine_better": frac(err < err0), "pairs_engine_worse": frac(err > err0),
                "trade_volume_btc": float((vx + vu) / rldata.SZ_SCALE),
                "volume_at_shown_level_share": float(vx / max(vx + vu, 1))}

    summary = {"fragment": fragment, "meta_sha256": meta["sha256"], "cmp_levels": cmp_levels,
               "all": stats(np.ones(len(gap), bool)),
               "gap_le_30s_with_trades": stats(normal & has_tr),
               "gap_gt_30s": stats(~normal),
               "snapshot_gap_s": {"median": float(np.median(gap)), "p99": float(np.quantile(gap, 0.99)),
                                  "max": float(gap.max()), "n_gt_30s": int((~normal).sum())},
               "notes": ["rel_level_error = sum |pred - actual| over the first cmp_levels actual levels per side "
                         "(+ phantom levels inside the actual spread) / actual depth on those levels",
                         "volume_at_shown_level_share = trade volume printed at a price that the running book "
                         "showed with at least that size; the rest came from liquidity added after the snapshot "
                         "or deeper than 20 levels",
                         "queue-position accuracy cannot be validated on L2 (requires L4): MISSING"]}
    atomic_write_json(summary, out_dir / f"l2_replay_levels{cmp_levels}_summary.json")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.validate_book")
    ap.add_argument("--fragment", required=True)
    ap.add_argument("--levels", type=int, default=5)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.fragment, a.levels), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
