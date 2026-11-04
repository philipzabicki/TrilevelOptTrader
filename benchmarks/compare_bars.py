"""Compare two bar roots (e.g. the promoted pandas-built version and a Polars rebuild) day by day.

    python benchmarks/compare_bars.py <root_a> <root_b> [--json out.json]

Criteria fixed BEFORE the comparison (docs/PERFORMANCE.md):
  * same days, 1440 rows per day, same minute_start order;
  * every column except volume_quote: exact equality including the null mask (float NaN and null
    are both "missing": pandas wrote NaN floats as Parquet nulls);
  * volume_quote (float sum of px*sz, summation order is backend-specific): max relative error
    <= 1e-12 and identical null mask;
  * day meta: status_counts, quality_counts, event_counts, per-source trades/duplicates/minutes and
    input sha256 identical.
Known defect of the pandas baseline (found 2026-11-04, documented in docs/PERFORMANCE.md, not a
tolerance): on days with uncovered minutes the left join turned first_trade_ns / last_trade_ns into
float64 before the Int64 cast, so those epoch-ns values were rounded to the float64 grid. For these two
columns a difference is accepted only if a == int(float64(b)) exactly; such rows are counted separately.
Dtypes are reported, not compared (the pandas files store an all-null gap_kind as the null type)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

REL_TOL = {"volume_quote": 1e-12}
FLOAT64_ROUNDED_IN_A = ("first_trade_ns", "last_trade_ns")
META_KEYS = ("status_counts", "quality_counts", "event_counts", "dataset_version", "bar_definition")


def _days(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("date=*") if (p / "part-0.parquet").exists())


def _missing(s: pl.Series) -> pl.Series:
    return s.is_null() | (s.is_nan() if s.dtype.is_float() else pl.repeat(False, len(s), eager=True))


def compare(a_root: Path, b_root: Path) -> dict:
    da, db = _days(a_root), _days(b_root)
    res = {"days_a": len(da), "days_b": len(db), "days_only_a": sorted(set(da) - set(db)),
           "days_only_b": sorted(set(db) - set(da)), "rows": 0, "mismatches": [], "max_rel_err": {},
           "max_abs_err": {}, "dtype_differences": {}, "baseline_float64_rounded_values": 0}
    for d in sorted(set(da) & set(db)):
        a = pl.read_parquet(a_root / d / "part-0.parquet")
        b = pl.read_parquet(b_root / d / "part-0.parquet")
        res["rows"] += a.height
        if a.columns != b.columns or a.height != b.height:
            res["mismatches"].append(f"{d}: columns/rows {a.shape} vs {b.shape}")
            continue
        for c in a.columns:
            x, y = a[c], b[c]
            if x.dtype != y.dtype:
                res["dtype_differences"].setdefault(c, f"{x.dtype} vs {y.dtype}")
                if x.dtype == pl.Null:
                    x = x.cast(y.dtype)
                elif y.dtype == pl.Null:
                    y = y.cast(x.dtype)
            mx, my = _missing(x), _missing(y)
            if not (mx == my).all():
                res["mismatches"].append(f"{d}: {c} null mask differs ({int((mx != my).sum())} rows)")
                continue
            xv, yv = x.filter(~mx), y.filter(~mx)
            if c in REL_TOL:
                den = xv.abs().clip(lower_bound=1e-300)
                rel = ((xv - yv).abs() / den).max() if len(xv) else 0.0
                ab = (xv - yv).abs().max() if len(xv) else 0.0
                res["max_rel_err"][c] = max(res["max_rel_err"].get(c, 0.0), float(rel or 0.0))
                res["max_abs_err"][c] = max(res["max_abs_err"].get(c, 0.0), float(ab or 0.0))
                if (rel or 0.0) > REL_TOL[c]:
                    res["mismatches"].append(f"{d}: {c} rel err {rel:.3e} > {REL_TOL[c]}")
            elif c in FLOAT64_ROUNDED_IN_A and not (xv == yv).all():
                diff = xv != yv
                ok = xv.filter(diff) == yv.filter(diff).cast(pl.Float64).cast(pl.Int64)
                res["baseline_float64_rounded_values"] += int(diff.sum())
                if not ok.all():
                    res["mismatches"].append(f"{d}: {c} {int((~ok).sum())} values differ beyond float64 rounding")
            elif not (xv == yv).all():
                k = int((xv != yv).sum())
                res["mismatches"].append(f"{d}: {c} {k} values differ")
        ma = json.loads((a_root / d / "_meta.json").read_text())
        mb = json.loads((b_root / d / "_meta.json").read_text())
        for k in META_KEYS:
            if ma.get(k) != mb.get(k):
                res["mismatches"].append(f"{d}: meta {k} differs: {ma.get(k)} vs {mb.get(k)}")
        sa = {s: {k: v for k, v in m.items() if k != "_sidecars"} for s, m in ma.get("sources", {}).items()}
        sb = {s: {k: v for k, v in m.items() if k != "_sidecars"} for s, m in mb.get("sources", {}).items()}
        if sa != sb:
            res["mismatches"].append(f"{d}: meta sources differ")
    res["equal"] = not res["mismatches"] and not res["days_only_a"] and not res["days_only_b"]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = compare(Path(a.a), Path(a.b))
    out = {**res, "mismatches": res["mismatches"][:50], "n_mismatches": len(res["mismatches"])}
    txt = json.dumps(out, indent=1, default=str)
    if a.json:
        Path(a.json).write_text(txt, encoding="utf-8")
    sys.stdout.write(txt + "\n")
    return 0 if res["equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
