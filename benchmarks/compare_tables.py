"""Compare CSV tables of two report runs: text cells exactly, numeric cells by max relative error.

    python benchmarks/compare_tables.py <dir_a> <dir_b> [--rel 1e-12]

Pre-declared criterion (docs/PERFORMANCE.md): identical shape, headers, text cells and null masks;
numeric cells max relative error <= 1e-12 (float sums whose summation order is backend-specific)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--rel", type=float, default=1e-12)
    a = ap.parse_args()
    res = {}
    ok = True
    for fa in sorted(Path(a.a).glob("*.csv")):
        fb = Path(a.b) / fa.name
        x = pl.read_csv(fa, infer_schema_length=0)   # all text: compare cell by cell
        y = pl.read_csv(fb, infer_schema_length=0)
        r = {"shape_equal": x.shape == y.shape and x.columns == y.columns, "cells_differ": 0, "max_rel": 0.0}
        if r["shape_equal"]:
            for c in x.columns:
                for u, v in zip(x[c].to_list(), y[c].to_list()):
                    if u == v:
                        continue
                    r["cells_differ"] += 1
                    try:
                        fu, fv = float(u), float(v)
                        r["max_rel"] = max(r["max_rel"], abs(fu - fv) / max(abs(fu), 1e-300))
                    except (TypeError, ValueError):
                        r["max_rel"] = float("inf")
        r["ok"] = r["shape_equal"] and r["max_rel"] <= a.rel
        ok &= r["ok"]
        res[fa.name] = r
    print(json.dumps({"tables": res, "rel_tol": a.rel, "equal_within_tol": ok}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
