"""Compare two control-backtest result directories (ledger, minute paths, funding reference) exactly.

    python benchmarks/compare_control_backtest.py <dir_a> <dir_b>

Criterion fixed before the comparison: identical values (incl. null/NaN masks), dtypes, column order
and row order in every Parquet output; the manifests must agree on summary, analytic check, ledger
digest and accounting verdict (timestamps of the run are ignored)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

FILES = ["ledger.parquet", "funding_reference.parquet", "equity_path_FLAT.parquet", "equity_path_HOLD_LONG.parquet",
         "equity_path_HOLD_SHORT.parquet"]
MANIFEST_KEYS = ["summary", "analytic_check", "ledger_digest", "ledger_digest_rerun", "accounting_check_passed",
                 "path_identity_max_abs", "crash_week", "window", "config"]


def main() -> int:
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    bad = []
    for f in FILES:
        try:
            assert_frame_equal(pl.read_parquet(a / f), pl.read_parquet(b / f), check_exact=True)
        except AssertionError as e:
            bad.append(f"{f}: {str(e)[:300]}")
    ma, mb = (json.loads((d / "manifest.json").read_text()) for d in (a, b))
    for k in MANIFEST_KEYS:
        if ma.get(k) != mb.get(k):
            bad.append(f"manifest {k} differs")
    print(json.dumps({"files": FILES, "mismatches": bad, "equal": not bad}, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
