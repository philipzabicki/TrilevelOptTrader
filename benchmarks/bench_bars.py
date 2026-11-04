"""Build bars for a day range into a scratch directory (never the promoted dataset).

    python benchmarks/bench_bars.py --start 2025-10-08 --end 2025-10-15 --out <dir> [--workers N]

Works with any source tree on PYTHONPATH (current code or a baseline worktree), so the same command
measures both. Compare outputs with benchmarks/compare_bars.py."""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from hlhist import bars


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    return bars.run(a.start, a.end, force=True, out_root=out, workers=a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
