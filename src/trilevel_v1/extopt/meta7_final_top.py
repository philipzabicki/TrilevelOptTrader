"""Meta-study v7: the v6 final check on the top N instead of the planned top 5.

    python -m trilevel_v1.extopt.meta7_final_top N

User 2026-12-15 18:53 Warsaw: the top 3 on the extra seeds. A separate module, because meta7.py is hashed into the
saved study plan. The plan keeps final.top 5; only the ranking seen by the v6 final() is cut to N, so the plan key,
the seeds (search 37, 38 + extra 39, 40, 41) and the value rule do not change. A later full --final reuses the seed
runs computed here."""
from __future__ import annotations

import sys

from . import meta6 as B
from . import meta7


def final_top(n: int) -> int:
    meta7.configure()
    top = int(meta7.own()["final"]["top"])
    if not 1 <= n <= top:
        raise ValueError(f"N must be in 1..{top}")
    orig = B.ranked
    B.ranked = lambda led: orig(led)[:n]
    try:
        B.final()
    finally:
        B.ranked = orig
    return 0


if __name__ == "__main__":
    raise SystemExit(final_top(int(sys.argv[1])))
