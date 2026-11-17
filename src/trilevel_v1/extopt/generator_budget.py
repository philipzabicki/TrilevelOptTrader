"""Integer largest-remainder allocation in the frozen generator order."""
from __future__ import annotations

from numbers import Integral

WEIGHTS = {"RP": 170, "VP": 320, "ADX": 630, "MACD": 1000, "CHAIKIN": 1180,
           "KC": 1200, "BB": 1200, "STOCH": 1290, "MA": 1460}


def allocate(total: int) -> dict[str, int]:
    if isinstance(total, bool) or not isinstance(total, Integral) or total < 0:
        raise ValueError("generator budget must be a nonnegative integer")
    denom = sum(WEIGHTS.values())
    out = {k: int(total) * w // denom for k, w in WEIGHTS.items()}
    order = sorted(WEIGHTS, key=lambda k: -(int(total) * WEIGHTS[k] % denom))
    for k in order[:int(total) - sum(out.values())]:
        out[k] += 1
    return out
