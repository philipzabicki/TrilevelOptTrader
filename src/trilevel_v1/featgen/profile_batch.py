"""One-pass RP generator for selector experiments. Keep the archived v5 engine unchanged."""
import numpy as np
from numba import njit

from . import gen3, profiles


@njit(cache=True, nogil=True)
def _run(op, hi, lo, cl, rows, supports, resistances, scales, windows, decays, pmin, pmax,
         size, neighbors, radius, eps, power, exponent, minimum):
    bins = len(supports[0])
    out = np.empty((len(rows), 7 * len(windows)))
    # Same scalar power as profiles._rp_run, independent of candle and horizon.
    weights = np.empty(min(max(windows) + 1, bins))
    for d in range(1, len(weights)):
        weights[d] = 1.0 / ((1.0 + float(d)) ** exponent)
    at = 0
    for i in range(len(cl)):
        emit = at < len(rows) and rows[at] == i
        valid = np.isfinite(op[i]) and np.isfinite(hi[i]) and np.isfinite(lo[i]) and np.isfinite(cl[i])
        ss, rs = profiles._rp_strengths(op[i], hi[i], lo[i], cl[i], eps, power, minimum)
        low = profiles._rp_bin(lo[i], pmin, pmax, size, bins)
        high = profiles._rp_bin(hi[i], pmin, pmax, size, bins)
        center = profiles._rp_bin(cl[i], pmin, pmax, size, bins)
        for j in range(len(windows)):
            sup, res = supports[j], resistances[j]
            scale = scales[j][0]
            if decays[j] != 1.0:
                scale *= decays[j]
            if scale < profiles._RENORM:
                for b in range(bins):
                    sup[b] *= scale
                    res[b] *= scale
                scale = 1.0
            scales[j][0] = scale
            offset = 7 * j
            if not valid:
                if emit:
                    out[at, offset:offset+7] = np.nan
                continue
            profiles._rp_kernel(sup, low, ss, neighbors, radius, eps, scale)
            profiles._rp_kernel(res, high, rs, neighbors, radius, eps, scale)
            if not emit:
                continue
            if center < 0:
                out[at, offset:offset+5] = 0.0
                out[at, offset+5:offset+7] = np.nan
                continue
            sb = rb = sa = ra = sc = rc = 0.0
            for b in range(max(0, center - windows[j]), center):
                d = center - b
                sv = sup[b] * scale * weights[d]
                sb += sv
                rb += res[b] * scale * weights[d]
                sc += float(d) * sv
            for b in range(center + 1, min(center + windows[j] + 1, bins)):
                d = b - center
                rv = res[b] * scale * weights[d]
                sa += sup[b] * scale * weights[d]
                ra += rv
                rc += float(d) * rv
            out[at, offset] = sb
            out[at, offset+1] = ra
            out[at, offset+2] = sa
            out[at, offset+3] = rb
            out[at, offset+4] = sb + rb - ra - sa
            out[at, offset+5] = sc / sb if sb > 0 else np.nan
            out[at, offset+6] = rc / ra if ra > 0 else np.nan
        if emit:
            at += 1
    return out


class ReactionBatch(gen3.ReactionProfile4):
    """All horizons of one parameter set share grid, wick strengths and distance weights."""

    def run(self, cols):
        return self.run_selected(cols, np.arange(len(cols["close"]), dtype=np.int64))

    def run_selected(self, cols, rows):
        """Update every minute, including gaps. Only omit unused output reductions."""
        n = len(cols["close"])
        if (rows.ndim != 1 or rows.dtype != np.int64 or
                (rows.size and (rows[0] < 0 or rows[-1] >= n or np.any(rows[1:] <= rows[:-1])))):
            raise ValueError("expected strictly increasing in-range int64 rows")
        if any(len(cols[k]) != n for k in ("open", "high", "low")):
            raise ValueError("OHLC lengths differ")
        first = self.parts[0]
        profiles._check_grid(cols, ("high", "low", "close"), first.pmax)
        return _run(*(np.ascontiguousarray(cols[k]) for k in ("open", "high", "low", "close")),
                    rows, tuple(g.sup for g in self.parts), tuple(g.res for g in self.parts),
                    tuple(g.scale for g in self.parts), tuple(g.lw for g in self.parts),
                    tuple(g.decay for g in self.parts), first.pmin, first.pmax, first.bsize,
                    first.nbf, first.radius, first.eps, first.wick_power, first.dist_power, first.min_strength)


def make(family, params):
    return ReactionBatch(params) if family == "RP" else gen3.make(family, params)
