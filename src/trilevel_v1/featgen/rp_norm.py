"""Stationary normalization variants for ReactionProfile horizon `all` (experimental `rp-2.2` candidate).

Keeps `profiles.py` (`rp-2.1`) and archived runs completely untouched. Horizons `short`,
`medium`, `long` are bit-identical to `ReactionBatch` (`rp-2.1`). Only the non-decaying
`all` horizon (`decay == 1.0`) is transformed using strictly causal, O(1)-state normalizers:
  - `global_plus_local_imb`: [sb, ra, sa, rb] / (total_mass + eps), imbalance / (local_tot + eps)
  - `global_share`:          [sb, ra, sa, rb, imbalance] / (total_mass + eps)
  - `local_share`:           [sb, ra, sa, rb, imbalance] / (local_tot + eps)
  - `no_all`:                omits the 7 `all`-horizon columns (21 stationary columns only)
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from numba import njit

from . import gen3, profile_batch, profiles

RP_V2_SEMANTICS = "rp-2.2"
RP4_V2_SEMANTICS = f"rp4-3.1({RP_V2_SEMANTICS})"
RP_V2_MODE = "global_plus_local_imb"

VALID_MODES = ("global_plus_local_imb", "global_share", "local_share", "no_all")
MODE_CODE = {"global_plus_local_imb": 1, "global_share": 2, "local_share": 3}


@njit(cache=True, nogil=True)
def _rp_all_norm_run(sup, res, total_mass_state, op, hi, lo, cl, pmin, pmax, bsize, nbf, radius,
                     eps, wick_power, dist_power, lw, min_strength, mode_code, out):
    """Causal stateful kernel for normalized RP horizon `all` (bit-identical chunk continuation)."""
    bins = sup.shape[0]
    weights = np.empty(min(lw + 1, bins), dtype=np.float64)
    for d in range(1, len(weights)):
        weights[d] = 1.0 / ((1.0 + float(d)) ** dist_power)

    total_mass = total_mass_state[0]
    for i in range(cl.shape[0]):
        ss, rs = profiles._rp_strengths(op[i], hi[i], lo[i], cl[i], eps, wick_power, min_strength)
        valid = np.isfinite(op[i]) and np.isfinite(hi[i]) and np.isfinite(lo[i]) and np.isfinite(cl[i])
        if valid:
            c_lo = profiles._rp_bin(lo[i], pmin, pmax, bsize, bins)
            if c_lo >= 0 and ss > 0.0 and np.isfinite(ss):
                for k in range(-radius, radius + 1):
                    t = c_lo + k
                    if 0 <= t < bins:
                        d = abs(k)
                        w = (1.0 if d == 0 else 0.0) if nbf <= eps else max(1.0 - float(d) / nbf, 0.0)
                        if w > 0.0:
                            add = ss * w
                            sup[t] += add
                            total_mass += add
            c_hi = profiles._rp_bin(hi[i], pmin, pmax, bsize, bins)
            if c_hi >= 0 and rs > 0.0 and np.isfinite(rs):
                for k in range(-radius, radius + 1):
                    t = c_hi + k
                    if 0 <= t < bins:
                        d = abs(k)
                        w = (1.0 if d == 0 else 0.0) if nbf <= eps else max(1.0 - float(d) / nbf, 0.0)
                        if w > 0.0:
                            add = rs * w
                            res[t] += add
                            total_mass += add
        cb = profiles._rp_bin(cl[i], pmin, pmax, bsize, bins)
        if not valid:
            for j in range(7):
                out[i, j] = np.nan
            continue
        if cb < 0:
            for j in range(5):
                out[i, j] = 0.0
            out[i, 5] = np.nan
            out[i, 6] = np.nan
            continue
        left = max(cb - lw, 0)
        right = min(cb + lw, bins - 1)
        sb = ra = sa = rb = scn = rcn = 0.0
        for b in range(left, cb):
            d = cb - b
            dw = weights[d]
            sv = sup[b] * dw
            sb += sv
            rb += res[b] * dw
            scn += float(d) * sv
        for b in range(cb + 1, right + 1):
            d = b - cb
            dw = weights[d]
            sa += sup[b] * dw
            rv = res[b] * dw
            ra += rv
            rcn += float(d) * rv
        ltot = sb + ra + sa + rb
        imb = sb + rb - ra - sa
        if mode_code == 1:  # global_plus_local_imb
            gden = total_mass + eps
            out[i, 0] = sb / gden
            out[i, 1] = ra / gden
            out[i, 2] = sa / gden
            out[i, 3] = rb / gden
            out[i, 4] = imb / (ltot + eps)
        elif mode_code == 2:  # global_share
            gden = total_mass + eps
            out[i, 0] = sb / gden
            out[i, 1] = ra / gden
            out[i, 2] = sa / gden
            out[i, 3] = rb / gden
            out[i, 4] = imb / gden
        else:  # local_share
            lden = ltot + eps
            out[i, 0] = sb / lden
            out[i, 1] = ra / lden
            out[i, 2] = sa / lden
            out[i, 3] = rb / lden
            out[i, 4] = imb / lden
        out[i, 5] = scn / sb if sb > 0.0 else np.nan
        out[i, 6] = rcn / ra if ra > 0.0 else np.nan
    total_mass_state[0] = total_mass


class NormalizedReactionAll:
    """Single-horizon (`all`) stateful ReactionProfile with causal normalization."""

    def __init__(self, params: dict, mode: str = "global_plus_local_imb",
                 price_min: float = 0.0, price_max: float = 400000.0, eps: float = 1e-12):
        if mode not in MODE_CODE:
            raise ValueError(f"unsupported normalization mode: {mode}")
        self.mode = mode
        self.mode_code = MODE_CODE[mode]
        self.bsize = float(params["bin_size"])
        self.bins = int(math.ceil((price_max - price_min) / self.bsize)) + 1
        self.pmin, self.pmax = float(price_min), float(price_max)
        self.nbf = float(params.get("neighbor_bins", 3.0))
        self.radius = int(math.ceil(self.nbf))
        self.eps = float(eps)
        self.wick_power = float(params.get("wick_power", 1.0))
        self.dist_power = float(params.get("distance_power", 1.0))
        self.lw = int(params["all_local_window"])
        self.min_strength = float(params.get("min_reaction_strength", 0.0))
        self.sup = np.zeros(self.bins, dtype=np.float64)
        self.res = np.zeros(self.bins, dtype=np.float64)
        self.total_mass = np.zeros(1, dtype=np.float64)

    def run(self, cols: dict) -> np.ndarray:
        n = cols["close"].shape[0]
        out = np.empty((n, 7), dtype=np.float64)
        c = {k: np.ascontiguousarray(cols[k], dtype=np.float64) for k in ("open", "high", "low", "close")}
        profiles._check_grid(c, ("high", "low", "close"), self.pmax)
        _rp_all_norm_run(self.sup, self.res, self.total_mass, c["open"], c["high"], c["low"], c["close"],
                         self.pmin, self.pmax, self.bsize, self.nbf, self.radius, self.eps,
                         self.wick_power, self.dist_power, self.lw, self.min_strength, self.mode_code, out)
        return out


def build_rp_matrix(params: dict, cols: dict, mode: str) -> tuple[np.ndarray, list[str]]:
    """Build RP matrix and column names under `mode` while keeping short/medium/long bit-identical."""
    if mode not in VALID_MODES:
        raise ValueError(f"unknown RP mode: {mode}")
    raw = np.ascontiguousarray(profile_batch.ReactionBatch(params).run(cols), dtype=np.float64)
    names = list(gen3.column_names("RP", params))
    if mode == "no_all":
        return np.ascontiguousarray(raw[:, :21]), names[:21]
    all_norm = NormalizedReactionAll(params, mode=mode).run(cols)
    out = np.ascontiguousarray(np.hstack([raw[:, :21], all_norm]))
    return out, names


def base_plus_rp_mode(ctx, accepted: list[dict], mode: str) -> tuple[np.ndarray, list[str]]:
    """Build BASE+ matrix like `meta6.base_plus`, replacing RP blocks with `mode`."""
    dev = ctx.selection_dev()
    parts = [np.asarray(dev.base_x, dtype=np.float64)]
    names = list(dev.base_names)
    for a in accepted:
        if a["family"] == "RP":
            z, cols = build_rp_matrix(a["params"], dev.cols, mode)
        else:
            z = np.ascontiguousarray(gen3.make(a["family"], a["params"]).run(dev.cols), dtype=np.float64)
            cols = list(gen3.column_names(a["family"], a["params"]))
            if cols != list(a["columns"]):
                raise RuntimeError("generated columns differ from selection record")
        if z.shape != (dev.n, len(cols)):
            raise RuntimeError("unexpected feature shape")
        parts.append(z)
        names.extend(cols)
    return np.ascontiguousarray(np.hstack(parts), dtype=np.float64), names


# ------------------------------------------------------------------------------------------------ official rp-2.2 fast path
@njit(cache=True, nogil=True)
def _rp22_run_selected(op, hi, lo, cl, rows, supports, resistances, scales, total_mass_all,
                       windows, decays, pmin, pmax, size, neighbors, radius, eps, power, exponent, minimum):
    """Single-pass 4-horizon RP kernel (`rp-2.2`): short/medium/long identical to rp-2.1, `all` normalized."""
    bins = len(supports[0])
    out = np.empty((len(rows), 7 * len(windows)), dtype=np.float64)
    weights = np.empty(min(max(windows) + 1, bins), dtype=np.float64)
    for d in range(1, len(weights)):
        weights[d] = 1.0 / ((1.0 + float(d)) ** exponent)
    total_mass = total_mass_all[0]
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
            offset = 7 * j
            if decays[j] != 1.0:
                scale = scales[j][0] * decays[j]
                if scale < profiles._RENORM:
                    for b in range(bins):
                        sup[b] *= scale
                        res[b] *= scale
                    scale = 1.0
                scales[j][0] = scale
                if not valid:
                    if emit:
                        out[at, offset:offset + 7] = np.nan
                    continue
                profiles._rp_kernel(sup, low, ss, neighbors, radius, eps, scale)
                profiles._rp_kernel(res, high, rs, neighbors, radius, eps, scale)
                if not emit:
                    continue
                if center < 0:
                    out[at, offset:offset + 5] = 0.0
                    out[at, offset + 5:offset + 7] = np.nan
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
                out[at, offset + 1] = ra
                out[at, offset + 2] = sa
                out[at, offset + 3] = rb
                out[at, offset + 4] = sb + rb - ra - sa
                out[at, offset + 5] = sc / sb if sb > 0.0 else np.nan
                out[at, offset + 6] = rc / ra if ra > 0.0 else np.nan
            else:
                if valid:
                    if low >= 0 and ss > 0.0 and np.isfinite(ss):
                        for k in range(-radius, radius + 1):
                            t = low + k
                            if 0 <= t < bins:
                                d = abs(k)
                                w = (1.0 if d == 0 else 0.0) if neighbors <= eps else max(1.0 - float(d) / neighbors, 0.0)
                                if w > 0.0:
                                    add = ss * w
                                    sup[t] += add
                                    total_mass += add
                    if high >= 0 and rs > 0.0 and np.isfinite(rs):
                        for k in range(-radius, radius + 1):
                            t = high + k
                            if 0 <= t < bins:
                                d = abs(k)
                                w = (1.0 if d == 0 else 0.0) if neighbors <= eps else max(1.0 - float(d) / neighbors, 0.0)
                                if w > 0.0:
                                    add = rs * w
                                    res[t] += add
                                    total_mass += add
                if not emit:
                    continue
                if not valid:
                    out[at, offset:offset + 7] = np.nan
                    continue
                if center < 0:
                    out[at, offset:offset + 5] = 0.0
                    out[at, offset + 5:offset + 7] = np.nan
                    continue
                sb = rb = sa = ra = sc = rc = 0.0
                for b in range(max(0, center - windows[j]), center):
                    d = center - b
                    dw = weights[d]
                    sv = sup[b] * dw
                    sb += sv
                    rb += res[b] * dw
                    sc += float(d) * sv
                for b in range(center + 1, min(center + windows[j] + 1, bins)):
                    d = b - center
                    dw = weights[d]
                    sa += sup[b] * dw
                    rv = res[b] * dw
                    ra += rv
                    rc += float(d) * rv
                ltot = sb + ra + sa + rb
                imb = sb + rb - ra - sa
                gden = total_mass + eps
                out[at, offset] = sb / gden
                out[at, offset + 1] = ra / gden
                out[at, offset + 2] = sa / gden
                out[at, offset + 3] = rb / gden
                out[at, offset + 4] = imb / (ltot + eps)
                out[at, offset + 5] = sc / sb if sb > 0.0 else np.nan
                out[at, offset + 6] = rc / ra if ra > 0.0 else np.nan
        if emit:
            at += 1
    total_mass_all[0] = total_mass
    return out


class ReactionBatchV2(gen3.ReactionProfile4):
    """Official `rp-2.2` one-pass 4-horizon generator (causal `global_plus_local_imb` on horizon `all`)."""

    semantics = RP4_V2_SEMANTICS

    def __init__(self, params: dict):
        super().__init__(params)
        self.total_mass_all = np.zeros(1, dtype=np.float64)

    def run(self, cols: dict) -> np.ndarray:
        return self.run_selected(cols, np.arange(len(cols["close"]), dtype=np.int64))

    def run_selected(self, cols: dict, rows: np.ndarray) -> np.ndarray:
        n = len(cols["close"])
        if (rows.ndim != 1 or rows.dtype != np.int64 or
                (rows.size and (rows[0] < 0 or rows[-1] >= n or np.any(rows[1:] <= rows[:-1])))):
            raise ValueError("expected strictly increasing in-range int64 rows")
        if any(len(cols[k]) != n for k in ("open", "high", "low")):
            raise ValueError("OHLC lengths differ")
        first = self.parts[0]
        profiles._check_grid(cols, ("high", "low", "close"), first.pmax)
        return _rp22_run_selected(
            *(np.ascontiguousarray(cols[k], dtype=np.float64) for k in ("open", "high", "low", "close")),
            rows,
            tuple(g.sup for g in self.parts),
            tuple(g.res for g in self.parts),
            tuple(g.scale for g in self.parts),
            self.total_mass_all,
            tuple(g.lw for g in self.parts),
            tuple(g.decay for g in self.parts),
            first.pmin,
            first.pmax,
            first.bsize,
            first.nbf,
            first.radius,
            first.eps,
            first.wick_power,
            first.dist_power,
            first.min_strength,
        )

    def state_bytes(self) -> int:
        return super().state_bytes() + int(self.total_mass_all.nbytes)


def canonical_v2(family: str, params: dict) -> dict:
    if family != "RP":
        return gen3.canonical(family, params)
    return {"family": "RP", "semantics": RP4_V2_SEMANTICS, "params": {k: params[k] for k in sorted(params)}}


def key_v2(family: str, params: dict) -> str:
    if family != "RP":
        return gen3.key(family, params)
    return hashlib.sha1(json.dumps(canonical_v2("RP", params), sort_keys=True).encode()).hexdigest()[:16]


def column_names_v2(family: str, params: dict) -> list[str]:
    if family != "RP":
        return gen3.column_names(family, params)
    k = key_v2("RP", params)
    return [f"rp_{k}_{o}" for o in gen3.outputs("RP", params)]


def make_v2(family: str, params: dict):
    return ReactionBatchV2(params) if family == "RP" else gen3.make(family, params)


def base_plus_v2(ctx, accepted: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Build BASE+ matrix using `rp-2.2` (`ReactionBatchV2`) for accepted RP blocks."""
    dev = ctx.selection_dev()
    parts = [np.asarray(dev.base_x, dtype=np.float64)]
    names = list(dev.base_names)
    for a in accepted:
        cols = column_names_v2(a["family"], a["params"])
        if cols != list(a["columns"]):
            raise RuntimeError("generated columns differ from selection record")
        z = np.ascontiguousarray(make_v2(a["family"], a["params"]).run(dev.cols), dtype=np.float64)
        if z.shape != (dev.n, len(cols)):
            raise RuntimeError("unexpected feature shape")
        parts.append(z)
        names.extend(cols)
    return np.ascontiguousarray(np.hstack(parts), dtype=np.float64), names
