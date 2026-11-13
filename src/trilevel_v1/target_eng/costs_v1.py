"""Continuous shift-score cost policy v1 (docs/target_engineering_soft_position_contract.md §3).

Separate, explicitly versioned policy of the NEW normalised score. It does not replace the solver / replay contract
(`market.horizon`, `oracle_solver`, `replay`): historical runs keep their policy and files.

    fee      tier-0 taker rate of the dated version at the fill time (minute start). Inside a fee-schedule boundary
             uncertainty window BOTH bordering versions are priced and the larger SIGNED rate is used (worse for us:
             a larger fee, a smaller rebate) — the same rule as hlhist.fees on_uncertain="max". The window stays
             executable. Sizing uses the same chosen entry rate (q = E / (P * (1 + f))).
    funding  per minute F[x] = sum(ref_px * rate) of the settlements inside minute x (NaN if a settlement has no
             price). A constant position of side s held through minute x receives -s * q * F[x]. Settlement
             minutes are NOT excluded from execution. Interior settlements of a trade (minutes strictly between
             entry and exit; up to L inclusive for the mtm_v2 valuation) come from a prefix sum.
    boundary a fill at the open of a settlement minute x: the order of fill and settlement inside the minute is
             unknown. User rule: "we always assume we did NOT manage to avoid funding" -> a CHARGE of the side
             involved (exit: the closing side, entry: the opening side) is always booked. Cases the rule does not
             settle on its own are PENDING (no production score): a potential RECEIPT on a plain entry / exit, and
             ANY non-zero settlement at a reversal (which q, and the order w.r.t. the new sizing, are undecided).
             Named diagnostic scenarios only (never production): D1 settle-before-fill, D2 settle-after-fill,
             D3 charges-only (one event per transition: only the paying side, its own q).
             v2 (continuous_shift_score_v2, user approval 2026-11-13): adverse order of the single settlement and
             the fill -> per unit min(-s * F, 0) at every boundary of a trade: a charge is booked, a potential
             receipt is not credited; at a reversal exactly one side pays, with its own q: the old side before the
             new sizing (its charge sits in the old trade factor), the new side after the new sizing (in the new
             trade factor). Arithmetic = the former D3 diagnostic (checked against an independent cash simulation
             that applies the order explicitly). Holding-interior funding stays signed (receipts kept).
    terminal mtm_v2: the end is a valuation at close[L] without exit fee; funding up to the end of minute L.
    no lots, no slippage (0), no order book, no market impact."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from hlhist.fees import SCHEDULE_PATH

NS_MIN = 60_000_000_000
I64_MIN, I64_MAX = np.iinfo(np.int64).min, np.iinfo(np.int64).max

SCORING_POLICY = "continuous_shift_score_v1"
FEE_POLICY = "fee_tier0_taker_uncertain_worst_of_two_v1"
FUNDING_POLICY = "funding_boundary_never_avoided_v1"
TERMINAL = "mtm_v2"

# boundary modes of the kernel (MODE_PROD = production of v1; MODE_PROD_V2 = production of v2)
MODE_PROD, MODE_D1, MODE_D2, MODE_D3, MODE_PROD_V2 = 0, 1, 2, 3, 4
DIAG_SCENARIOS = {"D1_settle_before_fill": MODE_D1, "D2_settle_after_fill": MODE_D2, "D3_charges_only": MODE_D3}

POLICY = {
    "scoring_policy": SCORING_POLICY,
    "fee_policy": FEE_POLICY,
    "funding_policy": FUNDING_POLICY,
    "terminal": TERMINAL,
    "sizing": "1x at entry, continuous q = E / (P_entry * (1 + f_entry)), q constant inside the trade",
    "lot_rounding": False,
    "slippage_bps": 0.0,
    "price": "open of the fill minute; terminal valuation close[L]",
    "funding_interior": "prefix of per-minute sum(ref_px * rate); minutes strictly inside (entry, exit), to L inclusive at the terminal",
    "funding_boundary_production": "charge of the involved side booked (never avoided); receipt on a plain entry / exit -> PENDING; any non-zero settlement at a reversal -> PENDING",
    "funding_boundary_diagnostics": sorted(DIAG_SCENARIOS),
    "settlement_minutes_excluded": False,
    "fee_uncertain_minutes_excluded": False,
    "execution_minute": "minute i >= 1 with valid[i] and valid[i - 1] (decision after the close of i - 1, no carry over a gap) and finite open / fee",
}


SCORING_POLICY_V2 = "continuous_shift_score_v2"
FUNDING_POLICY_V2 = "funding_boundary_adverse_order_v2"
POLICY_V2 = {
    **{k: v for k, v in POLICY.items() if k not in ("funding_boundary_production", "funding_boundary_diagnostics")},
    "scoring_policy": SCORING_POLICY_V2,
    "funding_policy": FUNDING_POLICY_V2,
    "funding_boundary_production": "adverse order of the single settlement and the fill (user approval 2026-11-13): per unit min(-s * F, 0) at the entry and at the exit of every trade; charge booked, potential receipt not credited; reversal: one payment of the paying side with its own q - old side before the new sizing, new side after the new sizing; no compensation",
    "funding_boundary_pending": "none",
    "funding_interior_signed": True,
}
POLICIES = {SCORING_POLICY: POLICY, SCORING_POLICY_V2: POLICY_V2}
PROD_MODE = {SCORING_POLICY: MODE_PROD, SCORING_POLICY_V2: MODE_PROD_V2}


def policy_hash(policy: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(POLICY if policy is None else policy, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ fees
def _iso_ns(s: str) -> int:
    return int(np.datetime64(s.replace("Z", "")).astype("datetime64[ns]").astype(np.int64))


def _tier0_taker(v: dict) -> float:
    if v["kind"] == "flat":
        return float(v["taker"])
    return float(next(t for t in v["tiers"] if t["min_volume_14d_exclusive"] is None)["taker"])


def taker_rate_tier0_worst(ts_ns: np.ndarray, path=SCHEDULE_PATH) -> dict:
    """Per timestamp: dated tier-0 taker rate, uncertainty flag, the two bordering candidate rates and the chosen
    (worse = larger signed) rate. The historical sources / uncertainty of the schedule are not modified."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    vs = doc["versions"]
    ts = np.asarray(ts_ns, dtype=np.int64)
    dated = np.full(ts.shape, np.nan)
    for v in vs:
        lo = _iso_ns(v["effective_from"]) if v["effective_from"] else I64_MIN
        hi = _iso_ns(v["effective_to"]) if v["effective_to"] else I64_MAX
        dated[(ts >= lo) & (ts < hi)] = _tier0_taker(v)
    unc = np.zeros(ts.shape, dtype=bool)
    r_early = np.full(ts.shape, np.nan)
    r_late = np.full(ts.shape, np.nan)
    windows = []
    for a, b in zip(vs[:-1], vs[1:]):
        w = [x for x in (a.get("effective_to_uncertainty"), b.get("effective_from_uncertainty")) if x]
        if not w:
            continue
        lo, hi = min(_iso_ns(x[0]) for x in w), max(_iso_ns(x[1]) for x in w)
        m = (ts >= lo) & (ts < hi)
        unc |= m
        r_early[m], r_late[m] = _tier0_taker(a), _tier0_taker(b)
        windows.append({"from_version": a["id"], "to_version": b["id"], "window": [min(x[0] for x in w), max(x[1] for x in w)],
                        "rate_earlier": _tier0_taker(a), "rate_later": _tier0_taker(b),
                        "rate_chosen": max(_tier0_taker(a), _tier0_taker(b))})
    chosen = np.where(unc, np.fmax(r_early, r_late), dated)
    return {"rate": chosen, "dated": dated, "uncertain": unc, "rate_earlier": r_early, "rate_later": r_late,
            "windows": windows}


# ------------------------------------------------------------------------------------------------ cost arrays
@dataclass
class CostArrays:
    """Arrays of one period (rows 0..n-1 of a Market slice) for the continuous score. Built from the Market only
    (never from the old Horizon masks / X / Y); L = terminal minute of the source path's period."""
    n: int
    L: int
    t_ns: np.ndarray
    open: np.ndarray
    close: np.ndarray
    fee: np.ndarray            # chosen entry / exit rate at the minute start
    fee_uncertain: np.ndarray  # bool
    exe_ok: np.ndarray         # bool: a fill at the open of minute i is executable / priced
    Fm: np.ndarray             # per-minute funding sum ref*rate (0 no settlement, NaN unpriced)
    has_settle: np.ndarray     # bool
    Gp: np.ndarray             # [n + 1] prefix of Fm (unpriced -> 0)
    Up: np.ndarray             # [n + 1] prefix count of unpriced settlement minutes
    meta: dict = field(default_factory=dict)


def data_key(m) -> str:
    h = hashlib.sha256()
    for a in (m.t_ns, m.open, m.close, m.valid, m.settle_ns, m.rate, m.ref_px, m.ref_src):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def build_cost_arrays(m, L: int) -> CostArrays:
    """m: trilevel_v1.market.Market (one period); L: terminal minute of the source path (its old horizon)."""
    n = len(m)
    if not (0 <= L < n):
        raise ValueError("terminal minute outside the period")
    t = np.array(m.t_ns, np.int64)
    fr = taker_rate_tier0_worst(t)
    fee = fr["rate"]
    smin = (np.searchsorted(t, m.settle_ns, side="right") - 1).astype(np.int64)
    if len(smin) and (smin.min() < 0 or np.any(m.settle_ns >= t[smin] + NS_MIN)):
        raise ValueError("settlement outside the minute grid")
    unpriced = ~np.isfinite(m.ref_px) | ~np.isfinite(m.rate)
    Fm = np.zeros(n)
    np.add.at(Fm, smin, np.where(unpriced, 0.0, m.ref_px * m.rate))
    upm = np.zeros(n, np.int64)
    np.add.at(upm, smin, unpriced.astype(np.int64))
    Fm[upm > 0] = np.nan
    has = np.zeros(n, bool)
    has[smin] = True
    per_min = np.bincount(smin, minlength=n) if len(smin) else np.zeros(n, np.int64)
    Gp = np.r_[0.0, np.cumsum(np.nan_to_num(Fm, nan=0.0))]
    Up = np.r_[0, np.cumsum(upm > 0)].astype(np.int64)
    valid = np.asarray(m.valid, bool)
    o = np.array(m.open, np.float64)          # writable copies: one kernel signature (frozen arrays are read-only)
    exe = valid & np.r_[False, valid[:-1]] & np.isfinite(o) & np.isfinite(fee) & (o > 0)
    c = np.array(m.close, np.float64)
    if not (np.isfinite(c[L]) and valid[L]):
        raise ValueError("terminal close not priced")
    meta = {"minutes": n, "terminal_minute": int(L), "valid_minutes": int(valid.sum()),
            "executable_minutes": int(exe[:L + 1].sum()), "settlement_minutes": int(has.sum()),
            "settlement_minutes_executable": int((exe & has)[:L + 1].sum()),
            "unpriced_settlement_minutes": int((upm > 0).sum()),
            "fee_uncertain_minutes": int(fr["uncertain"].sum()),
            "fee_uncertain_minutes_executable": int((exe & fr["uncertain"])[:L + 1].sum()),
            "fee_windows": fr["windows"], "data_key": data_key(m),
            "max_settlements_per_minute": int(per_min.max()) if n else 0}
    return CostArrays(n, int(L), t, o, c, fee, fr["uncertain"], exe, Fm, has, Gp, Up, meta)
