"""Oracle with a Lagrangian relaxation of the opening budget (prototype; not used by the meta6 study).

oracle_budget.solve_family solves "max final equity with at most K openings" exactly with one full pass over
the grid per opening (layered DP, O(K * N log N)). Here the hard budget is replaced by a price per opening:

    maximise  E_final * exp(-lam * n)        (= log E_final - lam * n in log space)

over all paths of the same contract (min hold h_min, sizing, fees, funding, terminal semantics). For a fixed
lam this is ONE unlimited-style pass (O(N log N)): every flat state and every open line carries the
discounted value W = E * exp(-lam * n) next to its real cash E (sizing always uses the real cash), the Li Chao
trees compare lines in W, and the flat dominance keeps the highest W (ties: fewer openings). A search over lam
finds the count closest to the target K.

What is exact and what is not:

* Without lot rounding (q = E / (pe * (1 + f))) every continuation scales the cash by a factor that does not
  depend on the cash, so W-dominance is exact: the pass returns a path that maximises log E - lam * n, and that
  path is optimal among all paths with the SAME (or fewer) number of openings (standard Lagrangian argument).
* With the lot rounding of the real contract (floor to 10**-sz_decimals BTC) the continuation value is not
  exactly proportional to the cash, so the W-dominance is an approximation of relative size ~ lot / position
  per trade. The path is therefore checked: `certificate()` computes an upper bound on the exact optimum with
  the same number of openings (the rounding-free problem at the same lam, which dominates the rounded one,
  plus the Lagrangian dual bound) and reports the certified relative gap.
* Counts on a non-concave part of the value curve V(K) are not reachable by any lam (the "count gap"): the
  search returns the nearest reachable counts below and above the target.

Arithmetic of the returned path (q, cash before / after) is the solver arithmetic of oracle_budget
(_detail_from_path), so its objective is directly comparable to solve_family."""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from . import oracle_budget as ob
from .oracle_solver import NEG_INF, _gt, _lc_add, _lc_query


@njit(cache=True, nogil=True)
def _forward_pen(L, h, exe, qpos, xs_l, xs_s, X, Y, pe, fo, lotf, rnd, lam, mtm, e0,
                 tree_l, tree_s, sw, iw, ie, ntr, lj, lside, lsrc, ctr,
                 bf_w, bf_e, bf_n, bf_type, cv_w, cv_e, cv_n, pred):
    """One penalised pass over k = 1 .. L + 1 from flat with cash e0 before the fill at 1 (same order of
    operations and the same sizing expression as oracle_solver._forward). Line li: discounted line (sw, iw)
    used by the Li Chao trees, real line ie[2 li] + ie[2 li + 1] * x (intercept, q) for the real cash.
    ctr: [lines created, lines inserted, queries, float range flag]."""
    M_l = xs_l.shape[0]
    M_s = xs_s.shape[0]
    bf_w[0] = e0
    bf_e[0] = e0
    bf_n[0] = 0
    for k in range(1, L + 2):
        while ctr[1] < ctr[0] and (lj[ctr[1]] <= k - h or (mtm and k == L + 1)):
            li = ctr[1]
            if lside[li] == 0:
                _lc_add(tree_l, 1, 0, M_l - 1, li, xs_l, sw, iw, ntr, lj)
            else:
                _lc_add(tree_s, 1, 0, M_s - 1, li, xs_s, sw, iw, ntr, lj)
            ctr[1] += 1
        for sd in range(2):
            cv_w[sd, k] = -np.inf
            cv_e[sd, k] = -np.inf
            cv_n[sd, k] = 0
            pred[sd, k] = -1
        if k == L + 1 or exe[k]:
            for sd in range(2):
                if ctr[1] == 0:
                    continue
                if sd == 0:
                    b = _lc_query(tree_l, M_l, qpos[0, k], xs_l, sw, iw, ntr, lj)
                else:
                    b = _lc_query(tree_s, M_s, qpos[1, k], xs_s, sw, iw, ntr, lj)
                ctr[2] += 1
                if b >= 0:
                    cv_w[sd, k] = iw[b] + sw[b] * X[sd, k]
                    cv_e[sd, k] = ie[2 * b] + ie[2 * b + 1] * X[sd, k]
                    cv_n[sd, k] = ntr[b]
                    pred[sd, k] = b
        w, e, nn, ty = bf_w[k - 1], bf_e[k - 1], bf_n[k - 1], 0
        if _gt(cv_w[0, k], cv_n[0, k], w, nn):
            w, e, nn, ty = cv_w[0, k], cv_e[0, k], cv_n[0, k], 1
        if _gt(cv_w[1, k], cv_n[1, k], w, nn):
            w, e, nn, ty = cv_w[1, k], cv_e[1, k], cv_n[1, k], 2
        bf_w[k], bf_e[k], bf_n[k], bf_type[k] = w, e, nn, ty
        if k <= L and exe[k] and (mtm or k + h <= L + 1):
            for sd in range(2):
                e_w, e_e, e_n, src = bf_w[k - 1], bf_e[k - 1], bf_n[k - 1], 0
                o = 1 - sd
                if _gt(cv_w[o, k], cv_n[o, k], e_w, e_n):
                    e_w, e_e, e_n, src = cv_w[o, k], cv_e[o, k], cv_n[o, k], 1
                if not (e_e > 0.0):
                    continue
                x = e_e / (pe[sd, k] * (1.0 + fo[k]))
                if rnd:
                    q = np.floor(x * lotf + 1e-9) / lotf
                else:
                    q = x
                if q <= 0.0:
                    continue
                disc = math.exp(-lam * (e_n + 1))
                li = ctr[0]
                c_e = e_e - q * Y[sd, k]
                ie[2 * li] = c_e
                ie[2 * li + 1] = q
                sw[li] = q * disc
                iw[li] = c_e * disc
                # disc may underflow to 0 for huge lam * n: such a line is worth less than 1e-308 of the flat
                # start and can never be optimal (E <= float max); only non-finite values are an error
                if not np.isfinite(iw[li]) or not np.isfinite(sw[li]):
                    ctr[3] = 1
                ntr[li] = e_n + 1
                lj[li] = k
                lside[li] = sd
                lsrc[li] = src
                ctr[0] += 1


@dataclass
class PenResult:
    lam: float
    n: int
    W: float                 # penalised optimum of the pass (E * exp(-lam * n) in the pass arithmetic)
    E: float                 # real final equity of the returned path (solver arithmetic, replayed)
    trades: np.ndarray
    detail: dict
    rounding: bool
    seconds: float


def solve_penalized(g: ob.Grid, h_min: int, lam: float, rounding: bool = True) -> PenResult:
    """One pass: the path maximising E * exp(-lam * n) from flat with equity0 at the period start."""
    t0 = time.perf_counter()
    if lam < 0:
        raise ValueError("lam >= 0")
    h = ob.eff_hold(h_min)
    n, L = g.n, g.L
    nl = 2 * int(g.exe.sum()) + 3
    sw, iw = np.zeros(nl), np.zeros(nl)
    ie = np.zeros(2 * nl)
    ntr, lj = np.zeros(nl, np.int64), np.zeros(nl, np.int64)
    lside, lsrc = np.zeros(nl, np.int8), np.zeros(nl, np.int8)
    tree_l = np.full(4 * len(g.xs_l), -1, np.int64)
    tree_s = np.full(4 * len(g.xs_s), -1, np.int64)
    ctr = np.zeros(4, np.int64)
    bf_w, bf_e = np.full(n + 2, NEG_INF), np.full(n + 2, NEG_INF)
    bf_n, bf_type = np.zeros(n + 2, np.int64), np.zeros(n + 2, np.int8)
    cv_w, cv_e = np.full((2, n + 2), NEG_INF), np.full((2, n + 2), NEG_INF)
    cv_n, pred = np.zeros((2, n + 2), np.int64), np.full((2, n + 2), -1, np.int64)
    _forward_pen(L, h, g.exe, g.qpos, g.xs_l, g.xs_s, g.X, g.Y, g.pe, g.fo, g.lotf, rounding, float(lam), g.mtm,
                 float(g.equity0), tree_l, tree_s, sw, iw, ie, ntr, lj, lside, lsrc, ctr,
                 bf_w, bf_e, bf_n, bf_type, cv_w, cv_e, cv_n, pred)
    if ctr[3]:
        raise FloatingPointError(f"discounted values left the float range at lam={lam}")
    out = []
    k = L + 1
    while k >= 1:
        ty = bf_type[k]
        if ty == 0:
            k -= 1
            continue
        sd, e = ty - 1, k
        while True:
            li = int(pred[sd, e])
            j = int(lj[li])
            out.append((j, e, 1 if sd == 0 else -1, e == L + 1))
            if lsrc[li] == 0:
                k = j - 1
                break
            sd, e = 1 - sd, j
    trades = ob._trades(out[::-1])
    if rounding:
        det = ob._detail_from_path(g, ob.Start(t0=1, cash=g.equity0), trades, None)
        E = float(det["cash_after"][-1]) if len(trades) else float(g.equity0)
    else:
        det, E = {}, float(bf_e[L + 1])
    if len(trades) != int(bf_n[L + 1]):
        raise RuntimeError("reconstruction count differs from the pass")
    return PenResult(float(lam), len(trades), float(bf_w[L + 1]), E, trades, det, rounding,
                     time.perf_counter() - t0)


@dataclass
class LagrangeSolution:
    K: int                         # target budget
    h_min: int
    objective: float               # real final equity of the chosen path
    trades: np.ndarray
    n_trades: int
    lam: float
    status: str                    # UNLIMITED_FITS | BELOW_TARGET | EXACT_COUNT
    detail: dict
    above: PenResult | None        # nearest reachable path with more than K openings (count gap side)
    stats: dict = field(default_factory=dict)


def solve_lagrange(g: ob.Grid, K: int, h_min: int, threads: int = 1, max_rounds: int = 60,
                   rel_tol: float = 1e-10) -> LagrangeSolution:
    """Largest reachable count <= K by a search over lam (n(lam) is non-increasing). threads > 1 evaluates
    `threads` lam values per round (geometric k-section of the bracket), one pass per thread."""
    t0 = time.perf_counter()
    passes = []

    def run(lams):
        if len(lams) == 1 or threads <= 1:
            res = [solve_penalized(g, h_min, x) for x in lams]
        else:
            with ThreadPoolExecutor(max_workers=threads) as ex:
                res = list(ex.map(lambda x: solve_penalized(g, h_min, x), lams))
        passes.extend((r.lam, r.n, r.E) for r in res)
        return res

    r0 = run([0.0])[0]
    if r0.n <= K:
        return LagrangeSolution(K, h_min, r0.E, r0.trades, r0.n, 0.0, "UNLIMITED_FITS", r0.detail, None,
                                {"passes": passes, "seconds": time.perf_counter() - t0, "unlimited_trades": r0.n})
    lo, hi = r0, None              # lo: n > K, hi: n <= K
    # lam_max: any path with n >= 1 openings has log E <= log E_unl, so for lam > log(E_unl / E0) staying flat
    # (n = 0) is the penalised optimum; the ramp never needs to go beyond it
    lam_max = max(math.log(r0.E / g.equity0), 0.0) * (1.0 + 1e-9) + 1e-12
    lam = min(1e-5, lam_max)
    while hi is None:
        grid = sorted({min(lam * 4.0 ** i, lam_max) for i in range(max(1, threads))})
        res = run(grid)
        for r in res:
            if r.n > K:
                lo = r
            elif hi is None:
                hi = r
        if hi is None and grid[-1] >= lam_max:
            raise RuntimeError("lam_max did not give a flat path")
        lam = grid[-1] * 4.0
    rounds = 0
    while hi.n != K and rounds < max_rounds and (hi.lam - lo.lam) > rel_tol * hi.lam:
        rounds += 1
        m = max(1, threads)
        if lo.lam > 0:
            lams = [lo.lam * (hi.lam / lo.lam) ** ((i + 1) / (m + 1)) for i in range(m)]
        else:
            lams = [hi.lam * (i + 1) / (m + 1) for i in range(m)]
        for r in sorted(run(lams), key=lambda r: r.lam):
            if r.n > K:
                if r.lam > lo.lam:
                    lo = r
            elif r.lam < hi.lam:
                hi = r
                break
    status = "EXACT_COUNT" if hi.n == K else "BELOW_TARGET"
    return LagrangeSolution(K, h_min, hi.E, hi.trades, hi.n, hi.lam, status, hi.detail, lo,
                            {"passes": passes, "n_passes": len(passes), "rounds": rounds, "unlimited_trades": r0.n,
                             "count_gap": [hi.n, lo.n], "seconds": time.perf_counter() - t0})


def certificate(g: ob.Grid, sol: LagrangeSolution) -> dict:
    """Upper bounds on the exact optimum (real contract, lot rounding) with at most n openings: the rounding-free
    problem dominates the rounded one, and for it max_{n' <= n} E <= W_free(lam) * e^{lam n} for every lam.

    certified_gap_*: bound for the path's own count n = sol.n_trades (0 = proven optimal for its count; with lot
    rounding a few 1e-5 remain from the rounding-free relaxation itself).
    gap_to_K_*: bound for the target count K (also covers the count gap: the loss from returning n < K)."""
    if sol.lam == 0.0:
        return {"certified_gap_log": 0.0, "certified_gap_rel": 0.0, "gap_to_K_log": 0.0, "gap_to_K_rel": 0.0,
                "lam": 0.0, "note": "unlimited optimum fits the budget: exact"}
    free = solve_penalized(g, sol.h_min, sol.lam, rounding=False)
    lw = math.log(free.W)
    got = math.log(sol.objective)
    ub = lw + sol.lam * sol.n_trades
    ubk = lw + sol.lam * sol.K
    return {"log_upper_bound": ub, "log_objective": got, "certified_gap_log": ub - got,
            "certified_gap_rel": math.expm1(ub - got), "log_upper_bound_K": ubk, "gap_to_K_log": ubk - got,
            "gap_to_K_rel": math.expm1(ubk - got), "free_n": free.n, "lam": sol.lam}
