"""Action-value targets of the Oracle family for every minute of the series (docs/oracle_action_targets_contract.md).

    python -m hlhist oracle-targets --stage run|check|report|all [--threads 14]

For every period (full, calibration), every Oracle of the frozen registry (24 pairs + the f = 0 control) and
every minute t of the source series: the account state of the Oracle's own reference path at the decision
after the close of t (fills at opens <= t done), and for each action a in {KEEP, CLOSE, TO_LONG, TO_SHORT}
its legality and Q_log(t, a) = max log(E_T / E_initial) over the legal continuations after forcing a at the
open of t + 1 (oracle_bnb, exact), with target_delta_log(t, a) = Q_log(t, a) - Q_log(t, KEEP). One row per
(period, oracle, minute); the next row always comes from the reference, never from a hypothetical
continuation. Results under data/results/oracle_targets/ (outside git)."""
from __future__ import annotations

import numpy as np
from numba import njit

# action codes of the export (contract §3): KEEP = wait / hold, CLOSE = close, TO_LONG / TO_SHORT = open from
# flat or reversal (close + new opening, two fees); not applicable: CLOSE when flat, TO_<side> on that side
ACTIONS = ("KEEP", "CLOSE", "TO_LONG", "TO_SHORT")
KEEP, CLOSE, TO_LONG, TO_SHORT = range(4)
INTERNAL = {0: ("wait", None, "open_long", "open_short"), 1: ("hold", "close", None, "reverse"),
            -1: ("hold", "close", "reverse", None)}

# legality / reason codes per action (uint8)
R_LEGAL = 0
R_NOT_APPLICABLE = 1
R_BOUNDARY = 2            # no further fill in the period (row at or after the terminal minute)
R_FILL_NOT_EXECUTABLE = 3
R_BUDGET = 4
R_MIN_HOLD = 5
R_NO_EXIT = 6             # an opening that could not be closed legally before the end
R_ZERO_QTY = 7
REASONS = ("legal", "not_applicable", "boundary_no_decision", "fill_not_executable", "budget_exhausted",
           "min_hold", "no_legal_exit_before_end", "zero_qty")

# value status per action (uint8)
Q_EXACT_REF = 0           # the reference action on the exact optimal path: Q = G*
Q_EXACT = 1               # computed by the exact search (interval width <= tol)
Q_NONE = 2                # no value: action illegal / not applicable / boundary
Q_INTERVAL = 3            # bounds only (width > tol): separate export, never a regression target
Q_PENDING = 4             # not computed (yet)
Q_ERROR = 5               # search failed (overflow): computation gap
Q_BASELINE_INFEASIBLE = 6
QSTATUS = ("EXACT_REFERENCE", "EXACT", "NONE", "INTERVAL", "PENDING", "ERROR", "BASELINE_INFEASIBLE")


@njit(cache=True)
def _book(ent, ex, sd, cash0, pe, fo, Y, X, lotf, qs, cb, ca):
    """Cash before / q / cash after of every reference trade in the solver arithmetic."""
    c = cash0
    for i in range(ent.shape[0]):
        j, e, s = ent[i], ex[i], sd[i]
        x = c / (pe[s, j] * (1.0 + fo[j]))
        q = np.floor(x * lotf + 1e-9) / lotf if c > 0.0 else 0.0
        qs[i] = q
        cb[i] = c
        c = (c - q * Y[s, j]) + q * X[s, e]
        ca[i] = c


def reference_states(g, trades) -> dict:
    """Per decision row t in [0, n): state of the reference path after the fills at opens <= t."""
    n = g.n
    ent = trades["entry"].astype(np.int64)
    ex = trades["exit"].astype(np.int64)
    side = trades["side"].astype(np.int64)
    sd = (side < 0).astype(np.int64)
    N = len(ent)
    qs, cb, ca = np.zeros(N), np.zeros(N), np.zeros(N)
    if N:
        _book(ent, ex, sd, g.equity0, g.pe, g.fo, g.Y, g.X, g.lotf, qs, cb, ca)
    t = np.arange(n, dtype=np.int64)
    k = np.searchsorted(ent, t, side="right") - 1          # last trade entered at an open <= t
    has = k >= 0
    kk = np.where(has, k, 0)
    inpos = has & (ex[kk] > t) if N else np.zeros(n, bool)
    st_side = np.where(inpos, side[kk] if N else 0, 0).astype(np.int8)
    st_q = np.where(inpos, qs[kk] if N else 0.0, 0.0)
    st_entry = np.where(inpos, ent[kk] if N else -1, -1).astype(np.int64)
    flat_cash = np.where(has, ca[kk] if N else g.equity0, g.equity0)
    st_cash = np.where(inpos, cb[kk] if N else 0.0, flat_cash)       # cash before entry when in position
    used = (k + 1).astype(np.int64)
    f = t + 1
    nk = k + 1
    nk_ok = nk < N
    nxt_entry = np.where(nk_ok, ent[np.minimum(nk, max(N - 1, 0))] if N else -1, -1)
    nxt_side = np.where(nk_ok, side[np.minimum(nk, max(N - 1, 0))] if N else 0, 0)
    exits_now = inpos & (ex[kk] == f) if N else np.zeros(n, bool)
    enters_now = nxt_entry == f
    # reference action in the export coding
    ref = np.full(n, KEEP, np.int8)
    ref[exits_now & ~enters_now] = CLOSE
    rev = exits_now & enters_now
    ref[rev & (nxt_side > 0)] = TO_LONG
    ref[rev & (nxt_side < 0)] = TO_SHORT
    op = ~inpos & enters_now
    ref[op & (nxt_side > 0)] = TO_LONG
    ref[op & (nxt_side < 0)] = TO_SHORT
    return {"side": st_side, "q": st_q, "entry": st_entry, "cash": st_cash, "used": used, "ref_action": ref,
            "trade_q": qs, "trade_cash_before": cb, "trade_cash_after": ca}


def legality(g, st: dict, K, h_eff: int) -> np.ndarray:
    """Reason code [n, 4] per action (oracle_budget.legal_actions, vectorised)."""
    n, L = g.n, g.L
    t = np.arange(n, dtype=np.int64)
    f = t + 1
    side = st["side"].astype(np.int64)
    out = np.full((n, 4), R_LEGAL, np.uint8)
    fill_ok = np.zeros(n, bool)
    m = f <= L
    fill_ok[m] = g.exe[f[m]]
    left = None if K is None else K - st["used"]
    A = g.pe * (1.0 + g.fo[None, :])
    fc = np.minimum(f, g.n)

    def qty(cash, s):
        x = cash / A[s, fc]
        with np.errstate(invalid="ignore"):
            return np.where(cash > 0, np.floor(x * g.lotf + 1e-9) / g.lotf, 0.0)

    def open_reason(cash, s):
        r = np.full(n, R_LEGAL, np.uint8)
        q = qty(cash, s)
        r[~(q > 0)] = R_ZERO_QTY
        if not getattr(g, "mtm", False):          # mtm_v2: an opening may stay open at the valuation end
            r[f + h_eff > L + 1] = R_NO_EXIT
        if left is not None:
            r[left <= 0] = R_BUDGET
        r[~fill_ok] = R_FILL_NOT_EXECUTABLE
        return r

    flat = side == 0
    sdi = np.where(side < 0, 1, 0)
    ent = np.maximum(st["entry"], 0)
    # flat rows
    for a, s in ((TO_LONG, 0), (TO_SHORT, 1)):
        rr = open_reason(st["cash"], s)
        out[flat, a] = rr[flat]
    out[flat, CLOSE] = R_NOT_APPLICABLE
    # position rows
    pos = ~flat
    close_r = np.full(n, R_LEGAL, np.uint8)
    close_r[f - st["entry"] < h_eff] = R_MIN_HOLD
    close_r[~fill_ok] = R_FILL_NOT_EXECUTABLE
    with np.errstate(invalid="ignore"):
        c_after = (st["cash"] - st["q"] * g.Y[sdi, ent]) + st["q"] * g.X[sdi, np.minimum(f, g.n)]
    out[pos, CLOSE] = close_r[pos]
    rev_r = np.full(n, R_LEGAL, np.uint8)
    for s in (0, 1):
        m2 = pos & (sdi == 1 - s)
        rr = open_reason(np.where(np.isfinite(c_after), c_after, 0.0), s)
        rev_r[m2] = rr[m2]
    rev_r[close_r != R_LEGAL] = close_r[close_r != R_LEGAL]
    longp, shortp = pos & (side > 0), pos & (side < 0)
    out[longp, TO_SHORT] = rev_r[longp]
    out[longp, TO_LONG] = R_NOT_APPLICABLE
    out[shortp, TO_LONG] = rev_r[shortp]
    out[shortp, TO_SHORT] = R_NOT_APPLICABLE
    # boundary rows: no further fill
    bnd = f > L
    out[bnd] = R_BOUNDARY
    return out, c_after


def build_queries(g, st: dict, reasons: np.ndarray, c_after: np.ndarray, K) -> dict:
    """One search per legal non-reference action of every row. Returns arrays (row, action, kind, s0, j0,
    q0, cb0, r0, t0) for oracle_bnb."""
    n = g.n
    t = np.arange(n, dtype=np.int64)
    f = t + 1
    unl = K is None
    left = np.zeros(n, np.int64) if unl else (K - st["used"]).astype(np.int64)
    side = st["side"].astype(np.int64)
    sdi = np.where(side < 0, 1, 0)
    rows, acts, kinds, s0, j0, q0, cb0, r0, t0 = ([] for _ in range(9))
    ref = st["ref_action"]
    for a in range(4):
        m = (reasons[:, a] == R_LEGAL) & (ref != a)
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        sd_ = side[idx]
        flat = sd_ == 0
        k = np.zeros(len(idx), np.int64)
        s_ = np.zeros(len(idx), np.int64)
        j_ = np.zeros(len(idx), np.int64)
        q_ = np.zeros(len(idx))
        c_ = np.zeros(len(idx))
        r_ = left[idx].copy()
        tt = f[idx] + 1
        if a == KEEP:
            # flat: wait (flat from f + 1); position: hold (exits from f + 1)
            k[:] = np.where(flat, 0, 2)
            s_[:] = sdi[idx]
            j_[:] = np.where(flat, 0, st["entry"][idx])
            q_[:] = np.where(flat, 0.0, st["q"][idx])
            c_[:] = st["cash"][idx]
        elif a == CLOSE:
            k[:] = 0
            c_[:] = c_after[idx]
        else:
            tgt = 0 if a == TO_LONG else 1
            k[:] = 1
            s_[:] = tgt
            j_[:] = f[idx]
            tt = f[idx]
            c_[:] = np.where(flat, st["cash"][idx], c_after[idx])
        rows.append(idx)
        acts.append(np.full(len(idx), a, np.int8))
        kinds.append(k)
        s0.append(s_)
        j0.append(j_)
        q0.append(q_)
        cb0.append(c_)
        r0.append(r_)
        t0.append(tt)
    cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt))
    return {"row": cat(rows, np.int64), "action": cat(acts, np.int8), "kind": cat(kinds, np.int64),
            "s0": cat(s0, np.int64), "j0": cat(j0, np.int64), "q0": cat(q0, np.float64),
            "cb0": cat(cb0, np.float64), "r0": cat(r0, np.int64), "t0": cat(t0, np.int64)}


# ======================================================================== run (periods x oracles)
NAME = "oracle_action_targets"
CODE_FILES_T = ("oracle_relaxed.py", "oracle_bnb.py", "oracle_action_targets.py")
E0 = 10_000.0


def targets_code_hash() -> str:
    import hashlib
    from pathlib import Path

    from . import oracle_family as of
    h = hashlib.sha256(of.code_hash().encode())
    base = Path(__file__).parent
    for f in CODE_FILES_T:
        h.update(f.encode())
        h.update((base / f).read_bytes())
    return h.hexdigest()[:16]


def _log(msg: str) -> None:
    import datetime as _dt
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _peak_gb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", getattr(mi, "rss", 0)) / 1e9


def _rss_gb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e9


def _r_ref(n: int, trades, K: int) -> np.ndarray:
    """Remaining openings of a path before the fill at index t (length n + 3)."""
    cnt = np.zeros(n + 3, np.int64)
    if len(trades):
        np.add.at(cnt, np.minimum(trades["entry"].astype(np.int64) + 1, n + 2), 1)
        cnt = np.cumsum(cnt)
    return K - cnt


class PeriodRun:
    """One period: horizon, registry, reference directory, output directory."""

    def __init__(self, m, name: str, fam_cfg: dict, cfg: dict, reg: dict):
        from . import oracle_common as oc
        from . import oracle_family as of
        self.name = name
        self.per = of.Period(m, name, fam_cfg["periods"][name])
        self.g = self.per.g
        self.hz = self.per.hz
        data_hash = oc.data_hash(self.per.m)
        code = reg["period"]["code_hash"] if name == "calibration" else of.code_hash()
        if name == "calibration" and reg["period"]["data_hash"] != data_hash:
            raise RuntimeError("calibration data hash differs from the registry")
        self.ref_dir = oc.results_root() / "family" / name / f"{data_hash}_{code}"
        if not self.ref_dir.exists():
            raise FileNotFoundError(self.ref_dir)
        from hlhist import config as hcfg
        self.out = hcfg.REPO_ROOT / cfg["run"]["out_root"] / name / f"{data_hash}_{targets_code_hash()}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.data_hash = data_hash
        self.ref_code = code

    def manifest(self) -> dict:
        d = self.per.manifest()
        d["reference_dir"] = str(self.ref_dir)
        d["reference_code_hash"] = self.ref_code
        return d


def oracle_list(reg: dict) -> list[dict]:
    from . import oracle_family as of
    out = [{"oracle_id": reg["control"]["point_id"], "f": 0.0, "h_min": 0, "aliases": [reg["control"]["point_id"]]}]
    for p in reg["points"]:
        out.append({"oracle_id": p["point_id"], "f": p["f"], "h_min": p["h_min"], "aliases": p["aliases"]})
    for o in out:
        o["h_eff"] = max(1, int(o["h_min"]))
    return out


def _order_key(o: dict, K):
    if o["f"] == 0:
        return (0, 0)
    if K is None:
        return (1, o["h_eff"])
    return (2, K)


# ---------------------------------------------------------------- references
def load_reference(pr: PeriodRun, o: dict, K, cfg: dict, threads: int) -> dict:
    """The Oracle's exact reference path of the period (stored family point, or computed by the exact search
    for a former BOUNDS_ONLY point; new references are written to the targets directory, the family
    artefacts are not changed)."""
    import json
    import math
    import polars as pl

    from hlhist.io import atomic_write_json, atomic_write_parquet

    from . import oracle_budget as ob
    from . import oracle_family as of
    pk = f"K{'unl' if K is None else K}_h{o['h_eff']}"
    pj = json.loads((pr.ref_dir / f"point_{pk}.json").read_text(encoding="utf-8"))
    info = {"pair_key": pk, "family_status": pj["status"], "family_objective": pj["objective"],
            "family_point_file": str(pr.ref_dir / f"point_{pk}.json")}
    if pj["status"] in ("EXACT", "TRIVIAL_FLAT"):
        # trades of the same reference directory as the point (calibration: registry code hash, not the current
        # family code hash of pr.per.dir)
        df = pl.read_parquet(pr.ref_dir / f"trades_{pk}.parquet")
        tr = ob._trades(list(zip(df["entry_idx"].to_list(), df["exit_idx"].to_list(), df["side"].to_list(),
                                 df["terminal"].to_list())))
        info.update(source="family_point", status=pj["status"], objective=float(pj["objective"]),
                    trades_file=str(pr.ref_dir / f"trades_{pk}.parquet"))
        return {"trades": tr, "info": info}
    # former BOUNDS_ONLY: exact optimum by the search (relaxed band around a Lagrangian proxy path)
    fn = pr.out / f"reference_{o['oracle_id']}.parquet"
    fj = pr.out / f"reference_{o['oracle_id']}.json"
    if fn.exists() and fj.exists():
        d = pl.read_parquet(fn)
        tr = ob._trades(list(zip(d["entry_idx"].to_list(), d["exit_idx"].to_list(), d["side"].to_list(),
                                 d["terminal"].to_list())))
        return {"trades": tr, "info": json.loads(fj.read_text(encoding="utf-8"))}
    import time
    from . import oracle_bnb as bb
    from . import oracle_relaxed as orx
    from .replay import replay
    t0 = time.perf_counter()
    rg = orx.rgrid(pr.g, o["h_eff"])
    # proxy: relaxed unlimited path with a penalty per opening, tuned to use about K openings
    lo_l, hi_l = 0.0, 1.0
    best = None
    for _ in range(40):
        lam = 0.5 * (lo_l + hi_l)
        bu = orx.solve_relaxed(rg, None, pen=math.exp(-lam))
        gp = orx.greedy_path(rg, bu)
        if best is None or abs(len(gp) - K) < abs(len(best) - K):
            best = gp
        if len(gp) > K:
            lo_l = lam
        else:
            hi_l = lam
        if abs(len(gp) - K) <= max(1, K // 2000):
            break
    proxy = ob._trades([(int(a), int(b), 1 if s == 0 else -1, int(b) == pr.g.L + 1) for a, b, s in best])
    Bp = cfg["search"]["reference_proxy_band"]
    band = orx.solve_relaxed(rg, K, _r_ref(pr.g.n, proxy, K), B=Bp, Bu=Bp, threads=threads,
                             progress=lambda r, R, s: _log(f"    relaxed (proxy band) {r}/{R} {s:.0f}s")
                             if r % 5000 < threads else None)
    t1 = time.perf_counter()
    out, pth = bb.run_path(rg, band, 0, 0, 0, 0.0, pr.g.equity0, K, 1,
                           margin=cfg["tolerance"]["search_margin_rel"])
    if out[2] == bb.OVERFLOW:
        _log(f"    reference search overflow ({o['oracle_id']}), retry with larger buffers")
        out, pth = bb.run_path(rg, band, 0, 0, 0, 0.0, pr.g.equity0, K, 1,
                               margin=cfg["tolerance"]["search_margin_rel"],
                               maxl=cfg["search"]["retry_max_live_positions"], max_events=150_000_000)
    del band
    if out[2] not in (bb.OK, bb.GREEDY_FALLBACK):
        raise RuntimeError(f"exact reference search failed for {o['oracle_id']}: status {out[2]}")
    tr = ob._trades([(int(a), int(b), 1 if s == 0 else -1, int(b) == pr.g.L + 1) for a, b, s in pth])
    rep = replay(pr.hz, tr, pr.g.equity0, run_id=f"{pr.name}_{o['oracle_id']}_exact")
    val = float(out[0])
    rel = abs(rep.summary["equity_final"] / val - 1)
    ok = (len(tr) <= K and (len(tr) == 0 or int((tr["exit"] - tr["entry"]).min()) >= o["h_eff"])
          and rel <= cfg["tolerance"]["replay_rel"] and abs(out[11] / val - 1) <= 1e-12)
    if not ok:
        raise RuntimeError(f"exact reference of {o['oracle_id']} failed its checks (N={len(tr)}, rel={rel:.2e})")
    lb = pj.get("bounds", {})
    info.update(source="exact_search_oracle_bnb", status="EXACT", objective=val, n_trades=int(len(tr)),
                log_opt=math.log(val / pr.g.equity0), replay_equity_final=float(rep.summary["equity_final"]),
                replay_rel_diff=rel, proxy_trades=int(len(proxy)), proxy_band=Bp,
                search_out=[float(x) for x in out], seconds_relaxed=t1 - t0,
                seconds_search=time.perf_counter() - t1, former_bounds=lb,
                former_lower_log=pj.get("log_opt"), note="replaces the BOUNDS_ONLY lower-bound path for the targets;"
                " the family point file stays unchanged (historical)")
    df = pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                       "side": tr["side"].astype(np.int8), "terminal": tr["terminal"].astype(bool)})
    atomic_write_parquet(df, fn)
    atomic_write_json(info, fj)
    return {"trades": tr, "info": info}


# ---------------------------------------------------------------- one partition
def _qhash(Q: dict) -> str:
    import hashlib
    h = hashlib.sha256()
    for k in ("row", "action", "kind", "s0", "j0", "q0", "cb0", "r0", "t0"):
        h.update(np.ascontiguousarray(Q[k]).tobytes())
    return h.hexdigest()[:16]


def _run_chunks(pr: PeriodRun, oid: str, rg, band, Q: dict, cfg: dict, tol_tail: float) -> tuple[np.ndarray, dict]:
    """All queries in checkpointed chunks (resume: chunks of the same query set are read back)."""
    import time

    from hlhist.io import atomic_write_json

    from . import oracle_bnb as bb
    ck = pr.out / "_ckpt" / oid
    ck.mkdir(parents=True, exist_ok=True)
    qh = _qhash(Q)
    meta = ck / "meta.json"
    import json
    if meta.exists() and json.loads(meta.read_text())["qhash"] != qh:
        for f in ck.glob("chunk_*.npy"):
            f.unlink()
    atomic_write_json({"qhash": qh, "n": int(len(Q["row"]))}, meta)
    n = len(Q["row"])
    CH = cfg["run"]["chunk_queries"]
    OUT = np.zeros((n, bb.NOUT))
    t0 = time.perf_counter()
    done = 0
    resumed = 0
    for c0 in range(0, n, CH):
        fn = ck / f"chunk_{c0 // CH:05d}.npy"
        c1 = min(n, c0 + CH)
        if fn.exists():
            a = np.load(fn)
            if a.shape == (c1 - c0, bb.NOUT):
                OUT[c0:c1] = a
                done += c1 - c0
                resumed += c1 - c0
                continue
        sub = {k: v[c0:c1] for k, v in Q.items()}
        OUT[c0:c1] = bb.run_queries(rg, band, sub, margin=cfg["tolerance"]["search_margin_rel"],
                                    tol_tail=tol_tail, maxl=cfg["search"]["max_live_positions"])
        tmp = fn.with_suffix(".tmp.npy")
        np.save(tmp, OUT[c0:c1])
        import os
        os.replace(tmp, fn)
        done += c1 - c0
        el = time.perf_counter() - t0
        rate = (done - resumed) / max(el, 1e-9)
        eta = (n - done) / max(rate, 1e-9)
        _log(f"    {oid}: {done}/{n} queries ({done / n:.1%}), {el:.0f}s, ETA {eta / 60:.1f} min, "
             f"RSS {_rss_gb():.1f} GB")
    # retry overflows with a larger buffer
    bad = np.flatnonzero(OUT[:, 2] == bb.OVERFLOW)
    retried = int(len(bad))
    if len(bad):
        _log(f"    {oid}: {len(bad)} overflowed queries, retry with max_live_positions="
             f"{cfg['search']['retry_max_live_positions']}")
        sub = {k: v[bad] for k, v in Q.items()}
        OUT[bad] = bb.run_queries(rg, band, sub, margin=cfg["tolerance"]["search_margin_rel"], tol_tail=tol_tail,
                                  maxl=cfg["search"]["retry_max_live_positions"])
    st = {"queries": int(n), "resumed_queries": int(resumed), "seconds": time.perf_counter() - t0,
          "overflow_first_pass": retried, "overflow_final": int((OUT[:, 2] == bb.OVERFLOW).sum()),
          "greedy_fallback": int((OUT[:, 2] == bb.GREEDY_FALLBACK).sum()),
          "minutes_processed": float(OUT[:, 3].sum()), "blocks_skipped": float(OUT[:, 7].sum()),
          "max_live_positions": float(OUT[:, 4].max()) if n else 0.0,
          "out_of_band_lookups": float(OUT[:, 5].sum()),
          "max_layers_above": float(OUT[:, 8].max()) if n else 0.0,
          "max_layers_below": float(OUT[:, 9].max()) if n else 0.0}
    return OUT, st


def build_table(pr: PeriodRun, o: dict, K, st: dict, reasons: np.ndarray, Q: dict, OUT: np.ndarray, G_log: float,
                cfg: dict):
    """The wide target table of one (period, oracle) and its counts."""
    import math
    import polars as pl

    from . import oracle_bnb as bb
    g, hz = pr.g, pr.hz
    n, L = g.n, g.L
    tol = cfg["tolerance"]["q_log_exact"]
    t = np.arange(n, dtype=np.int64)
    ref = st["ref_action"].astype(np.int64)
    qlog = np.full((n, 4), np.nan)
    qst = np.full((n, 4), Q_NONE, np.uint8)
    width = np.zeros((n, 4))
    legal = reasons == R_LEGAL
    # reference action (and KEEP when it is the reference): Q = G* on the exact optimal path
    for a in range(4):
        m = legal[:, a] & (ref == a)
        qlog[m, a] = G_log
        qst[m, a] = Q_EXACT_REF
        m2 = legal[:, a] & (ref != a)
        qst[m2, a] = Q_PENDING
    rows, acts = Q["row"], Q["action"].astype(np.int64)
    lo_, hi_ = OUT[:, 0], OUT[:, 1]
    okq = (OUT[:, 2] == bb.OK) | (OUT[:, 2] == bb.GREEDY_FALLBACK)
    with np.errstate(divide="ignore", invalid="ignore"):
        ql = np.log(lo_) - math.log(E0)
        w = np.log(hi_) - np.log(lo_)
    good = okq & (lo_ > 0)
    exact = good & (w <= tol)
    qlog[rows[good], acts[good]] = ql[good]
    width[rows[good], acts[good]] = w[good]
    qst[rows[exact], acts[exact]] = Q_EXACT
    qst[rows[good & ~exact], acts[good & ~exact]] = Q_INTERVAL
    qst[rows[okq & ~(lo_ > 0)], acts[okq & ~(lo_ > 0)]] = Q_BASELINE_INFEASIBLE
    qst[rows[~okq], acts[~okq]] = Q_ERROR
    # targets: only from exact values of both actions
    ex = (qst == Q_EXACT) | (qst == Q_EXACT_REF)
    keep_ok = ex[:, KEEP]
    tgt = np.full((n, 4), np.nan)
    for a in range(4):
        m = ex[:, a] & keep_ok
        tgt[m, a] = qlog[m, a] - qlog[m, KEEP]
    tgt[keep_ok, KEEP] = 0.0
    eps = np.full((n, 4), np.nan)
    if G_log > 1e-12:
        eps = np.where(ex, (G_log - qlog) / G_log, np.nan)
    # row status
    f = t + 1
    row_status = np.zeros(n, np.uint8)              # 0 decision
    fill_ok = np.zeros(n, bool)
    m = f <= L
    fill_ok[m] = g.exe[f[m]]
    row_status[(f <= L) & ~fill_ok] = 1             # no executable fill at t + 1: only KEEP
    row_status[f > L] = 2                           # BOUNDARY_NO_DECISION
    side = st["side"].astype(np.int64)
    term = (t == L) & (side != 0)                   # forced terminal close at the end of minute L
    sdi = np.where(side < 0, 1, 0)
    ent = np.maximum(st["entry"], 0)
    with np.errstate(invalid="ignore"):
        icpt = st["cash"] - st["q"] * g.Y[sdi, ent]
        mark = np.where(side != 0, icpt + st["q"] * (side * hz.m.close - side * hz.G[np.minimum(t + 1, n)]),
                        st["cash"])
        entry_px = np.where(side != 0, hz.m.open[ent], np.nan)
    hold_left = np.where(side != 0, np.maximum(0, st["entry"] + o["h_eff"] - f), 0).astype(np.int32)
    left = np.full(n, -1, np.int32) if K is None else (K - st["used"]).astype(np.int32)
    complete = np.all(~legal | ex, axis=1) & (row_status != 2)
    tns = hz.m.t_ns
    exec_ns = np.where(f <= L, np.r_[tns[1:], tns[-1] + 60_000_000_000][:n], np.iinfo(np.int64).min)
    cols = {
        "period_id": pl.Series([pr.name] * n, dtype=pl.Categorical),
        "oracle_id": pl.Series([o["oracle_id"]] * n, dtype=pl.Categorical),
        "decision_idx": t.astype(np.int32),
        "minute_start": pl.Series(tns, dtype=pl.Int64).cast(pl.Datetime("ns", "UTC")),
        "decision_time": pl.Series(tns + 60_000_000_000, dtype=pl.Int64).cast(pl.Datetime("ns", "UTC")),
        "execution_time": pl.Series(np.where(f <= L, exec_ns, 0), dtype=pl.Int64).cast(pl.Datetime("ns", "UTC")),
        "row_status": row_status,
        "terminal_close_after": term,
        "state_side": side.astype(np.int8),
        "state_q": st["q"],
        "state_entry_idx": st["entry"].astype(np.int32),
        "state_entry_price": entry_px,
        "state_cash": st["cash"],
        "state_equity_mark": mark,
        "state_hold_left_min": hold_left,
        "state_used": st["used"].astype(np.int32),
        "state_left": left,
        "ref_action": ref.astype(np.int8),
        "row_complete": complete,
    }
    for a, nm in enumerate(("keep", "close", "to_long", "to_short")):
        cols[f"{nm}_reason"] = reasons[:, a]
        cols[f"{nm}_qstat"] = qst[:, a]
        cols[f"{nm}_q_log"] = qlog[:, a]
        cols[f"{nm}_target"] = tgt[:, a]
        cols[f"{nm}_eps_req"] = eps[:, a]
    df = pl.DataFrame(cols)
    df = df.with_columns(pl.when(pl.col("row_status") == 2).then(None).otherwise(pl.col("execution_time"))
                         .alias("execution_time"))
    for nm in ("keep", "close", "to_long", "to_short"):
        df = df.with_columns([pl.col(c).fill_nan(None) for c in (f"{nm}_q_log", f"{nm}_target", f"{nm}_eps_req")])
    df = df.with_columns(pl.col("state_entry_price").fill_nan(None), pl.col("state_equity_mark").fill_nan(None))
    counts = {"rows_expected": int(n), "rows_written": int(df.height),
              "rows_decision": int((row_status == 0).sum()), "rows_no_executable_fill": int((row_status == 1).sum()),
              "rows_boundary_no_decision": int((row_status == 2).sum()), "rows_terminal_close": int(term.sum()),
              "rows_complete": int(complete.sum()), "max_interval_width_log": float(np.nanmax(width)) if n else 0.0}
    for a, nm in enumerate(ACTIONS):
        counts[nm] = {"legal": int(legal[:, a].sum()),
                      "reasons": {REASONS[k]: int((reasons[:, a] == k).sum()) for k in range(len(REASONS))},
                      "qstat": {QSTATUS[k]: int((qst[:, a] == k).sum()) for k in range(len(QSTATUS))},
                      "valid_targets": int(np.isfinite(tgt[:, a]).sum())}
    return df, counts, tgt, qst


def _start_query(x: dict, K) -> dict:
    """oracle_budget.legal_actions row -> query of oracle_bnb (same start state)."""
    s = x["start"]
    a = x["action"]
    unl = K is None
    left = 0 if unl else K - x["used_after"]
    if a in ("wait", "close"):
        return dict(kind=0, s0=0, j0=0, q0=0.0, cb0=s.cash, r0=left, t0=s.t0)
    sd = 0 if s.side > 0 else 1
    if a in ("open_long", "open_short", "reverse"):
        return dict(kind=1, s0=sd, j0=s.entry, q0=0.0, cb0=s.cash, r0=left if unl else left + 1, t0=s.entry)
    return dict(kind=2, s0=sd, j0=s.entry, q0=s.q, cb0=s.cash, r0=left, t0=s.t0)


def audit_compare(pr: PeriodRun, oid: str, K, h_min: int, rg, band, cfg: dict) -> dict | None:
    """The batch search vs the forward solver's Q (oracle_budget.action_values) on the audited states of the
    family stage (full period): same states (cash, q, entry, budget), exact search (no certified tail)."""
    import polars as pl

    from . import oracle_bnb as bb
    from . import oracle_budget as ob
    fn = pr.ref_dir / "audit_action_values.parquet"
    if pr.name != "full" or not fn.exists():
        return None
    au = pl.read_parquet(fn).filter(pl.col("config") == oid)
    if au.height == 0:
        return None
    rows = au.filter(pl.col("legal")).to_dicts()
    qs = []
    for r in rows:
        d = ob.Decision(r["t"], r["state_side"], r["state_cash"], r["state_q"], r["state_entry"], r["state_used"])
        la = {x["action"]: x for x in ob.legal_actions(pr.g, d, K, h_min)}
        qs.append(_start_query(la[r["action"]], K))
    Qa = {k: np.array([x[k] for x in qs]) for k in qs[0]}
    OUT = bb.run_queries(rg, band, Qa, margin=cfg["tolerance"]["search_margin_rel"], tol_tail=0.0,
                         maxl=cfg["search"]["retry_max_live_positions"])
    ref_q = np.array([r["Q"] for r in rows])
    rel = OUT[:, 0] / ref_q - 1
    return {"audit_rows": int(au.height), "legal_rows": len(rows), "states": int(au["state"].n_unique()),
            "max_abs_rel_diff": float(np.abs(rel).max()), "max_abs_log_diff": float(np.abs(
                np.log(OUT[:, 0] / pr.g.equity0) - np.array([r["log_Q"] for r in rows])).max()),
            "status": [int(x) for x in np.unique(OUT[:, 2])], "unit_check": "log_Q of the audit = log(Q / E0)"}


def _full_path(tr, st: dict, t: int, a: int, pth: np.ndarray, L: int):
    """Prefix of the reference (exits at opens <= t), the forced action at the open of t + 1 and the optimal
    continuation of the search (pth: entry, exit, side index; the held / forced position included)."""
    from . import oracle_budget as ob
    rows = [(int(x["entry"]), int(x["exit"]), int(x["side"]), bool(x["terminal"])) for x in tr if int(x["exit"]) <= t]
    side = int(st["side"][t])
    if side != 0 and a in (CLOSE, TO_LONG, TO_SHORT):
        rows.append((int(st["entry"][t]), t + 1, side, False))
    rows += [(int(j), int(e), 1 if s == 0 else -1, int(e) == L + 1) for j, e, s in pth]
    return ob._trades(rows)


def replay_sample(pr: PeriodRun, o: dict, K, rg, band, st: dict, Q: dict, OUT: np.ndarray, tr, G: float,
                  cfg: dict) -> list[dict]:
    """Deterministic sample of forced actions replayed in the shared accounting: the action's optimal
    continuation (exact search with path) booked by replay.py from the period start; plus reference actions
    (their Q must be G*)."""
    import zlib

    from . import oracle_bnb as bb
    from .replay import replay
    g = pr.g
    n_alt = cfg["checks"]["replay_sample_per_oracle"]
    out = []
    pick = []
    if len(Q["row"]):
        ref = st["ref_action"][Q["row"]]
        side = st["side"][Q["row"]]
        a = Q["action"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ql = np.log(OUT[:, 0] / E0)
        G_log = np.log(G / E0)
        tg = ql - G_log
        cats = [(a == KEEP) & (side == 0) & (ref != KEEP), (a == KEEP) & (side != 0) & (ref == CLOSE),
                (a == KEEP) & (side != 0) & (ref >= TO_LONG), (a == CLOSE) & (ref == KEEP),
                (a >= TO_LONG) & (side != 0) & (ref == KEEP), (a >= TO_LONG) & (side == 0) & (ref == KEEP)]
        for c in cats:
            ix = np.flatnonzero(c)
            if len(ix):
                pick.append(int(ix[0]))
        fin = np.isfinite(tg)
        if fin.any():
            pick.append(int(np.flatnonzero(fin)[np.argmin(tg[fin])]))
            nz = fin & (np.abs(tg) > 0)
            if nz.any():
                pick.append(int(np.flatnonzero(nz)[np.argmin(np.abs(tg[nz]))]))
        rng = np.random.default_rng(zlib.crc32(f"{pr.name}/{o['oracle_id']}".encode()))
        k_rand = max(0, n_alt - len(set(pick)))
        pick += [int(x) for x in rng.choice(len(Q["row"]), min(k_rand, len(Q["row"])), replace=False)]
    seen = set()
    for i in pick:
        if i in seen:
            continue
        seen.add(i)
        t, a = int(Q["row"][i]), int(Q["action"][i])
        res, pth = bb.run_path(rg, band, Q["kind"][i], Q["s0"][i], Q["j0"][i], Q["q0"][i], Q["cb0"][i], Q["r0"][i],
                               Q["t0"][i], margin=cfg["tolerance"]["search_margin_rel"])
        fp = _full_path(tr, st, t, a, pth, g.L)
        rep = replay(pr.hz, fp, g.equity0, run_id=f"{pr.name}_{o['oracle_id']}_r{t}_{ACTIONS[a]}")
        ef = rep.summary["equity_final"]
        nt = len(fp)
        hold_ok = bool(nt == 0 or int((fp["exit"] - fp["entry"]).min()) >= o["h_eff"])
        out.append({"kind": "alternative", "decision_idx": t, "action": ACTIONS[a], "ref_action":
                    ACTIONS[int(st["ref_action"][t])], "state_side": int(st["side"][t]), "q_table": float(OUT[i, 0]),
                    "q_exact_path": float(res[0]), "replay_final": float(ef),
                    "rel_replay_vs_path": float(ef / res[0] - 1), "rel_table_vs_path": float(OUT[i, 0] / res[0] - 1),
                    "log_table_minus_path": float(np.log(OUT[i, 0]) - np.log(res[0])),
                    "trades": int(nt), "budget_ok": bool(K is None or nt <= K), "hold_ok": hold_ok,
                    "status": int(res[2])})
    # reference actions: Q must be G* (exact search from the state after the reference action)
    rng = np.random.default_rng(zlib.crc32(f"ref/{pr.name}/{o['oracle_id']}".encode()))
    dec = np.flatnonzero(st["ref_action"][:g.L] != KEEP)
    cand = np.r_[dec[:2], rng.choice(np.arange(g.L - 1), 2, replace=False)] if len(dec) else \
        rng.choice(np.arange(g.L - 1), 2, replace=False)
    reasons, c_after = legality(g, st, K, o["h_eff"])
    for t in cand:
        t = int(t)
        a = int(st["ref_action"][t])
        if reasons[t, a] != R_LEGAL:
            continue
        one = {k: np.array([v]) for k, v in _query_of(g, st, c_after, K, t, a).items()}
        res, pth = bb.run_path(rg, band, one["kind"][0], one["s0"][0], one["j0"][0], one["q0"][0], one["cb0"][0],
                               one["r0"][0], one["t0"][0], margin=cfg["tolerance"]["search_margin_rel"])
        out.append({"kind": "reference_action", "decision_idx": t, "action": ACTIONS[a], "ref_action": ACTIONS[a],
                    "state_side": int(st["side"][t]), "q_table": float(G), "q_exact_path": float(res[0]),
                    "replay_final": float("nan"), "rel_replay_vs_path": float("nan"),
                    "rel_table_vs_path": float(G / res[0] - 1), "log_table_minus_path": float(np.log(G / res[0])),
                    "trades": int(len(pth)), "budget_ok": True, "hold_ok": True, "status": int(res[2])})
    return out


def _query_of(g, st: dict, c_after: np.ndarray, K, t: int, a: int) -> dict:
    """The search query of action a at decision row t (as build_queries)."""
    f = t + 1
    side = int(st["side"][t])
    sd = 1 if side < 0 else 0
    left = 0 if K is None else int(K - st["used"][t])
    if a == KEEP:
        if side == 0:
            return dict(kind=0, s0=0, j0=0, q0=0.0, cb0=float(st["cash"][t]), r0=left, t0=f + 1)
        return dict(kind=2, s0=sd, j0=int(st["entry"][t]), q0=float(st["q"][t]), cb0=float(st["cash"][t]), r0=left,
                    t0=f + 1)
    if a == CLOSE:
        return dict(kind=0, s0=0, j0=0, q0=0.0, cb0=float(c_after[t]), r0=left, t0=f + 1)
    tgt = 0 if a == TO_LONG else 1
    c = float(st["cash"][t]) if side == 0 else float(c_after[t])
    return dict(kind=1, s0=tgt, j0=f, q0=0.0, cb0=c, r0=left, t0=f)


def run_partition(pr: PeriodRun, o: dict, cfg: dict, threads: int) -> dict:
    import json
    import math
    import time

    from hlhist.io import atomic_write_json, atomic_write_parquet

    from . import oracle_bnb as bb
    from . import oracle_family as of
    from . import oracle_relaxed as orx
    oid = o["oracle_id"]
    fn_part = pr.out / f"partition_{oid}.json"
    fn_tab = pr.out / f"targets_{oid}.parquet"
    if fn_part.exists() and fn_tab.exists():
        return json.loads(fn_part.read_text(encoding="utf-8"))
    t_start = time.perf_counter()
    g = pr.g
    K = 0 if o["f"] == 0 else of.K_of(o["f"], pr.per.D)
    _log(f"  {pr.name}/{oid}: K={K} h_eff={o['h_eff']}")
    ref = load_reference(pr, o, K, cfg, threads)
    tr = ref["trades"]
    G = ref["info"]["objective"]
    G_log = math.log(G / E0)
    st = reference_states(g, tr)
    reasons, c_after = legality(g, st, K, o["h_eff"])
    Q = build_queries(g, st, reasons, c_after, K)
    t_rel = 0.0
    band_stats = {}
    chunk_stats = {"queries": 0}
    OUT = np.zeros((0, bb.NOUT))
    if len(Q["row"]):
        t1 = time.perf_counter()
        rg = orx.rgrid(g, o["h_eff"])
        band = orx.solve_relaxed(rg, K, None if K is None else _r_ref(g.n, tr, K), B=cfg["search"]["band_down"],
                                 Bu=cfg["search"]["band_up"], margin=cfg["search"]["band_margin_minutes"],
                                 threads=threads, progress=lambda r, R, s: _log(f"    relaxed {r}/{R} {s:.0f}s")
                                 if r % 5000 < threads else None)
        t_rel = time.perf_counter() - t1
        band_stats = dict(band.stats)
        _log(f"    relaxed DP {t_rel:.0f}s, band {band.nbytes() / 1e9:.2f} GB; {len(Q['row'])} queries")
        OUT, chunk_stats = _run_chunks(pr, oid, rg, band, Q, cfg, cfg["tolerance"]["tail_slack_rel"])
        t2 = time.perf_counter()
        audit = audit_compare(pr, oid, K, o["h_min"], rg, band, cfg)
        if audit is not None:
            _log(f"    audit compare: {audit['legal_rows']} rows, max |rel| {audit['max_abs_rel_diff']:.2e}")
        reps = replay_sample(pr, o, K, rg, band, st, Q, OUT, tr, G, cfg)
        verify_s = time.perf_counter() - t2
        del band
    else:
        audit, reps, verify_s = None, [], 0.0
    df, counts, tgt, qst = build_table(pr, o, K, st, reasons, Q, OUT, G_log, cfg)
    if reps:
        import polars as pl
        atomic_write_parquet(pl.DataFrame(reps), pr.out / f"replays_{oid}.parquet")
    alt = [r for r in reps if r["kind"] == "alternative"]
    rfa = [r for r in reps if r["kind"] == "reference_action"]
    tolr = cfg["tolerance"]["replay_rel"]
    verify = {"audit_compare": audit, "seconds": verify_s,
              "replays": len(alt), "replay_mismatch": int(sum(abs(r["rel_replay_vs_path"]) > tolr or
                                                             not r["budget_ok"] or not r["hold_ok"] for r in alt)),
              "max_abs_rel_replay_vs_path": max((abs(r["rel_replay_vs_path"]) for r in alt), default=0.0),
              "max_abs_log_table_vs_path": max((abs(r["log_table_minus_path"]) for r in alt), default=0.0),
              "reference_action_checks": len(rfa),
              "max_abs_log_reference_vs_G": max((abs(r["log_table_minus_path"]) for r in rfa), default=0.0)}
    atomic_write_parquet(df, fn_tab)
    # search statistics per row of the query table (kept small: per query outcome)
    if len(Q["row"]):
        import polars as pl
        qs = pl.DataFrame({"decision_idx": Q["row"].astype(np.int32), "action": Q["action"],
                           "kind": Q["kind"].astype(np.int8), "q_lo": OUT[:, 0], "q_hi": OUT[:, 1],
                           "status": OUT[:, 2].astype(np.int8), "minutes": OUT[:, 3].astype(np.int32),
                           "max_live": OUT[:, 4].astype(np.int32), "oob": OUT[:, 5].astype(np.int64),
                           "greedy": OUT[:, 6]})
        atomic_write_parquet(qs, pr.out / f"queries_{oid}.parquet")
    part = {"period": pr.name, "oracle_id": oid, "aliases": o["aliases"], "f": o["f"], "h_min": o["h_min"],
            "h_eff": o["h_eff"], "K": K, "epsilon_semantics": cfg["epsilon_semantics"],
            "schema_version": cfg["schema_version"], "state_source": cfg["state_source"],
            "label_end_time": pr.manifest()["label_end_time"], "G_star": G, "G_star_log": G_log,
            "reference": ref["info"], "reference_trades": int(len(tr)), "counts": counts, "search": chunk_stats,
            "relaxed": band_stats, "verify": verify, "seconds_relaxed": t_rel, "seconds_total": time.perf_counter() - t_start,
            "peak_rss_gb_process": _peak_gb(), "table_bytes": fn_tab.stat().st_size,
            "data_hash": pr.data_hash, "targets_code_hash": targets_code_hash(), "git_commit": _git()}
    atomic_write_json(part, fn_part)
    (pr.out / f"failed_{oid}.json").unlink(missing_ok=True)
    import shutil
    shutil.rmtree(pr.out / "_ckpt" / oid, ignore_errors=True)
    _log(f"  {pr.name}/{oid} done in {part['seconds_total']:.0f}s: rows {counts['rows_written']}, complete "
         f"{counts['rows_complete']}, overflow {chunk_stats.get('overflow_final', 0)}")
    return part


def _git() -> str:
    from . import oracle_common as oc
    try:
        return oc.git_commit()
    except Exception:  # noqa: BLE001 - informational only
        return "unknown"


def run(stage: str = "all", threads: int | None = None, periods=None, only=None) -> int:
    import json
    import logging

    import numba

    from hlhist.io import atomic_write_json

    from . import oracle_common as oc
    from .market import load_frozen
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = oc.load_config("oracle_action_targets.json")
    fam = oc.load_config("oracle_family.json")
    threads = threads or cfg["run"]["threads"]
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    reg = json.loads((oc.results_root() / "family" / "registry.json").read_text(encoding="utf-8"))
    m = load_frozen()
    if stage in ("run", "all"):
        from . import oracle_family as of
        prs, jobs = {}, []
        for pname in (periods or cfg["periods"]):
            pr = prs[pname] = PeriodRun(m, pname, fam, cfg, reg)
            orcs = oracle_list(reg)
            ks = {o["oracle_id"]: (0 if o["f"] == 0 else of.K_of(o["f"], pr.per.D)) for o in orcs}
            orcs.sort(key=lambda o: _order_key(o, ks[o["oracle_id"]]))
            if only:
                orcs = [o for o in orcs if o["oracle_id"] in only]
            _log(f"period {pname}: {len(orcs)} oracles, {pr.g.n} minutes -> {pr.out}")
            for o in orcs:
                pj = json.loads((pr.ref_dir / f"point_K{'unl' if ks[o['oracle_id']] is None else ks[o['oracle_id']]}"
                                 f"_h{o['h_eff']}.json").read_text(encoding="utf-8"))
                jobs.append((pj["status"] == "BOUNDS_ONLY", pname, o))
        # every partition with a stored exact reference first (both periods), the former BOUNDS_ONLY points last
        jobs.sort(key=lambda j: j[0])
        failed = {}
        for _, pname, o in jobs:
            try:
                run_partition(prs[pname], o, cfg, threads)
            except Exception as e:  # noqa: BLE001 - recorded per partition, the other partitions continue
                import traceback
                failed[(pname, o["oracle_id"])] = repr(e)
                _log(f"  FAILED {pname}/{o['oracle_id']}: {e!r}")
                atomic_write_json({"oracle_id": o["oracle_id"], "period": pname, "error": repr(e),
                                   "traceback": traceback.format_exc()},
                                  prs[pname].out / f"failed_{o['oracle_id']}.json")
        for pname, pr in prs.items():
            parts = sorted(f.stem.replace("partition_", "") for f in pr.out.glob("partition_*.json"))
            atomic_write_json({"period": pr.manifest(), "config": "configs/oracle_action_targets.json",
                               "config_hash": oc.config_hash("oracle_action_targets.json"),
                               "registry_frozen_at": reg["frozen_at_utc"], "partitions": parts,
                               "failed": [k[1] for k in failed if k[0] == pname],
                               "targets_code_hash": targets_code_hash()}, pr.out / "manifest.json")
    if stage in ("check", "all"):
        from . import oracle_targets_check as chk
        chk.run(cfg, fam, reg, m, periods or cfg["periods"], threads)
    if stage in ("report", "all"):
        from . import oracle_targets_report as rep
        rep.write(cfg)
    return 0
