"""Oracle family (f, h_min, epsilon): calibration with adaptive grid, full-range diagnostic, Q / epsilon audit.

    python -m hlhist oracle-family --stage calibrate|full|audit|report|all [--threads 8]

docs/oracle_family_contract.md, configs/oracle_family.json. No Students, features, BASE or model tests.
Every point (period, K, h_eff) is solved exactly (oracle_budget) or reported with its status, replayed in
the shared accounting (replay.py) and cached under data/results/oracle_v1/family/<period>/<data>_<code>/;
re-running a stage resumes (finished points / audit rows are read back, nothing is recomputed)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import oracle_budget as ob
from . import oracle_common as oc
from .market import NS_MIN, horizon, load_frozen
from .replay import replay

log = logging.getLogger(__name__)
NAME = "oracle_family"
CODE_FILES = ("market.py", "oracle_solver.py", "oracle_budget.py", "replay.py", "sizing.py", "costs.py", "sim.py",
              "config.py", "benchmark.py")          # orchestration (oracle_family*.py) does not change point results
REL_TOL = 1e-9


# ---------------------------------------------------------------- identities and keys
def code_hash() -> str:
    from hlhist.fees import SCHEDULE_PATH
    h = hashlib.sha256()
    base = Path(__file__).parent
    for f in CODE_FILES:
        h.update(f.encode())
        h.update((base / f).read_bytes())
    h.update(SCHEDULE_PATH.read_bytes())
    return h.hexdigest()[:16]


def f_label(f) -> str:
    return "unl" if f is None else (f"{f:g}")


def point_id(f, h_min) -> str:
    return f"f{f_label(f)}_h{h_min}"


def period_days(start_ns: int, end_ns: int) -> Fraction:
    return Fraction(end_ns - start_ns, 86_400 * 10 ** 9)


def K_of(f, D: Fraction):
    """K = floor(f * D) in exact rational arithmetic (f given in decimal)."""
    if f is None:
        return None
    return int(math.floor(Fraction(str(f)) * D))


def parse_f(x):
    return None if x in ("unlimited", None) else float(x)


class Period:
    def __init__(self, m, name: str, spec: dict):
        self.name, self.spec = name, spec
        self.start_ns, self.end_ns = oc.iso_to_ns(spec["start"]), oc.iso_to_ns(spec["end"])
        i0, i1 = m.index_of(self.start_ns), m.index_of(self.end_ns)
        if m.t_ns[i0] != self.start_ns or (i1 < len(m) and m.t_ns[i1] != self.end_ns):
            raise ValueError(f"period {name} not on the minute grid")
        self.m = m.slice(i0, i1)
        self.hz = horizon(self.m)
        self.g = ob.prepare(self.hz)
        self.D = period_days(self.start_ns, self.end_ns)
        self.key = f"{oc.data_hash(self.m)}_{code_hash()}"
        self.dir = oc.results_root() / "family" / name / self.key
        self.dir.mkdir(parents=True, exist_ok=True)
        self._unl = {}

    def manifest(self) -> dict:
        L = self.hz.L
        return {"period": self.name, "role": self.spec["role"], "period_start": self.spec["start"],
                "period_end": self.spec["end"], "label_end_time": oc.ns_to_iso(int(self.m.t_ns[L]) + NS_MIN),
                "days_D": float(self.D), "minutes": self.hz.n, "terminal_minute_index": L,
                "executable_minutes": int(self.hz.exe.sum()), "data_version": self.m.meta.get("bar_version",
                                                                                              "market-2_parser2.0_cls2.1"),
                "data_hash": oc.data_hash(self.m), "code_hash": code_hash(),
                "not_oos": "hindsight diagnostic / calibration; not an out-of-sample evaluation of any model"}

    def unlimited(self, h_eff: int):
        if h_eff not in self._unl:
            self._unl[h_eff] = ob.solve_family(self.g, None, h_eff)
        return self._unl[h_eff]


# ---------------------------------------------------------------- one point
def positions(hz, trades) -> np.ndarray:
    pos = np.zeros(hz.L + 1, np.int8)
    for t in trades:
        pos[int(t["entry"]):min(int(t["exit"]), hz.L + 1)] = int(t["side"])
    return pos


def hold_stats(trades, h_eff: int) -> dict:
    if len(trades) == 0:
        return {f"hold_{k}_min": None for k in ("p10", "p25", "median", "p75", "p90", "mean", "max")} | {
            "near_hmin_share": None}
    hd = (trades["exit"] - trades["entry"]).astype(float)
    tol = max(1, round(0.1 * h_eff))
    q = np.quantile(hd, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"hold_p10_min": float(q[0]), "hold_p25_min": float(q[1]), "hold_median_min": float(q[2]),
            "hold_p75_min": float(q[3]), "hold_p90_min": float(q[4]), "hold_mean_min": float(hd.mean()),
            "hold_max_min": float(hd.max()), "near_hmin_share": float(np.mean(hd - h_eff <= tol))}


def _peak_mb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", getattr(mi, "rss", 0)) / 1e6


def _trades_frame(per: Period, tr) -> pl.DataFrame:
    hz = per.hz
    return pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                         "side": tr["side"].astype(np.int8), "terminal": tr["terminal"].astype(bool),
                         "entry_time_ns": hz.m.t_ns[tr["entry"]] if len(tr) else np.zeros(0, np.int64),
                         "exit_time_ns": np.array([hz.time_of_exit(int(e)) for e in tr["exit"]], np.int64)})


def _bounds(per: Period, K: int, h_eff: int, done: dict) -> dict:
    """Feasible lower bound (a real path) and upper bound for a point beyond the layer budget."""
    cands = []
    for r in done.values():
        if r["status"] == "EXACT" and r["K"] is not None and r["K"] <= K and r["h_eff"] >= h_eff:
            cands.append((r["objective"], f"exact point {r['point_id']} (K'<=K, h'>=h)", r["point_id"]))
    hh = h_eff
    while True:
        u = per.unlimited(hh)
        if u.n_trades <= K:
            cands.append((u.objective, f"unlimited optimum at h_eff={hh} (N={u.n_trades} <= K)", ("unl", hh)))
            break
        hh = max(hh + 1, int(hh * 1.25))
    best = max(cands, key=lambda c: c[0])
    return {"lower": best, "upper": per.unlimited(h_eff)}


def solve_point(per: Period, f, h_min: int, cfg: dict, done: dict, threads: int) -> dict:
    """Solve (K, h_eff) of the period (cached), replay, compare, metrics."""
    from .oracle_reference import compare
    h_eff = ob.eff_hold(h_min)
    K = 0 if f == 0 else K_of(f, per.D)
    pkey = f"K{'unl' if K is None else K}_h{h_eff}"
    fn = per.dir / f"point_{pkey}.json"
    base = {"point_id": point_id(f, h_min), "f": f, "f_label": "unlimited" if f is None else f, "h_min": h_min,
            "h_eff": h_eff, "K": K, "pair_key": pkey, "period": per.name, "D": float(per.D)}
    if fn.exists():
        r = json.loads(fn.read_text(encoding="utf-8"))
        return r | base
    budget = cfg["budget"]
    t0 = time.perf_counter()
    unl = per.unlimited(h_eff)
    status, bounds = None, None
    if K is not None and K > budget["max_layers_per_point"] and unl.n_trades > K:
        bounds = _bounds(per, K, h_eff, done)
        lo = bounds["lower"]
        if isinstance(lo[2], tuple):
            sol = per.unlimited(lo[2][1])
        else:
            src = done_by_id(done, lo[2])
            sol = load_solution(per, src)
        status = "BOUNDS_ONLY"
    else:
        sol = ob.solve_family(per.g, K, h_eff, seg_mb=budget["segment_mb"], threads=threads,
                              ckpt_ram_mb=budget["checkpoint_ram_mb"], spill_dir=per.dir / "_spill",
                              progress=lambda k, r, s: log.info("  %s layer %d/%d %.0fs", pkey, k, r, s)
                              if k % 2000 < threads else None)
        status = sol.status
    solve_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    rep = replay(per.hz, sol.trades, per.g.equity0, run_id=f"{per.name}_{pkey}")
    replay_s = time.perf_counter() - t1
    if sol.n_trades == 0:
        cmp = {"trades_solver": 0, "trades_replay": 0, "consistent": bool(rep.summary["equity_final"] == sol.objective)}
    else:
        cmp = compare(sol, rep)
    S = rep.summary
    tr = sol.trades
    r = dict(base, status=status, objective=float(sol.objective), n_trades=int(sol.n_trades),
             log_opt=math.log(sol.objective / per.g.equity0) if sol.objective > 0 else None,
             trades_per_day=sol.n_trades / float(per.D), util_N_over_K=(sol.n_trades / K) if K else None,
             unused_budget=(K - sol.n_trades) if K is not None else None,
             unlimited_trades=int(unl.n_trades), unlimited_log_opt=math.log(unl.objective / per.g.equity0),
             saturated=bool(K is None or K >= unl.n_trades),
             solver=dict({k: v for k, v in sol.stats.items() if isinstance(v, (int, float, str, type(None)))}),
             solve_seconds=solve_s, replay_seconds=replay_s, peak_mb=_peak_mb(), compare=cmp,
             replay={k: S[k] for k in ("equity_final", "net_return", "log_return", "price_pnl", "fees", "funding",
                                       "economic_pnl", "n_trades", "n_terminal", "exposure_frac", "long_frac",
                                       "short_frac", "max_drawdown_close", "turnover_x_equity0",
                                       "accounting_residual", "funding_status", "max_entry_exposure_after_fee",
                                       "settlements_proxy", "margin_breach_minutes_close")},
             **hold_stats(tr, h_eff))
    if bounds is not None:
        r["bounds"] = {"lower_objective": float(bounds["lower"][0]), "lower_source": bounds["lower"][1],
                       "upper_objective": float(bounds["upper"].objective),
                       "upper_source": f"unlimited optimum at h_eff={h_eff} (N={bounds['upper'].n_trades} > K)",
                       "log_gap": math.log(bounds["upper"].objective / bounds["lower"][0])}
    atomic_write_parquet(_trades_frame(per, tr), per.dir / f"trades_{pkey}.parquet")
    atomic_write_parquet(rep.ledger, per.dir / f"ledger_{pkey}.parquet")
    atomic_write_json(r, fn)
    log.info("%s %s %s: status %s N=%d log=%.3f solve %.1fs", per.name, r["point_id"], pkey, status, r["n_trades"],
             r["log_opt"] or float("nan"), solve_s)
    return r


def done_by_id(done: dict, pid: str) -> dict:
    return next(r for r in done.values() if r["point_id"] == pid)


def load_solution(per: Period, r: dict):
    """Trades of a cached point as a minimal solution object (for bounds / audits)."""
    df = pl.read_parquet(per.dir / f"trades_{r['pair_key']}.parquet")
    tr = ob._trades(list(zip(df["entry_idx"].to_list(), df["exit_idx"].to_list(), df["side"].to_list(),
                             df["terminal"].to_list())))
    det = ob._detail_from_path(per.g, ob.Start(1, 0, per.g.equity0), tr, None)

    class S:
        pass
    s = S()
    s.trades, s.n_trades, s.objective, s.detail = tr, len(tr), r["objective"], det
    s.stats, s.status = {}, r["status"]
    return s


def load_trades(per: Period, r: dict):
    df = pl.read_parquet(per.dir / f"trades_{r['pair_key']}.parquet")
    return ob._trades(list(zip(df["entry_idx"].to_list(), df["exit_idx"].to_list(), df["side"].to_list(),
                               df["terminal"].to_list())))


# ---------------------------------------------------------------- adaptive densification
def _score(a: dict, b: dict, pos_dis: float) -> float:
    def l2(x, y):
        if not x or not y:
            return 0.0 if (not x and not y) else 99.0
        return abs(math.log2(x / y))
    la, lb = a["log_opt"] or 0.0, b["log_opt"] or 0.0
    return max(l2(a["n_trades"], b["n_trades"]), l2(a["hold_median_min"], b["hold_median_min"]),
               abs(a["replay"]["exposure_frac"] - b["replay"]["exposure_frac"]) / 0.10, pos_dis / 0.20,
               abs(la - lb) / max(1.0, 0.25 * max(abs(la), abs(lb))))


def _fkey(f):
    return math.inf if f is None else f


def lines_of(points: list[dict]):
    """Neighbour pairs along f (fixed h_eff) and along h_eff (fixed f)."""
    out = []
    by_h, by_f = {}, {}
    for p in points:
        if p["f"] == 0:
            continue
        by_h.setdefault(p["h_eff"], {})[_fkey(p["f"])] = p
        by_f.setdefault(_fkey(p["f"]), {})[p["h_eff"]] = p
    for h, d in sorted(by_h.items()):
        ks = sorted(d)
        out += [("f", d[a], d[b]) for a, b in zip(ks, ks[1:])]
    for f, d in sorted(by_f.items()):
        ks = sorted(d)
        out += [("h", d[a], d[b]) for a, b in zip(ks, ks[1:])]
    return out


def propose(per: Period, points: list[dict], cfg: dict, pos_cache: dict) -> list[dict]:
    ad = cfg["adaptation"]
    known = {p["pair_key"] for p in points}
    props = []
    for axis, a, b in lines_of(points):
        ka, kb = a["pair_key"], b["pair_key"]
        for k, p in ((ka, a), (kb, b)):
            if k not in pos_cache:
                pos_cache[k] = positions(per.hz, load_trades(per, p))
        dis = float(np.mean(pos_cache[ka] != pos_cache[kb]))
        sc = _score(a, b, dis)
        row = {"axis": axis, "a": a["point_id"], "b": b["point_id"], "score": sc, "position_disagreement": dis}
        if sc < ad["new_behaviour_if_score_at_least"]:
            props.append(row | {"proposal": None, "reason": "no new behaviour (score < 1)"})
            continue
        if axis == "f":
            fa = a["f"]
            fb = b["f"] if b["f"] is not None else b["n_trades"] / float(per.D)
            if b["f"] is None and a["K"] is not None and a["K"] >= b["n_trades"]:
                props.append(row | {"proposal": None, "reason": "K already >= unlimited trades (saturated)"})
                continue
            fm = float(f"{math.sqrt(fa * fb):.3g}")
            h_min = a["h_min"]
            cand_f, cand_h = fm, h_min
        else:
            ha, hb = a["h_eff"], b["h_eff"]
            hm = int(round(math.sqrt(ha * hb)))
            if hm in (ha, hb):
                props.append(row | {"proposal": None, "reason": "geometric midpoint equals an end"})
                continue
            cand_f, cand_h = a["f"], hm
        K = K_of(cand_f, per.D)
        pk = f"K{'unl' if K is None else K}_h{ob.eff_hold(cand_h)}"
        if pk in known:
            props.append(row | {"proposal": point_id(cand_f, cand_h), "reason": "parametric duplicate (same K, h_eff)"})
            continue
        props.append(row | {"proposal": point_id(cand_f, cand_h), "f": cand_f, "h_min": cand_h, "K": K,
                            "pair_key": pk, "reason": "transition"})
    return props


def run_calibration(cfg: dict, m, threads: int) -> dict:
    per = Period(m, "calibration", cfg["periods"]["calibration"])
    grid = cfg["pilot_grid"]
    fs = [parse_f(x) for x in grid["f"]]
    sk = [(f, grid["skeleton"]["f_axis_at_h_min"]) for f in fs]
    sk += [(None, h) for h in grid["h_min"]]
    sk += [(float(f), h) for f, h in grid["skeleton"]["interaction_pairs"]]
    done, history, aliases = {}, [], {}
    t0 = time.perf_counter()
    ctrl = solve_point(per, 0, 0, cfg, done, threads)          # f = 0 FLAT control (not in the pair budget)

    def add(f, h, origin):
        h_eff = ob.eff_hold(h)
        K = K_of(f, per.D)
        pk = f"K{'unl' if K is None else K}_h{h_eff}"
        if point_id(f, h) not in aliases.setdefault(pk, []):
            aliases[pk].append(point_id(f, h))
        if pk in done:
            history.append({"point": point_id(f, h), "origin": origin, "result": "alias of " + done[pk]["point_id"]})
            return
        if len(done) >= cfg["budget"]["max_unique_pairs_calibration"]:
            history.append({"point": point_id(f, h), "origin": origin, "result": "not computed: pair budget reached"})
            return
        r = solve_point(per, f, h, cfg, done, threads)
        done[pk] = r
        history.append({"point": point_id(f, h), "origin": origin, "result": r["status"], "pair_key": pk})

    for f, h in sk:
        add(f, h, "skeleton")
    pos_cache, rounds, stop = {}, [], None
    for rd in range(cfg["budget"]["max_adaptive_rounds"]):
        props = propose(per, list(done.values()), cfg, pos_cache)
        new = sorted([p for p in props if p["reason"] == "transition"],
                     key=lambda p: (-p["score"], _fkey(p["f"]), p["h_min"]))
        uniq, seen = [], set()
        for p in new:
            if p["pair_key"] not in seen:
                seen.add(p["pair_key"])
                uniq.append(p)
        rounds.append({"round": rd + 1, "proposals": props, "accepted": [p["proposal"] for p in uniq]})
        if not uniq:
            stop = "no interval with a new behaviour (score >= 1)"
            break
        for p in uniq:
            add(p["f"], p["h_min"], f"adaptive round {rd + 1} ({p['axis']}: {p['a']} | {p['b']}, score {p['score']:.2f})")
        if len(done) >= cfg["budget"]["max_unique_pairs_calibration"]:
            stop = "pair budget reached"
            break
    stop = stop or "max adaptive rounds"
    reg = {"frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "period": per.manifest(),
           "stop_reason": stop, "points": [{"point_id": r["point_id"], "f": r["f"], "h_min": r["h_min"],
                                            "aliases": aliases.get(r["pair_key"], [])} for r in done.values()],
           "control": {"point_id": ctrl["point_id"], "objective": ctrl["objective"]},
           "history": history, "rounds": rounds, "seconds": time.perf_counter() - t0}
    atomic_write_json(reg, per.dir / "registry.json")
    atomic_write_json(reg, oc.results_root() / "family" / "registry.json")
    return reg


def run_full(cfg: dict, m, threads: int) -> list[dict]:
    reg = json.loads((oc.results_root() / "family" / "registry.json").read_text(encoding="utf-8"))
    per = Period(m, "full", cfg["periods"]["full"])
    done = {}
    out = [solve_point(per, 0, 0, cfg, done, threads)]
    # smaller K first, so a BOUNDS_ONLY point can use the exact points as lower bounds
    order = sorted(reg["points"], key=lambda p: (_fkey(p["f"]), p["h_min"]))
    for p in order:
        r = solve_point(per, p["f"], p["h_min"], cfg, done, threads)
        done[r["pair_key"]] = r
        out.append(r | {"aliases": p["aliases"]})
    atomic_write_json({"period": per.manifest(), "registry_frozen_at": reg["frozen_at_utc"],
                       "points": [r["point_id"] for r in out]}, per.dir / "full_manifest.json")
    return out


# ---------------------------------------------------------------- Q / epsilon audit
def _audit_times(per: Period, fracs) -> list[int]:
    ex = np.flatnonzero(per.hz.exe[:per.hz.L + 1])
    out = []
    for fr in fracs:
        f = int(ex[np.searchsorted(ex, int(fr * per.hz.L))])
        out.append(f - 1)
    return out


def _qrows(per, K, h_min, d, prefix, tag, on_ref, cfg, threads):
    rows = ob.action_values(per.g, d, K, h_min, seg_mb=cfg["budget"]["segment_mb"], threads=threads)
    out = []
    for r_ in rows:
        rec = {"state": tag, "t": d.t, "decision_time": oc.ns_to_iso(int(per.hz.m.t_ns[d.t]) + NS_MIN),
               "state_side": d.side, "state_entry": d.entry, "state_used": d.used, "state_cash": d.cash,
               "state_q": d.q, "budget_left": None if K is None else K - d.used, "on_reference": on_ref,
               "action": r_["action"], "legal": r_["legal"], "reason": r_["reason"], "Q": r_["Q"],
               "log_Q": r_["log_Q"], "delta_log": r_["delta_log"], "rel_effect": r_["rel_effect"],
               "is_reference_action": r_["is_reference"], "seconds": r_["seconds"], "replay_final": np.nan,
               "replay_rel_diff": np.nan}
        if r_["legal"]:
            fp = ob.full_path(prefix, d, r_, per.hz.L)
            rep = replay(per.hz, fp, per.g.equity0)
            rec["replay_final"] = rep.summary["equity_final"]
            rec["replay_rel_diff"] = abs(rep.summary["equity_final"] / r_["Q"] - 1)
            rec["_path"] = fp
        out.append(rec)
    return out


def _held(n: int, trades) -> tuple[np.ndarray, np.ndarray]:
    """Side and entry index held at each decision time (fills at opens <= t done), as in ob.state_at."""
    side, entry = np.zeros(n, np.int8), np.full(n, -1, np.int64)
    for tr in trades:
        j, e = int(tr["entry"]), min(int(tr["exit"]), n)
        side[j:e], entry[j:e] = int(tr["side"]), j
    return side, entry


def _off_reference_time(per: Period, ref, p1, u: int, t: int) -> tuple[int, str]:
    n = per.hz.L + 1
    s0, e0 = _held(n, ref)
    s1, e1 = _held(n, p1)
    w = np.arange(u + 1, t + 1)
    ok = per.hz.exe[np.minimum(w + 1, per.hz.L)] & (w + 1 <= per.hz.L)
    diff = w[((s0[w] != s1[w]) | (e0[w] != e1[w])) & ok]
    if len(diff):
        return int(diff[-1]), "position/entry differs from the reference"
    return t, "path rejoined the reference: same position and entry, different cash/budget"


def path_action(trades, d) -> str:
    """The action the path takes at decision d (fill at d.t + 1)."""
    f = d.t + 1
    ent = {int(t["entry"]): int(t["side"]) for t in trades}
    ext = {int(t["exit"]) for t in trades}
    if d.side == 0:
        return {1: "open_long", -1: "open_short"}.get(ent.get(f, 0), "wait")
    if f in ext:
        return "reverse" if f in ent else "close"
    return "hold"


def run_audit(cfg: dict, m, threads: int) -> dict:
    per = Period(m, "full", cfg["periods"]["full"])
    au = cfg["audit"]
    times = _audit_times(per, au["state_fractions"])
    allrows, witnesses, local_global = [], [], []
    for pid in au["configs_full"]:
        fn = per.dir / f"audit_{pid}.json"
        if fn.exists():
            res = json.loads(fn.read_text(encoding="utf-8"))
            allrows += res["rows"]
            witnesses += res["witnesses"]
            local_global += res["local_global"]
            continue
        t_cfg = time.perf_counter()
        f_s, h_s = pid[1:].split("_h")
        f = None if f_s == "unl" else float(f_s)
        h_min = int(h_s)
        K = K_of(f, per.D)
        pk = f"K{'unl' if K is None else K}_h{ob.eff_hold(h_min)}"
        pr = json.loads((per.dir / f"point_{pk}.json").read_text(encoding="utf-8"))
        if pr["status"] != "EXACT":
            continue
        ref = load_trades(per, pr)
        e_star = pr["objective"]
        rows = []
        # reference states and their Q
        for i, t in enumerate(times):
            d = ob.state_at(per.g, ref, t)
            rows += [r | {"config": pid, "path_action": path_action(ref, d)} for r in
                     _qrows(per, K, h_min, d, ref, f"ref{i}", True, cfg, threads)]
        # off-reference states: deviate shift minutes earlier, continue optimally, look at time t
        for i, t in enumerate(times):
            u = max(0, t - au["off_reference_shift_minutes"])
            du = ob.state_at(per.g, ref, u)
            alt = [x for x in ob.legal_actions(per.g, du, K, h_min) if x["legal"]
                   and x["action"] != path_action(ref, du)]
            if not alt:
                continue
            av = ob.action_values(per.g, du, K, h_min, seg_mb=cfg["budget"]["segment_mb"], threads=threads)
            a1 = next(x for x in av if x["action"] == alt[0]["action"])
            p1 = ob.full_path(ref, du, a1, per.hz.L)
            # the optimal continuation often rejoins the reference (same position, less cash) well before t:
            # audit the latest decision in (u, t] whose position or entry differs from the reference
            t_off, kind = _off_reference_time(per, ref, p1, u, t)
            d = ob.state_at(per.g, p1, t_off)
            rows += [r | {"config": pid, "path_action": path_action(p1, d), "off_ref_origin":
                          f"deviate {a1['action']} at t={u}", "off_ref_kind": kind} for r in
                     _qrows(per, K, h_min, d, p1, f"off{i}", False, cfg, threads)]
        w, lg = _witnesses(per, pid, K, h_min, ref, e_star, rows, au, cfg, threads)
        res = {"config": pid, "E_star": e_star, "rows": [{k: v for k, v in r.items() if k != "_path"} for r in rows],
               "witnesses": w, "local_global": lg, "seconds": time.perf_counter() - t_cfg}
        atomic_write_json(res, fn)
        allrows += res["rows"]
        witnesses += w
        local_global += lg
        log.info("audit %s: %d rows, %d witnesses, %.0fs", pid, len(rows), len(w), res["seconds"])
    df = pl.DataFrame([{k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and k in (
        "Q", "log_Q", "delta_log", "rel_effect", "replay_final", "replay_rel_diff", "state_cash", "state_q")
        else v) for k, v in r.items()} for r in allrows], infer_schema_length=None)
    atomic_write_parquet(df, per.dir / "audit_action_values.parquet")
    out = {"rows": len(allrows), "witnesses": witnesses, "local_global": local_global}
    atomic_write_json(out, per.dir / "audit_summary.json")
    return out


def _witnesses(per, pid, K, h_min, ref, e_star, rows, au, cfg, threads):
    """Deterministic W1 / W2 witnesses per epsilon (rule in configs/oracle_family.json), replayed."""
    order = {a: i for i, a in enumerate(ob.ACTIONS)}
    out, lg = [], []
    refrows = [r for r in rows if r["on_reference"] and r["legal"] and r["action"] != r["path_action"]]
    memo = {}                                   # (path, decision) -> action values, shared by the epsilons
    for eps in au["witness_epsilons"]:
        e_min = (1 - eps) * e_star
        adm = [r for r in refrows if ob.global_admissible(r["Q"], e_min)]
        rec = {"config": pid, "epsilon": eps, "E_star": e_star, "E_min": e_min,
               "log_threshold": math.log1p(-eps) if eps < 1 else -math.inf,
               "n_audited_alternatives": len(refrows), "n_admissible_alternatives": len(adm)}
        if not adm:
            out.append(rec | {"witness": "none among audited reference alternatives"})
            continue
        w1 = min(adm, key=lambda r: (r["Q"], r["t"], order[r["action"]]))
        path1 = w1["_path"]
        rep = replay(per.hz, path1, per.g.equity0)
        S = rep.summary
        out.append(rec | {"witness": "W1", "t": w1["t"], "action": w1["action"], "Q": w1["Q"],
                          "replay_final": S["equity_final"], "rel_loss_vs_E_star": 1 - S["equity_final"] / e_star,
                          "log_gap": math.log(S["equity_final"] / e_star), "n_trades": S["n_trades"],
                          "admissible_replay": bool(S["equity_final"] >= e_min * (1 - REL_TOL)),
                          "admissible_exact": bool(S["equity_final"] >= e_min),
                          "f_hmin_ok": _check_fh(path1, K, ob.eff_hold(h_min))})
        # W2: a second deviation on the W1 path against the same E_min
        later = [t for t in _audit_times(per, au["state_fractions"]) if t > w1["t"]]
        best2 = None
        for t in later:
            d = ob.state_at(per.g, path1, t)
            pa = path_action(path1, d)
            mk_ = (hashlib.sha256(path1.tobytes()).hexdigest(), t)
            if mk_ not in memo:
                memo[mk_] = ob.action_values(per.g, d, K, h_min, seg_mb=cfg["budget"]["segment_mb"], threads=threads)
            av = memo[mk_]
            for r_ in av:
                if r_["legal"] and r_["action"] != pa and ob.global_admissible(r_["Q"], e_min):
                    if best2 is None or (r_["Q"], t, order[r_["action"]]) < (best2[0]["Q"], best2[1].t,
                                                                              order[best2[0]["action"]]):
                        best2 = (r_, d)
            # local rule vs the global rule: loss measured against the best action of THIS state
            qmax = max((x["Q"] for x in av if x["legal"]), default=np.nan)
            for x in av:
                if x["legal"] and x["Q"] >= (1 - eps) * qmax and not ob.global_admissible(x["Q"], e_min):
                    lg.append({"config": pid, "epsilon": eps, "first_deviation_t": w1["t"],
                               "first_deviation_action": w1["action"], "t": t, "action": x["action"],
                               "local_loss": 1 - x["Q"] / qmax, "global_loss": 1 - x["Q"] / e_star,
                               "Q": x["Q"], "E_min": e_min,
                               "verdict": "locally within epsilon, globally inadmissible (detected)"})
        if best2 is None:
            out.append(rec | {"witness": "W2: none", "first": f"{w1['action']}@{w1['t']}",
                              "reason": "no admissible second deviation at the audited later decisions "
                                        f"({len(later)} checked) against the same E_min"})
        if best2 is not None:
            r2, d2 = best2
            p2 = ob.full_path(path1, d2, r2, per.hz.L)
            S2 = replay(per.hz, p2, per.g.equity0).summary
            out.append(rec | {"witness": "W2", "t": d2.t, "action": r2["action"], "first": f"{w1['action']}@{w1['t']}",
                              "Q": r2["Q"], "replay_final": S2["equity_final"],
                              "rel_loss_vs_E_star": 1 - S2["equity_final"] / e_star,
                              "log_gap": math.log(S2["equity_final"] / e_star), "n_trades": S2["n_trades"],
                              "admissible_replay": bool(S2["equity_final"] >= e_min * (1 - REL_TOL)),
                              "admissible_exact": bool(S2["equity_final"] >= e_min),
                              "f_hmin_ok": _check_fh(p2, K, ob.eff_hold(h_min))})
    return out, lg


def _check_fh(trades, K, h_eff) -> bool:
    n = len(trades)
    return bool((K is None or n <= K) and all(int(t["exit"]) - int(t["entry"]) >= h_eff for t in trades))


# ---------------------------------------------------------------- entry point
def run(stage: str = "all", threads: int | None = None) -> int:
    import numba
    cfg = oc.load_config("oracle_family.json")
    threads = threads or cfg["budget"]["threads"]
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    t0 = time.perf_counter()
    m = load_frozen()
    if stage in ("calibrate", "all"):
        run_calibration(cfg, m, threads)
    if stage in ("full", "all"):
        run_full(cfg, m, threads)
    if stage in ("audit", "all"):
        run_audit(cfg, m, threads)
    if stage in ("report", "all"):
        from .oracle_family_report import write_report
        write_report(cfg, m)
    log.info("oracle-family %s done in %.0fs", stage, time.perf_counter() - t0)
    return 0
