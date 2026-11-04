"""Epsilon semantics of the Oracle family and the epsilon correction run (relative log growth, v2).

    python -m hlhist oracle-epsilon --stage run|report|all [--threads 14]

docs/oracle_family_contract.md §5, configs/oracle_epsilon_v2.json. The correction changes only the meaning of
epsilon and what depends on it (thresholds, masks, witnesses); f, h_min, costs, execution and the optimum
(E_star, the reference path, Q values) are untouched and read back from the finished family run.

    G = log(E_terminal) - log(E_initial)                      (always from the start of the whole period)
    relative_log_growth_v2       (current):    G_min = (1 - eps) * G_star,          0 <= eps <= 1
    terminal_equity_fraction_v1  (historical): G_min = G_star + log1p(-eps),        0 <= eps < 1

All thresholds and comparisons are in logs; E_star is never rebuilt as exp(G_star). The arithmetic tolerance
(absolute, log units) is a separate, reported quantity and never part of epsilon. Not part of the family code
hash: nothing here changes a point result."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

log = logging.getLogger(__name__)
V1 = "terminal_equity_fraction_v1"
V2 = "relative_log_growth_v2"
SEMANTICS = (V1, V2)
OUT_SUBDIR = "epsilon_" + V2
ACCEPTED, REJECTED, UNRESOLVED = "ACCEPTED", "REJECTED", "UNRESOLVED"


# ---------------------------------------------------------------- the rule (pure functions)
def growth(equity: float, equity0: float) -> float | None:
    """G = log(E) - log(E0); None for a non-positive or non-finite equity (no finite log, never a witness)."""
    if equity is None or not math.isfinite(equity) or equity <= 0:
        return None
    return math.log(equity) - math.log(equity0)


def g_min(g_star: float, eps: float, semantics: str = V2) -> float:
    """Global threshold in G units, fixed for the whole path from the optimum of the same (f, h_min) pair."""
    if semantics not in SEMANTICS:
        raise ValueError(f"unknown epsilon semantics {semantics!r} (ambiguous: resolve from the run's contract)")
    if g_star is None or not math.isfinite(g_star):
        raise ValueError(f"G_star must be finite, got {g_star!r}")
    if semantics == V1:
        if not 0 <= eps <= 1:
            raise ValueError(f"epsilon {eps} outside [0, 1] ({V1})")
        return g_star + math.log1p(-eps) if eps < 1 else -math.inf
    if not 0 <= eps <= 1:
        raise ValueError(f"epsilon {eps} outside [0, 1] ({V2})")
    if g_star < 0:
        # FLAT is legal, so a correct optimum has G_star >= 0: a negative one is a problem of the reference
        raise ValueError(f"G_star = {g_star} < 0 although FLAT is admissible: explain the reference, "
                         "do not flip the inequality or use abs()")
    return (1.0 - eps) * g_star


def degenerate(g_star: float, tol: float) -> str | None:
    """G_star = 0 (within the arithmetic tolerance): the v2 threshold is 0 for every epsilon."""
    if abs(g_star) <= tol:
        return f"G_star = {g_star:.3e} within the arithmetic tolerance {tol:g}: G_min = 0 for every epsilon"
    return None


def admissible(g: float | None, gmin: float, tol: float = 0.0) -> bool:
    """g >= G_min (tol = 0: exact solver values; tol > 0: replayed values within the arithmetic tolerance)."""
    if g is None or not math.isfinite(g):
        return False
    return g >= gmin - tol


def wealth_loss_equivalent(eps: float, g_star: float) -> float:
    """Loss of final equity vs E_star that the v2 threshold allows: 1 - exp(-eps * G_star). Not a loss vs E0."""
    return 0.0 - math.expm1(-eps * g_star)                 # 0.0 - : no negative zero at eps = 0


def growth_regret_fraction(g_star: float, g: float, tol: float) -> float | None:
    """(G_star - G) / G_star; undefined (None) when G_star is 0 within the tolerance."""
    if g is None or g_star <= tol:
        return None
    return (g_star - g) / g_star


def epsilon_required(g_star: float, g: float | None, tol: float) -> tuple[float | None, str]:
    """Smallest v2 epsilon admitting a value g (exact G_star only). Values > 1 are reported, not clipped."""
    if g is None or not math.isfinite(g):
        return None, "no finite value (illegal action or non-positive equity)"
    if g_star <= tol:
        return None, "degenerate: G_star = 0 (threshold 0 for every epsilon)"
    if abs(g_star - g) <= tol:
        return 0.0, "tie with the optimum within the arithmetic tolerance"
    if g > g_star:
        return None, f"value above the certified optimum by {g - g_star:.3e} (check precision / reference)"
    e = (g_star - g) / g_star
    return e, ("above 1: not admissible for any epsilon in [0, 1]" if e > 1 else "")


def classify_path(g: float | None, lo: float, hi: float, eps: float, tol: float = 0.0) -> str:
    """A complete legal path with result g against an optimum known only as lo <= G_star <= hi (v2).
    ACCEPTED iff g >= c*hi, REJECTED iff g < c*lo, otherwise UNRESOLVED (c = 1 - eps; epsilon = 1 -> 0)."""
    if lo > hi:
        raise ValueError(f"bounds [{lo}, {hi}] inverted")
    if g is None or not math.isfinite(g):
        return REJECTED
    t_lo, t_hi = g_min(lo, eps), g_min(hi, eps)
    if g >= t_hi - tol:
        return ACCEPTED
    if g < t_lo - tol:
        return REJECTED
    return UNRESOLVED


def classify_q(q_lo: float, q_hi: float, lo: float, hi: float, eps: float, lo_has_witness: bool,
               tol: float = 0.0) -> str:
    """Does a continuation after an action reach G_min? Q known as [q_lo, q_hi] (same G units).
    ACCEPTED needs q_lo >= c*hi AND a reachable continuation behind q_lo; REJECTED iff q_hi < c*lo."""
    if q_lo > q_hi or lo > hi:
        raise ValueError("bounds inverted")
    t_lo, t_hi = g_min(lo, eps), g_min(hi, eps)
    if lo_has_witness and q_lo >= t_hi - tol:
        return ACCEPTED
    if q_hi < t_lo - tol:
        return REJECTED
    return UNRESOLVED


# ---------------------------------------------------------------- correction run
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _parse_pid(pid: str):
    f_s, h_s = pid[1:].split("_h")
    return (None if f_s == "unl" else float(f_s)), int(h_s)


def _points(per) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(per.dir.glob("point_K*_h*.json"))]


def _status_of(pt: dict, e0: float, tol: float) -> dict:
    """G_star (or its bounds) of a family point, from the replayed results (full precision)."""
    if pt["status"] == "BOUNDS_ONLY":
        lo = growth(pt["bounds"]["lower_objective"], e0)
        hi = growth(pt["bounds"]["upper_objective"], e0)
        return {"exact": False, "L_star": lo, "U_star": hi, "G_star": None}
    g = growth(pt["objective"], e0)
    return {"exact": True, "L_star": g, "U_star": g, "G_star": g, "degenerate": degenerate(g, tol)}


def candidate_paths(per, points: list[dict], e0: float, tol: float, eps_grid) -> list[dict]:
    """Every computed complete path (optimum / BOUNDS lower-bound path / FLAT) that is legal for a target pair
    (N <= K, holds >= h_eff, checked on its trades) classified against the target's G_star or [L*, U*]."""
    from .oracle_family import _check_fh, load_trades
    trades = {p["pair_key"]: load_trades(per, p) for p in points}
    out = []
    for tgt in points:
        st = _status_of(tgt, e0, tol)
        K, h = tgt["K"], tgt["h_eff"]
        for c in points:
            if not _check_fh(trades[c["pair_key"]], K, h):
                continue
            g = growth(c["replay"]["equity_final"], e0)
            rec = {"target": tgt["point_id"], "target_status": tgt["status"], "candidate": c["point_id"],
                   "candidate_status": c["status"], "candidate_path": "lower-bound path" if c["status"] ==
                   "BOUNDS_ONLY" else "optimum", "G_candidate": g, "N_candidate": c["n_trades"],
                   "L_star": st["L_star"], "U_star": st["U_star"]}
            for eps in eps_grid:
                rec[f"eps_{eps:g}"] = classify_path(g, st["L_star"], st["U_star"], eps, tol)
            out.append(rec)
    return out


def _witness_search(per, pid, K, h_min, ref, g_star, refrows, cfg, cfg2, threads, memo, tol, e0):
    """W1 / W2 / local-vs-global per v2 epsilon (rule of configs/oracle_epsilon_v2.json), every witness replayed."""
    from . import oracle_budget as ob
    from .oracle_family import _audit_times, _check_fh, path_action
    from .replay import replay
    order = {a: i for i, a in enumerate(ob.ACTIONS)}
    seg = cfg["budget"]["segment_mb"]
    later_all = _audit_times(per, cfg["audit"]["state_fractions"])
    wit, lg = [], []

    def av_at(path, t):
        key = (hashlib.sha256(path.tobytes()).hexdigest(), t)
        if key not in memo:
            d = ob.state_at(per.g, path, t)
            memo[key] = (d, ob.action_values(per.g, d, K, h_min, seg_mb=seg, threads=threads))
        return memo[key]

    def check(path, g_thr, label, base):
        S = replay(per.hz, path, per.g.equity0).summary
        gf = growth(S["equity_final"], e0)
        return base | {"witness": label, "replay_final": S["equity_final"], "G_replay": gf,
                       "growth_lost_fraction": growth_regret_fraction(g_star, gf, tol),
                       "wealth_loss_vs_E_star": -math.expm1(gf - g_star) if gf is not None else None,
                       "n_trades": S["n_trades"], "admissible_exact": admissible(gf, g_thr),
                       "admissible_tol": admissible(gf, g_thr, tol), "f_hmin_ok": _check_fh(path, K, ob.eff_hold(h_min))}

    for eps in cfg2["epsilon"]["grid"]:
        thr = g_min(g_star, eps)
        adm = [r for r in refrows if admissible(r["G"], thr)]
        rec = {"config": pid, "epsilon_semantics": V2, "epsilon": eps, "G_star": g_star, "G_min": thr,
               "wealth_loss_equivalent": wealth_loss_equivalent(eps, g_star),
               "n_audited_alternatives": len(refrows), "n_admissible_alternatives": len(adm)}
        if not adm:
            wit.append(rec | {"witness": "none among audited reference alternatives"})
            continue
        w1 = min(adm, key=lambda r: (r["Q"], r["t"], order[r["action"]]))
        d1, av1 = av_at(ref, w1["t"])
        r1 = next(x for x in av1 if x["action"] == w1["action"])
        if r1["Q"] != w1["Q"]:
            raise RuntimeError(f"{pid} t={w1['t']} {w1['action']}: recomputed Q {r1['Q']!r} != audit {w1['Q']!r}")
        p1 = ob.full_path(ref, d1, r1, per.hz.L)
        wit.append(check(p1, thr, "W1", rec | {"t": w1["t"], "state": w1["state"], "action": w1["action"],
                                                "Q_log": w1["G"]}))
        best2 = None
        later = [t for t in later_all if t > w1["t"]]
        for t in later:
            d, av = av_at(p1, t)
            pa = path_action(p1, d)
            for x in av:
                gx = growth(x["Q"], e0) if x["legal"] else None
                if x["legal"] and x["action"] != pa and admissible(gx, thr):
                    if best2 is None or (x["Q"], t, order[x["action"]]) < (best2[0]["Q"], best2[1].t,
                                                                           order[best2[0]["action"]]):
                        best2 = (x, d)
            # local (renewed) rule vs the global rule: Q_log >= (1 - eps) * the best Q_log of THIS state
            gl = [growth(x["Q"], e0) for x in av if x["legal"]]
            gmax = max((v for v in gl if v is not None), default=None)
            for x in av:
                gx = growth(x["Q"], e0) if x["legal"] else None
                if gx is not None and gmax is not None and gx >= (1 - eps) * gmax and not admissible(gx, thr):
                    lg.append({"config": pid, "epsilon_semantics": V2, "epsilon": eps,
                               "first_deviation": f"{w1['action']}@{w1['t']}", "t": t, "action": x["action"],
                               "Q_log": gx, "G_min": thr, "local_best_Q_log": gmax,
                               "verdict": "locally within epsilon, globally inadmissible (detected)"})
        if best2 is None:
            wit.append(rec | {"witness": "W2: none", "first": f"{w1['action']}@{w1['t']}",
                              "reason": f"no admissible second deviation at the {len(later)} audited later "
                                        "decisions against the same G_min"})
        else:
            x, d2 = best2
            p2 = ob.full_path(p1, d2, x, per.hz.L)
            wit.append(check(p2, thr, "W2", rec | {"t": d2.t, "action": x["action"],
                                                    "first": f"{w1['action']}@{w1['t']}",
                                                    "Q_log": growth(x["Q"], e0)}))
    return wit, lg


def run_correction(threads: int) -> dict:
    from . import oracle_common as oc
    from .market import load_frozen
    from . import oracle_budget as ob
    from .oracle_family import NAME as FAM, K_of, Period, _peak_mb, code_hash, load_trades
    t0 = time.perf_counter()
    cfg2 = oc.load_config("oracle_epsilon_v2.json")
    fam = oc.load_config("oracle_family.json")
    tol = cfg2["arithmetic_tolerance_log"]
    e0 = fam["equity0_usdc"]
    m = load_frozen()
    per = Period(m, "full", fam["periods"]["full"])
    src = cfg2["source"]
    if per.key != src["results_key"]:
        raise RuntimeError(f"family results key {per.key} != frozen source {src['results_key']}: data or "
                           "transition code changed, the Q values cannot be reused without re-solving")
    out_dir = per.dir / OUT_SUBDIR
    out_dir.mkdir(exist_ok=True)
    points = _points(per)
    by_id = {p["point_id"]: p for p in points}
    grid = cfg2["epsilon"]["grid"]

    # 1. every family point: G_star or [L*, U*], v2 thresholds (exact or an interval)
    thr_rows = []
    for p in points:
        st = _status_of(p, e0, tol)
        for eps in grid:
            thr_rows.append({"point_id": p["point_id"], "K": p["K"], "h_eff": p["h_eff"], "status": p["status"],
                             "epsilon_semantics": V2, "epsilon": eps, "G_star": st["G_star"],
                             "L_star": st["L_star"], "U_star": st["U_star"],
                             "G_min_lo": g_min(st["L_star"], eps), "G_min_hi": g_min(st["U_star"], eps),
                             "degenerate": st.get("degenerate")})
    # 2. complete computed paths vs every pair
    cand = candidate_paths(per, points, e0, tol, grid)

    # 3. the sampled Q audit: reuse the 153 action rows (full-precision Q), new masks
    au = fam["audit"]
    rows, wit, lg, old_lg, provenance = [], [], [], [], []
    memo_all = {}
    for pid in src["audit_configs"]:
        fn = per.dir / f"audit_{pid}.json"
        res = json.loads(fn.read_text(encoding="utf-8"))
        provenance.append({"file": fn.name, "sha256_16": _sha(fn), "epsilon_semantics": V1,
                           "semantics_evidence": src["source_semantics_evidence"]})
        f, h_min = _parse_pid(pid)
        K = K_of(f, per.D)
        pk = f"K{'unl' if K is None else K}_h{ob.eff_hold(h_min)}"
        pt = json.loads((per.dir / f"point_{pk}.json").read_text(encoding="utf-8"))
        if pt["status"] != "EXACT" or pt["objective"] != res["E_star"]:
            raise RuntimeError(f"{pid}: point status {pt['status']} / E_star changed since the audit")
        g_star = growth(res["E_star"], e0)
        crow = []
        for r in res["rows"]:
            gq = growth(r["Q"], e0) if r["legal"] else None
            if gq is not None and abs(gq - r["log_Q"]) > 1e-12 * max(1.0, abs(gq)):
                raise RuntimeError(f"{pid} {r['state']} {r['action']}: log_Q {r['log_Q']} != log(Q/E0) {gq}")
            er, note = epsilon_required(g_star, gq, tol) if r["legal"] else (None, "illegal: " + str(r["reason"]))
            x = {"config": pid, "state": r["state"], "t": r["t"], "on_reference": r["on_reference"],
                 "off_ref_kind": r.get("off_ref_kind"), "action": r["action"], "path_action": r["path_action"],
                 "is_path_action": r["action"] == r["path_action"], "legal": r["legal"], "reason": r["reason"],
                 "Q": r["Q"] if r["legal"] else None, "log_Q_terminal": math.log(r["Q"]) if r["legal"] else None,
                 "Q_log": gq, "delta_log": r["delta_log"] if r["legal"] else None,
                 "replay_rel_diff": r["replay_rel_diff"] if r["legal"] else None, "G_star": g_star,
                 "epsilon_required_" + V2: er, "epsilon_required_note": note,
                 "growth_lost_fraction": growth_regret_fraction(g_star, gq, tol) if gq is not None else None,
                 "wealth_loss_vs_E_star": -math.expm1(gq - g_star) if gq is not None else None}
            for eps in grid:
                x[f"admissible_{V2}_eps_{eps:g}"] = admissible(gq, g_min(g_star, eps)) if r["legal"] else None
            for eps in cfg2["old_grid_" + V1]:
                x[f"admissible_{V1}_eps_{eps:g}"] = admissible(gq, g_min(g_star, eps, V1)) if r["legal"] else None
            crow.append(x)
        rows += crow
        for x in res["local_global"]:
            gq = growth(x["Q"], e0)
            er, note = epsilon_required(g_star, gq, tol)
            old_lg.append({"config": pid, "epsilon_semantics_of_case": V1, "epsilon_v1": x["epsilon"],
                           "first_deviation": f"{x['first_deviation_action']}@{x['first_deviation_t']}",
                           "t": x["t"], "action": x["action"], "local_loss_v1": x["local_loss"],
                           "global_loss_v1": x["global_loss"], "Q_log": gq, "G_star": g_star,
                           "epsilon_required_" + V2: er, "note": note}
                          | {f"admissible_{V2}_eps_{e:g}": admissible(gq, g_min(g_star, e)) for e in grid})
        if pid in cfg2["witness_configs"]:
            t1 = time.perf_counter()
            ref = load_trades(per, pt)
            refrows = [x for x in crow if x["on_reference"] and x["legal"] and not x["is_path_action"]]
            refrows = [{"t": x["t"], "state": x["state"], "action": x["action"], "Q": x["Q"], "G": x["Q_log"]}
                       for x in refrows]
            memo = memo_all.setdefault(pid, {})
            w, l_ = _witness_search(per, pid, K, h_min, ref, g_star, refrows, fam, cfg2, threads, memo, tol, e0)
            wit += w
            lg += l_
            log.info("epsilon v2 witnesses %s: %d records, %d local/global, %.0fs", pid, len(w), len(l_),
                     time.perf_counter() - t1)

    atomic_write_parquet(pl.DataFrame(rows, infer_schema_length=None), out_dir / "audit_action_values_v2.parquet")
    atomic_write_parquet(pl.DataFrame(thr_rows, infer_schema_length=None), out_dir / "thresholds_v2.parquet")
    atomic_write_parquet(pl.DataFrame(cand, infer_schema_length=None), out_dir / "candidate_paths_v2.parquet")
    summary = {"epsilon_semantics": V2, "config": "configs/oracle_epsilon_v2.json", "config_hash":
               oc.config_hash("oracle_epsilon_v2.json"), "family_config": FAM,
               "period": per.manifest(), "results_key": per.key, "code_hash_family": code_hash(),
               "source_files": provenance, "provenance_note": cfg2["source"]["provenance_note"],
               "n_action_rows": len(rows), "n_states": len({(r["config"], r["state"]) for r in rows}),
               "witnesses": wit, "local_global": lg, "old_local_global_reclassified": old_lg,
               "seconds": time.perf_counter() - t0, "peak_mb": _peak_mb(), "threads": threads}
    atomic_write_json(summary, out_dir / "epsilon_v2_summary.json")
    log.info("epsilon v2 correction done: %d rows, %d witnesses, %.0fs", len(rows), len(wit), summary["seconds"])
    return summary


def run(stage: str = "all", threads: int | None = None) -> int:
    import numba
    threads = threads or 14
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    if stage in ("run", "all"):
        run_correction(threads)
    if stage in ("report", "all"):
        from .oracle_epsilon_report import write_report
        write_report()
    return 0
