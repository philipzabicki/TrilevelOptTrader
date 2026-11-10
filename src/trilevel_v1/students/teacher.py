"""Stage B teacher of the v2 pilot: fresh mtm_v2 references and action-value targets of three Oracles
(docs/simple_students_v2_contract.md §5).

Per Oracle, in the fixed order of the config:
  * calibration reference: exact optimum of (K_calibration, h_min) on the calibration period (minutes before
    2026-08-01 only) with the mtm_v2 terminal (oracle_budget.solve_family), checked by the mtm replay;
  * targets: for every row the state of that reference, legality (mtm_v2), and every legal non-reference action
    valued by the exact batch search (oracle_bnb) on mtm_v2 relaxed bounds around the new reference, in
    checkpointed chunks; the table has the schema of oracle_action_targets (statuses, never 0 for a gap);
  * the evaluation-period reference X (the only computation reading holdout prices; never a training input).
The work runs in a worker process under a watchdog (`supervise`) that enforces the cumulative wall-clock and the
process-tree RAM budget of the config and terminates the tree at the limit; the clock persists across resumes."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import common as C
from . import v2common as V

CAL_DATA_HASH = "92ba48aab3a8c1d7"


def tdir(cfg) -> Path:
    d = V.run_dir(cfg) / "B" / "teacher"
    d.mkdir(parents=True, exist_ok=True)
    return d


def oracle_meta(cfg) -> dict:
    """f, h_min, K_calibration, K_eval of the pilot Oracles from the v1 plan (= targets manifest / registry)."""
    plan1 = json.loads((V.v1_dir(cfg) / "plan.json").read_text())
    out = {}
    for o in cfg["stage_b"]["oracles"]:
        po = plan1["oracles"][o]
        out[o] = {"f": po["f"], "h_min": po["h_min"], "h_eff": max(1, int(po["h_min"])),
                  "K_calibration": po["K_calibration"], "K_eval": po["K_eval"]}
    return out


def calibration_grid(m_full):
    from .. import oracle_budget as ob
    from .. import oracle_common as oc
    from ..market import horizon
    fam = oc.load_config("oracle_family.json")
    sp = fam["periods"]["calibration"]
    s, e = oc.iso_to_ns(sp["start"]), oc.iso_to_ns(sp["end"])
    i0, i1 = m_full.index_of(s), m_full.index_of(e)
    m = m_full.slice(i0, i1)
    if oc.data_hash(m) != CAL_DATA_HASH:
        raise RuntimeError("calibration data hash differs from the targets / registry")
    if int(m.t_ns[-1]) >= C.iso_to_ns("2026-08-01T00:00:00Z"):
        raise RuntimeError("calibration slice reaches 2026-08-01")
    hz = horizon(m)
    return m, hz, ob.prepare(hz, terminal=V.TERMINAL)


def eval_grid(cfg):
    from .. import oracle_budget as ob
    m, hz, _ = C.eval_grid(V.v1_dir(cfg))
    return m, hz, ob.prepare(hz, terminal=V.TERMINAL)


def _trades_df(tr) -> pl.DataFrame:
    return pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                         "side": tr["side"].astype(np.int8), "terminal": tr["terminal"].astype(bool)})


def _trades_of(df):
    from .. import oracle_budget as ob
    return ob._trades(list(zip(df["entry_idx"].to_list(), df["exit_idx"].to_list(), df["side"].to_list(),
                               df["terminal"].to_list())))


def reference(name: str, o: str, g, hz, K, h_eff: int, out: Path, threads: int, key: str) -> dict:
    """Exact mtm_v2 optimum of (K, h_eff) from FLAT / 10 000 at the period start; replay-checked."""
    from .. import oracle_budget as ob
    from ..replay import replay
    fj, fp = out / f"ref_{name}_{o}.json", out / f"ref_{name}_{o}.parquet"
    if fj.exists() and fp.exists():
        r = json.loads(fj.read_text())
        if r.get("key") == key and r.get("complete"):
            return dict(r, trades=_trades_of(pl.read_parquet(fp)))
    t0 = time.perf_counter()
    sol = ob.solve_family(g, K, h_eff, threads=threads, seg_mb=2000.0, ckpt_ram_mb=4000.0,
                          spill_dir=out / f"_spill_{name}_{o}",
                          progress=lambda k, r, s: V.log(f"  ref {name}/{o}: layer {k}/{r} {s:.0f}s") if k % 500 < threads
                          else None)
    rep = replay(hz, sol.trades, g.equity0, run_id=f"ref_{name}_{o}", terminal=V.TERMINAL)
    ef = rep.summary["equity_final"]
    rel = abs(ef / sol.objective - 1)
    hold_ok = all(int(t["exit"]) - int(t["entry"]) >= h_eff for t in sol.trades if not t["terminal"])
    ok = sol.status in ("EXACT", "TRIVIAL_FLAT") and rel <= 1e-9 and (K is None or len(sol.trades) <= K) and hold_ok
    if not ok:
        raise RuntimeError(f"reference {name}/{o} failed its checks (status {sol.status}, rel {rel:.2e})")
    r = {"key": key, "period": name, "oracle": o, "K": K, "h_eff": h_eff, "terminal_semantics": V.TERMINAL,
         "status": sol.status, "objective": float(sol.objective), "log_opt": math.log(sol.objective / g.equity0),
         "n_trades": int(sol.n_trades), "open_at_end": bool(len(sol.trades) and sol.trades[-1]["terminal"]),
         "replay_equity_final": float(ef), "replay_rel": rel, "seconds": time.perf_counter() - t0,
         "solver_stats": {k: v for k, v in sol.stats.items() if isinstance(v, (int, float, str, type(None)))},
         "summary": {k: v for k, v in rep.summary.items() if isinstance(v, (int, float, str, bool, type(None)))},
         "complete": True, "t": V.now()}
    atomic_write_parquet(_trades_df(sol.trades), fp)
    if name == "eval":
        atomic_write_parquet(pl.DataFrame({"t_ns": rep.path["t_ns"], "equity": rep.path["equity"]}),
                             out / f"ref_eval_{o}_equity.parquet")
    atomic_write_json(r, fj)
    return dict(r, trades=sol.trades)


class _P:
    def __init__(self, g, hz):
        self.g, self.hz, self.name = g, hz, "calibration"

    def manifest(self):
        return {"label_end_time": "2026-08-01T00:00:00Z"}


def _qhash(Q) -> str:
    import hashlib
    h = hashlib.sha256()
    for k in ("row", "action", "kind", "s0", "j0", "q0", "cb0", "r0", "t0"):
        h.update(np.ascontiguousarray(Q[k]).tobytes())
    return h.hexdigest()[:16]


def targets(o: str, meta: dict, g, hz, ref: dict, cfg: dict, out: Path, threads: int, key: str) -> dict:
    """mtm_v2 action values of every row of the calibration table (checkpointed chunks, resumable)."""
    from .. import oracle_action_targets as oat
    from .. import oracle_bnb as bb
    from .. import oracle_relaxed as orx
    from ..replay import replay
    fpart, ftab = out / f"partition_{o}.json", out / f"targets_{o}.parquet"
    if fpart.exists() and ftab.exists():
        p = json.loads(fpart.read_text())
        if p.get("key") == key and p.get("complete"):
            return p
    sc = cfg["stage_b"]["teacher"]["search"]
    tcfg = {"tolerance": {"q_log_exact": sc["q_log_exact"], "search_margin_rel": sc["search_margin_rel"],
                          "tail_slack_rel": sc["tail_slack_rel"], "replay_rel": sc["replay_rel"]}}
    t_start = time.perf_counter()
    K, h = meta["K_calibration"], meta["h_eff"]
    tr = ref["trades"]
    G = ref["objective"]
    G_log = math.log(G / g.equity0)
    st = oat.reference_states(g, tr)
    reasons, c_after = oat.legality(g, st, K, h)
    Q = oat.build_queries(g, st, reasons, c_after, K)
    n = len(Q["row"])
    V.log(f"  targets {o}: {n} queries, K={K} h={h}")
    t1 = time.perf_counter()
    rg = orx.rgrid(g, h)
    band = orx.solve_relaxed(rg, K, None if K is None else oat._r_ref(g.n, tr, K), B=sc["band_down"],
                             Bu=sc["band_up"], margin=sc["band_margin_minutes"], threads=threads,
                             progress=lambda r, R, s: V.log(f"    relaxed {r}/{R} {s:.0f}s") if r % 2000 < threads
                             else None)
    t_rel = time.perf_counter() - t1
    V.log(f"  relaxed {o}: {t_rel:.0f}s, band {band.nbytes() / 1e9:.2f} GB")
    ck = out / "_ckpt" / o
    ck.mkdir(parents=True, exist_ok=True)
    qh = _qhash(Q)
    mf = ck / "meta.json"
    if mf.exists() and json.loads(mf.read_text()).get("qhash") != qh:
        for f in ck.glob("chunk_*.npy"):
            f.unlink()
    atomic_write_json({"qhash": qh, "n": n, "key": key}, mf)
    CH = sc["chunk_queries"]
    OUT = np.zeros((n, bb.NOUT))
    t2 = time.perf_counter()
    resumed = 0
    for c0 in range(0, n, CH):
        c1 = min(n, c0 + CH)
        fn = ck / f"chunk_{c0 // CH:05d}.npy"
        if fn.exists():
            a = np.load(fn)
            if a.shape == (c1 - c0, bb.NOUT):
                OUT[c0:c1] = a
                resumed += c1 - c0
                continue
        sub = {k: v[c0:c1] for k, v in Q.items()}
        OUT[c0:c1] = bb.run_queries(rg, band, sub, margin=sc["search_margin_rel"], tol_tail=sc["tail_slack_rel"],
                                    maxl=sc["max_live_positions"])
        tmp = fn.with_suffix(".tmp.npy")
        np.save(tmp, OUT[c0:c1])
        os.replace(tmp, fn)
        el = time.perf_counter() - t2
        rate = (c1 - resumed) / max(el, 1e-9)
        V.log(f"    {o}: {c1}/{n} queries ({c1 / n:.1%}), {el:.0f}s, ETA {(n - c1) / max(rate, 1e-9) / 60:.1f} min")
    bad = np.flatnonzero(OUT[:, 2] == bb.OVERFLOW)
    first_over = int(len(bad))
    if len(bad):
        V.log(f"    {o}: {len(bad)} overflowed, retry with max_live {sc['retry_max_live_positions']}")
        sub = {k: v[bad] for k, v in Q.items()}
        OUT[bad] = bb.run_queries(rg, band, sub, margin=sc["search_margin_rel"], tol_tail=sc["tail_slack_rel"],
                                  maxl=sc["retry_max_live_positions"])
    t_q = time.perf_counter() - t2
    # replay check of a deterministic sample: forced action + optimal continuation booked by the mtm replay
    rng = np.random.default_rng(37)
    okq = np.flatnonzero((OUT[:, 2] == bb.OK) | (OUT[:, 2] == bb.GREEDY_FALLBACK))
    samp = []
    for i in (rng.choice(okq, min(8, len(okq)), replace=False) if len(okq) else []):
        t, a = int(Q["row"][i]), int(Q["action"][i])
        res, pth = bb.run_path(rg, band, Q["kind"][i], Q["s0"][i], Q["j0"][i], Q["q0"][i], Q["cb0"][i], Q["r0"][i],
                               Q["t0"][i], margin=sc["search_margin_rel"])
        fp = oat._full_path(tr, st, t, a, pth, g.L)
        rep = replay(hz, fp, g.equity0, terminal=V.TERMINAL)
        samp.append({"t": t, "action": oat.ACTIONS[a], "q_table": float(OUT[i, 0]), "q_path": float(res[0]),
                     "replay_final": float(rep.summary["equity_final"]),
                     "rel_replay_vs_path": float(rep.summary["equity_final"] / res[0] - 1),
                     "log_table_minus_path": float(np.log(OUT[i, 0]) - np.log(res[0]))})
    del band
    df, counts, tgt, qst = oat.build_table(_P(g, hz), {"oracle_id": o, "h_eff": h}, K, st, reasons, Q, OUT, G_log, tcfg)
    df = df.rename({"terminal_close_after": "terminal_valuation_after"})
    atomic_write_parquet(df, ftab)
    qs = pl.DataFrame({"decision_idx": Q["row"].astype(np.int32), "action": Q["action"], "q_lo": OUT[:, 0],
                       "q_hi": OUT[:, 1], "status": OUT[:, 2].astype(np.int8), "minutes": OUT[:, 3].astype(np.int32),
                       "max_live": OUT[:, 4].astype(np.int32)})
    atomic_write_parquet(qs, out / f"queries_{o}.parquet")
    st_counts = {bb.STATUS_NAMES.get(int(k), str(k)): int((OUT[:, 2] == k).sum()) for k in np.unique(OUT[:, 2])}
    import psutil
    mi = psutil.Process().memory_info()
    p = {"key": key, "oracle": o, "period": "calibration", "terminal_semantics": V.TERMINAL, **meta,
         "G_star": G, "G_star_log": G_log, "reference_trades": int(len(tr)), "counts": counts,
         "queries": n, "queries_resumed": resumed, "query_status": st_counts, "overflow_first_pass": first_over,
         "seconds_relaxed": t_rel, "seconds_queries": t_q, "seconds_total": time.perf_counter() - t_start,
         "replay_sample": samp,
         "replay_sample_ok": all(abs(s["rel_replay_vs_path"]) <= sc["replay_rel"] for s in samp),
         "peak_rss_gb_worker": getattr(mi, "peak_wset", mi.rss) / 1e9,
         "rows_complete": counts["rows_complete"], "rows": counts["rows_written"],
         "complete": True, "t": V.now(),
         "note": "pilot on the frozen campaign features (features not refitted for the new teacher)"}
    atomic_write_json(p, fpart)
    import shutil
    shutil.rmtree(ck, ignore_errors=True)
    return p


# ------------------------------------------------------------------------------------------------ worker / watchdog
def worker(threads: int) -> int:
    import numba
    from ..featgen.campaign4 import high_qos
    from ..market import load_frozen
    high_qos()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    cfg = V.load_config()
    out = tdir(cfg)
    key = V.code_hash(V.MOD_TEACHER)
    meta = oracle_meta(cfg)
    m_full = load_frozen()
    _, hz_c, g_c = calibration_grid(m_full)
    del m_full
    _, hz_e, g_e = eval_grid(cfg)
    for o in cfg["stage_b"]["oracles"]:                      # X references first (cheap, holdout only)
        mt = meta[o]
        r = reference("eval", o, g_e, hz_e, mt["K_eval"], mt["h_eff"], out, threads, key)
        V.log(f"eval X {o}: {r['status']} return {r['objective'] / 1e4 - 1:+.4f} trades {r['n_trades']} "
              f"({r['seconds']:.0f}s)")
    for o in cfg["stage_b"]["oracles"]:
        mt = meta[o]
        r = reference("calibration", o, g_c, hz_c, mt["K_calibration"], mt["h_eff"], out, threads, key)
        V.log(f"calibration reference {o}: log_opt {r['log_opt']:.4f} trades {r['n_trades']} ({r['seconds']:.0f}s)")
        p = targets(o, mt, g_c, hz_c, r, cfg, out, threads, key)
        V.log(f"targets {o}: rows complete {p['rows_complete']}/{p['rows']} statuses {p['query_status']} "
              f"({p['seconds_total']:.0f}s)")
    return 0


def status(cfg) -> dict:
    out = tdir(cfg)
    key = V.code_hash(V.MOD_TEACHER)
    st = {"oracles": {}}
    for o in cfg["stage_b"]["oracles"]:
        d = {}
        for nm in ("eval", "calibration"):
            f = out / f"ref_{nm}_{o}.json"
            d[f"ref_{nm}"] = (json.loads(f.read_text()).get("key") == key) if f.exists() else False
        f = out / f"partition_{o}.json"
        d["targets"] = (json.loads(f.read_text()).get("key") == key) if f.exists() else False
        ck = out / "_ckpt" / o
        d["checkpoint_chunks"] = len(list(ck.glob("chunk_*.npy"))) if ck.exists() else 0
        st["oracles"][o] = d
    f = out / "budget.json"
    st["budget"] = json.loads(f.read_text()) if f.exists() else None
    st["complete"] = all(v["ref_eval"] and v["ref_calibration"] and v["targets"] for v in st["oracles"].values())
    st["key"] = key
    return st


def supervise(cfg, threads: int) -> dict:
    """Run the worker under the cumulative clock / RAM budget of the config. A reached limit is never reopened."""
    bc = cfg["stage_b"]["teacher"]["budget"]
    out = tdir(cfg)
    clk = V.Clock(out / "budget.json", bc["wall_seconds"], bc["ram_gb_process_tree"], bc["scope"])
    st = status(cfg)
    if st["complete"]:
        clk.save(status="COMPLETE")
        return status(cfg)
    if clk.remaining() <= 0 or clk.d.get("status") == "PARTIAL_BUDGET_LIMIT":
        V.log("teacher budget exhausted: PARTIAL_BUDGET_LIMIT (not reopened)")
        clk.save(status="PARTIAL_BUDGET_LIMIT")
        return status(cfg)
    clk.start()
    logf = open(out / "worker.log", "a", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(C.ROOT / "src"), PYTHONIOENCODING="utf-8", NUMBA_NUM_THREADS=str(threads),
               OMP_NUM_THREADS=str(threads))
    cmd = [sys.executable, "-u", "-m", "trilevel_v1.students.v2run", "--teacher-worker", "--threads", str(threads)]
    reason, rc, peak = V.run_budgeted(cmd, env, str(C.ROOT), clk, logf, label="teacher")
    logf.close()
    st = status(cfg)
    if reason:
        clk.stop("PARTIAL_BUDGET_LIMIT", peak_tree_rss_gb=peak, limit_reason=reason)
    elif rc != 0:
        clk.stop("WORKER_ERROR", peak_tree_rss_gb=peak, returncode=rc)
    else:
        clk.stop("COMPLETE" if st["complete"] else "INCOMPLETE", peak_tree_rss_gb=peak)
    return status(cfg)
