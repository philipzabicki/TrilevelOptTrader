"""Oracle V1 stage 1-2: solver audit + full reference run on the frozen range.

    python -m hlhist oracle-reference

Steps: load the frozen stage-4 inputs; solve every registered Oracle on the full range (diagnostic only, no
OOS meaning); replay each in the verified accounting and compare with the solver; re-run and re-chunk the
reference; LONG/SHORT holds and FLAT in the identical contract (plus the stage-4 window for the difference);
scaling of states/time/memory with N; targets/trades/ledger/equity to Parquet (data/results, not in git);
small CSV samples, figures and reports/oracle_v1_solver_audit.md."""
from __future__ import annotations

import json
import logging
import time
import tracemalloc
from datetime import datetime, timezone

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet, atomic_write_text

from . import oracle_common as oc
from .market import NS_MIN, horizon, load_frozen
from .oracle_solver import OracleParams, solve
from .oracle_targets import build_targets
from .replay import replay

log = logging.getLogger(__name__)
NAME = "oracle_v1"
REL_TOL = 1e-9                 # money, full run (declared in configs/oracle_v1.json before the run)


def params_from(o: dict, equity0: float = 10_000.0) -> OracleParams:
    return OracleParams(oracle_id=o["oracle_id"], min_hold=int(o["min_hold"]), min_edge=float(o["min_edge"]),
                        edge_on=bool(o["edge_on"]), virtual_fee=float(o["virtual_fee"]), equity0=equity0)


def compare(sol, rep) -> dict:
    """Solver vs replay per trade. Actions/times/prices are identical by construction (the replay takes the
    solver's entry/exit/side and books them itself); q and cash are compared, mismatches explained."""
    tr = rep.trades.filter(pl.col("status") == "filled")
    out = {"trades_solver": int(sol.n_trades), "trades_replay": len(tr),
           "entries_refused": int((rep.trades["status"] == "entry_refused").sum())}
    if sol.detail is None or len(tr) != sol.n_trades:
        out["consistent"] = False
        return out
    same_actions = (np.array_equal(tr["entry_idx"].to_numpy(), sol.trades["entry"])
                    and np.array_equal(tr["exit_idx"].to_numpy(), sol.trades["exit"])
                    and np.array_equal(tr["side"].to_numpy(), sol.trades["side"]))
    q_r, q_s = np.abs(tr["qty"].to_numpy()), sol.detail["qty"]
    cb_r, cb_s = tr["cash_before"].to_numpy(), sol.detail["cash_before"]
    rel_cb = np.abs(cb_r / cb_s - 1)
    ca_r = cb_r + tr["net"].to_numpy()
    rel_ca = np.abs(ca_r / sol.detail["cash_after"] - 1)
    mis = np.flatnonzero(q_r != q_s)
    rel_q = np.abs(q_r / q_s - 1)
    # a q difference is "explained" when the unrounded size differs by the cash difference and a lot boundary
    # (or the float spacing of q itself, above 2**53 lots) lies in between
    lot = 1e-5
    expl = rel_q[mis] <= rel_cb[mis] + lot / q_s[mis] + 4 * np.finfo(float).eps
    final_rel = abs(rep.summary["equity_final"] / sol.objective - 1)
    out.update({"same_actions": bool(same_actions), "q_exact": int(len(q_r) - len(mis)), "q_mismatch": int(len(mis)),
                "first_q_mismatch_trade": int(mis[0]) if len(mis) else None,
                "equity_at_first_q_mismatch": float(cb_r[mis[0]]) if len(mis) else None,
                "q_mismatch_max_rel": float(rel_q.max()) if len(rel_q) else 0.0,
                "q_mismatch_explained": int(expl.sum()), "cash_before_max_rel": float(rel_cb.max()),
                "cash_after_max_rel": float(rel_ca.max()), "final_equity_rel_diff": final_rel,
                "accounting_residual_rel": abs(rep.summary["accounting_residual"]) / rep.summary["equity_final"],
                "path_vs_ledger_final": rep.summary["path_vs_ledger_final"],
                "max_entry_exposure_after_fee": rep.summary["max_entry_exposure_after_fee"]})
    out["consistent"] = bool(same_actions and final_rel <= REL_TOL and rel_ca.max() <= REL_TOL
                             and len(mis) == int(expl.sum()) and out["accounting_residual_rel"] <= REL_TOL
                             and out["max_entry_exposure_after_fee"] <= 1 + 1e-12)
    return out


def scaling(m, sizes=(10_000, 50_000, 100_000, 200_000, 400_000, None), reps: int = 3) -> list[dict]:
    rows = []
    solve(horizon(m.slice(0, 2000)), OracleParams())        # JIT warm-up (cached on disk afterwards)
    for n in sizes:
        hz = horizon(m if n is None else m.slice(0, n))
        for p in (OracleParams(), OracleParams(oracle_id="O08_edge100bp", min_edge=0.01, edge_on=True)):
            ts = []
            for _ in range(reps):
                tracemalloc.start()
                t0 = time.perf_counter()
                s = solve(hz, p)
                ts.append(time.perf_counter() - t0)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            rows.append({"minutes": hz.n, "oracle_id": p.oracle_id, "seconds_median": float(np.median(ts)),
                         "seconds_min": float(min(ts)), "seconds_max": float(max(ts)),
                         "lines_created": s.stats["lines_created"], "queries": s.stats["queries"],
                         "segment_inserts": s.stats["segment_inserts"], "state_mb": s.stats["state_bytes"] / 1e6,
                         "traced_peak_mb": peak / 1e6, "trades": s.n_trades})
    return rows


def _path_frame(path: dict) -> pl.DataFrame:
    return pl.DataFrame({k: v for k, v in path.items()}).with_columns(
        pl.col("t_ns").cast(pl.Datetime("ns", "UTC")).alias("minute_start")).drop("t_ns")


def run() -> int:
    t_start = time.perf_counter()
    rep_dir, fig_dir, tab_dir = oc.report_dirs(NAME)
    m = load_frozen()
    hz = horizon(m)
    pop = oc.load_config("oracle_population.json")
    contract = oc.load_config("oracle_v1.json")
    key = f"{oc.data_hash(m)}_{oc.code_hash()}"
    out = oc.results_root() / "reference" / key
    out.mkdir(parents=True, exist_ok=True)
    log.info("frozen range: %d minutes, executable %d, terminal minute %d", hz.n, hz.flags["executable_minutes"], hz.L)

    # ---- reference Oracle: solve, re-run, re-chunk, replay
    p0 = params_from(pop["oracles"][0])
    sol = solve(hz, p0)
    again = solve(hz, p0)
    chunks = {c: solve(hz, p0, chunk=c) for c in (256, 4096, 65_536)}
    determinism = {"rerun_identical": bool(np.array_equal(again.trades, sol.trades) and again.objective == sol.objective),
                   "chunks_identical": {str(c): bool(np.array_equal(s.trades, sol.trades) and s.objective == sol.objective)
                                        for c, s in chunks.items()}}
    t0 = time.perf_counter()
    r0 = replay(hz, sol.trades, p0.equity0, run_id="O00_ref_full")
    replay_s = time.perf_counter() - t0
    r0b = replay(hz, sol.trades, p0.equity0, run_id="O00_ref_full")
    determinism["replay_rerun_identical"] = bool(r0.ledger.equals(r0b.ledger))
    cmp0 = compare(sol, r0)

    # ---- every registered Oracle on the full range (diagnostic: hindsight potential, solver behaviour)
    fam = []
    sols = {p0.oracle_id: (sol, r0)}
    for o in pop["oracles"]:
        p = params_from(o)
        s, r = sols.get(p.oracle_id) or (lambda s_: (s_, replay(hz, s_.trades, p.equity0, run_id=p.oracle_id)))(
            solve(hz, p))
        sols[p.oracle_id] = (s, r)
        # solver consistency in its own optimisation model (virtual fee booked by the replay machinery)
        c = compare(s, r if p.virtual_fee == 0 else replay(hz, s.trades, p.equity0, run_id=p.oracle_id + "_vcheck",
                                                            check_virtual_fee=p.virtual_fee))
        S = r.summary
        fam.append({"oracle_id": p.oracle_id, "solver_status": s.status, "solver_seconds": s.stats["seconds"],
                    "optimization_score_log": float(np.log(s.objective / p.equity0)),
                    "log_return": S["log_return"], "trades": S["n_trades"], "fills": S["n_fills"],
                    "exposure_frac": S["exposure_frac"], "long_frac": S["long_frac"], "short_frac": S["short_frac"],
                    "fees_over_gross_price_pnl": S["fees"] / S["price_pnl"] if S["price_pnl"] else np.nan,
                    "funding_over_equity_final": S["funding"] / S["equity_final"],
                    "max_drawdown_close": S["max_drawdown_close"], "median_hold_min": float(np.median(
                        r.trades["exit_idx"].to_numpy() - r.trades["entry_idx"].to_numpy())) if S["n_trades"] else 0,
                    "virtual_penalty_on_real_fills_over_equity_final": p.virtual_fee * S["turnover_notional"] / S[
                        "equity_final"], "replay_consistent": c["consistent"], "q_mismatch": c.get("q_mismatch"),
                    "final_equity_rel_diff": c.get("final_equity_rel_diff")})
    fam_df = pl.DataFrame(fam)

    # ---- holds / FLAT in the identical contract, and the stage-4 window
    first = int(np.flatnonzero(hz.exe)[0])
    dt = sol.trades.dtype
    holds = {}
    for name, s in (("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
        holds[name] = replay(hz, np.array([(first, hz.L + 1, s, True)], dtype=dt), run_id=name).summary
    holds["FLAT"] = replay(hz, np.zeros(0, dtype=dt), run_id="FLAT").summary
    stage4_first = int(np.flatnonzero(m.valid)[0])
    stage4 = {}
    for name, s in (("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
        stage4[name] = replay(hz, np.array([(stage4_first, hz.L + 1, s, True)], dtype=dt), run_id=name + "_stage4",
                              check_contract=False).summary
    import csv
    with open(oc.config.REPO_ROOT / "reports/tables/hyperliquid_control_backtest/results.csv", encoding="utf-8") as f:
        st4 = {r["scenario"]: r for r in csv.DictReader(f)}
    hold_cmp = {name: {"oracle_v1_contract": {k: holds[name][k] for k in ("equity_final", "net_return", "price_pnl",
                                                                         "fees", "funding")},
                       "stage4_window_replayed": {k: stage4[name][k] for k in ("equity_final", "net_return")},
                       "stage4_report_equity_final": float(st4[name]["equity_final"]),
                       "oracle_not_worse": bool(sol.objective >= holds[name]["equity_final"])}
                for name in ("HOLD_LONG", "HOLD_SHORT")}

    # ---- targets, outputs
    targets = build_targets(hz, sol.trades, p0.oracle_id)
    atomic_write_parquet(targets, out / "targets_O00_ref.parquet")
    atomic_write_parquet(r0.trades, out / "trades_O00_ref.parquet")
    atomic_write_parquet(r0.ledger, out / "ledger_O00_ref.parquet")
    atomic_write_parquet(_path_frame(r0.path), out / "equity_O00_ref.parquet")
    for oid, (s, r) in sols.items():
        if oid != p0.oracle_id:
            atomic_write_parquet(r.trades, out / f"trades_{oid}.parquet")
    r0.trades.head(200).write_csv(tab_dir / "reference_trades_sample.csv")
    day0 = targets.filter(pl.col("timestamp").dt.date() == targets["timestamp"].dt.date()[hz.L // 2])
    day0.write_csv(tab_dir / "reference_targets_one_day_sample.csv")
    fam_df.write_csv(tab_dir / "family_full_range.csv")
    act = targets.group_by("target_action").len().sort("target_action")
    act.write_csv(tab_dir / "reference_target_actions.csv")

    sc = scaling(m)
    pl.DataFrame(sc).write_csv(tab_dir / "solver_scaling.csv")
    figs = figures(hz, r0, holds, sols, fig_dir)

    passed = bool(cmp0["consistent"] and determinism["rerun_identical"] and all(determinism["chunks_identical"].values())
                  and determinism["replay_rerun_identical"] and all(v["oracle_not_worse"] for v in hold_cmp.values())
                  and all(f["replay_consistent"] for f in fam))
    man = {"name": "oracle_v1_reference", "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "code_commit": oc.git_commit(), "code_hash": oc.code_hash(), "data_hash": oc.data_hash(m),
           "config_hash": {"oracle_v1.json": oc.config_hash("oracle_v1.json"),
                           "oracle_population.json": oc.config_hash("oracle_population.json")},
           "deps": oc.deps(), "deps_hash": oc.deps_hash(), "inputs": {k: v for k, v in m.meta.items()
                                                                      if k != "status_counts"},
           "horizon_flags": hz.flags, "terminal_minute": oc.ns_to_iso(int(m.t_ns[hz.L])),
           "first_executable_open": oc.ns_to_iso(int(m.t_ns[first])), "params": p0.as_dict(),
           "solver": {"status": sol.status, "objective": sol.objective, "n_trades": sol.n_trades, **sol.stats},
           "replay_seconds": replay_s, "summary": r0.summary, "solver_vs_replay": cmp0, "determinism": determinism,
           "holds": holds, "hold_comparison": hold_cmp, "family": fam, "scaling": sc,
           "target_actions": dict(zip(act["target_action"].to_list(), act["len"].to_list())),
           "outputs_dir": str(out), "figures": figs, "passed": passed, "seconds_total": time.perf_counter() - t_start,
           "command": "$env:PYTHONPATH = \"$PWD\\src\"; .\\.venv\\Scripts\\python.exe -m hlhist oracle-reference"}
    atomic_write_json(man, out / "manifest.json")
    atomic_write_json(man, oc.results_root() / "reference_manifest.json")
    from .oracle_reports import solver_audit_report
    atomic_write_text(solver_audit_report(man, contract), rep_dir / "oracle_v1_solver_audit.md")
    log.info("oracle reference: passed=%s trades=%d log_return=%.3f", passed, sol.n_trades, r0.summary["log_return"])
    return 0 if passed else 1


def figures(hz, r0, holds, sols, fig_dir) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    t = hz.m.t_ns.astype("datetime64[ns]")
    hourly = slice(None, None, 60)
    f, ax = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    eq = r0.path["equity"]
    ax[0].plot(t[hourly], np.log10(eq[hourly]), color="#1f4e79", lw=1.0,
               label=f"O00_ref (hindsight): log10 equity końcowe = {np.log10(r0.summary['equity_final']):.1f}")
    for oid, color in (("O03_hold60", "#4f81bd"), ("O08_edge100bp", "#9bbb59")):
        if oid in sols:
            s, r = sols[oid]
            ax[0].plot(t[hourly], np.log10(r.path["equity"][hourly]), color=color, lw=0.8,
                       label=f"{oid}: {np.log10(r.summary['equity_final']):.1f}")
    ax[0].axhline(4, color="black", lw=0.6, ls=":")
    ax[0].set_ylabel("log10 kapitału [USDC]")
    ax[0].set_title("Oracle V1 na całym zamrożonym zakresie — potencjał hindsight, nie wynik OOS")
    ax[0].legend(loc="upper left", fontsize=8)
    for name, color in (("HOLD_LONG", "#c0504d"), ("HOLD_SHORT", "#8064a2")):
        dt = r0.trades.schema
        first = int(np.flatnonzero(hz.exe)[0])
        rr = replay(hz, np.array([(first, hz.L + 1, 1 if name == "HOLD_LONG" else -1, True)],
                                 dtype=sols["O00_ref"][0].trades.dtype))
        ax[1].plot(t[hourly], rr.path["equity"][hourly], color=color, lw=0.9,
                   label=f"{name} (ten sam kontrakt): {holds[name]['equity_final']:,.0f} USDC")
    ax[1].axhline(10_000, color="black", lw=0.6, ls=":", label="FLAT: 10 000 USDC")
    ax[1].set_ylabel("kapitał [USDC]")
    ax[1].legend(loc="lower left", fontsize=8)
    f.tight_layout()
    f.savefig(fig_dir / "01_reference_equity.png", dpi=110)
    plt.close(f)
    made.append("01_reference_equity.png")

    # PnL decomposition per trade (relative to the equity at entry, so the scale is comparable over time)
    tr = r0.trades.filter(pl.col("status") == "filled")
    cb = tr["cash_before"].to_numpy()
    comp = {"PnL cenowy": tr["realized"].to_numpy() / cb, "− prowizje": -(tr["entry_fee"] + tr["exit_fee"]).to_numpy() / cb,
            "funding": tr["funding"].to_numpy() / cb, "netto": tr["net"].to_numpy() / cb}
    f, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(list(comp), [1e4 * np.mean(v) for v in comp.values()], color=["#4f81bd", "#c0504d", "#8064a2", "black"])
    ax[0].set_ylabel("średnio na transakcję [bp kapitału przy wejściu]")
    ax[0].set_title(f"O00_ref: rozbicie {len(tr):,} transakcji")
    ax[0].axhline(0, color="black", lw=0.6)
    hold = tr["exit_idx"].to_numpy() - tr["entry_idx"].to_numpy()
    ax[1].hist(np.log10(hold), bins=60, color="#1f4e79")
    ax[1].set_xlabel("log10 czasu utrzymania [min]")
    ax[1].set_ylabel("liczba transakcji")
    ax[1].set_title("Rozkład czasu utrzymania")
    f.tight_layout()
    f.savefig(fig_dir / "02_reference_pnl_breakdown.png", dpi=110)
    plt.close(f)
    made.append("02_reference_pnl_breakdown.png")
    return made
