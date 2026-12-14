"""Meta-study v7: stage 1 by SQN with the Lagrangian-relaxation Oracle (docs/meta7_plan.md, configs/meta7_v1.json).

v7 is the v6 driver (meta6.py, not edited: its hash is part of the v6 plan) configured in this process:
  config      configs/meta7_v1.json (run directory trilevel_meta_v7);
  start list  the top 10 trials of v6 (reports/meta6_top10.json, parameters from the v6 ledger), then TPE;
  Oracle      oracle_lagrange.solve_lagrange on the full range without the holdout (largest reachable count <= K;
              unlimited mode = the lam 0 pass, the exact unlimited optimum), replay-checked like the exact
              reference, stored in trilevel_meta_v7/references_lagrange (the v5 exact references are not read);
  reuse       a v6 seed run is copied when the v7 labels key equals the v6 labels key of the same teacher (the key
              holds the sha256 of the Oracle path file: identical path -> identical labels -> identical seed run).
Everything else (labels, rounds selector, Student, replay, SQN, tell rule, final check) is meta6 unchanged.

    python -m trilevel_v1.extopt.meta7 --plan | --status
    python -m trilevel_v1.extopt.meta7 --run --start --total N      (first start: user-approved budget)
    python -m trilevel_v1.extopt.meta7 --run [--total N]            (resume / grant more)
    python -m trilevel_v1.extopt.meta7 --final
"""
from __future__ import annotations

import math
import os
import shutil
import time
from pathlib import Path

from . import common as C, meta6 as B, run as R, space as S

CONFIG = C.ROOT / os.environ.get("TRILEVEL_META7_CONFIG", "configs/meta7_v1.json")
MODULE = "trilevel_v1.extopt.meta7"
VERSION = "meta7-1.0"
REF_VERSION = "lagrange-ref-1"

_base_plan = B.plan


def own() -> dict:
    return C.jread(CONFIG)


# ------------------------------------------------------------------------------------------------ start list
def seed_trials(cfg: dict) -> list[dict]:
    """The top N of v6 in rank order; parameters from the v6 ledger (exact hex), teacher id checked."""
    s = own()["startup"]["seed_trials"]
    top = C.jread(C.ROOT / s["measures"])["top10"][:int(s["n"])]
    by = {t["name"]: t for t in C.jread(C.ROOT / s["ledger"])["trials"]}
    out = []
    for x in top:
        p = S.from_record(by[x["trial"]]["params"])
        S.validate(cfg, p)
        if S.teacher_id(p) != x["teacher_id"] or by[x["trial"]]["teacher_id"] != x["teacher_id"]:
            raise ValueError(f"{x['trial']}: teacher id differs between the top 10 and the v6 ledger")
        out.append({"origin": "seed", "source_study": s["study"], "source_trial": x["trial"],
                    "source_score": float(x["mean_sqn"]), "params": S.record(p)})
    if len({S.teacher_id(S.from_record(c["params"])) for c in out}) != len(out):
        raise ValueError("repeated seed trial")
    return out


def startup(cfg: dict) -> list[dict]:
    """Seed trials, then the Latin-hypercube points (user 2026-12-14 22:32), as meta6.startup."""
    cands = seed_trials(cfg)
    lh = own()["startup"].get("latin_hypercube")
    if not lh:
        return cands
    lcfg = dict(cfg, seed=int(lh["seed"]), startup={"n": int(lh["n"])})
    pts = S.lhs_plan(lcfg)
    if not S.lhs_coverage(lcfg, pts)["ok"]:
        raise RuntimeError("incomplete Latin hypercube")
    seen = {S.teacher_id(S.from_record(c["params"])) for c in cands}
    for p in pts:
        S.validate(cfg, p)
        if S.teacher_id(p) in seen:
            raise ValueError("a Latin-hypercube point repeats a seed trial")
        seen.add(S.teacher_id(p))
        cands.append({"origin": "lhs", "params": S.record(p)})
    return cands


def extend_startup() -> dict:
    """Append the Latin-hypercube points to the saved plan and ledger after the seed trials were told (coordinator
    stopped). Allowed plan changes: startup (old list kept as prefix), startup_evaluations, config / driver hashes."""
    cfg = B.config()
    with C.coordinator_lock(cfg), B.fee_crlf():
        path = C.run_dir(cfg) / "plan.json"
        old, led = C.jread(path), R.load_ledger(cfg)
        if old is None or led is None or led["plan_key"] != C.sha_obj(old):
            raise RuntimeError("no saved plan / ledger of this run")
        st = startup(cfg)
        n0 = len(old["startup"])
        if st[:n0] != old["startup"] or len(st) <= n0:
            raise RuntimeError("the new start list does not extend the saved one")
        if len(led["trials"]) != n0 or any(t["state"] != R.COMPLETE for t in led["trials"]):
            raise RuntimeError("extend only after every saved start trial is told and before any TPE proposal")
        new = plan(cfg, st)
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if not set(diff) <= {"startup", "startup_evaluations", "code", "v6_inputs"}:
            raise RuntimeError(f"the extension would change more than the start list: {diff}")
        me, cf = C.rel(Path(__file__)), C.rel(CONFIG)
        if [k for k in set(old["code"]) | set(new["code"]) if old["code"].get(k) != new["code"].get(k)] not in ([], [me]):
            raise RuntimeError("code other than the v7 driver changed")
        if [k for k in set(old["v6_inputs"]) | set(new["v6_inputs"])
                if old["v6_inputs"].get(k) != new["v6_inputs"].get(k)] not in ([], [cf]):
            raise RuntimeError("inputs other than the v7 config changed")
        for n, c in enumerate(st[n0:], start=n0):
            led["trials"].append(R.new_trial(n, S.from_record(c["params"]), c["origin"]))
        rec = {"t": C.now(), "added": len(st) - n0, "old_plan_key": led["plan_key"], "new_plan_key": C.sha_obj(new),
               "changed": diff}
        C.jwrite(old, C.run_dir(cfg) / "plan_before_extension.json")
        C.jwrite(rec, C.run_dir(cfg) / "plan_extension.json")
        C.jwrite(new, path)
        led.setdefault("plan_key_history", []).append({"plan_key": led["plan_key"], "until": C.now()})
        led["plan_key"] = C.sha_obj(new)
        R.save_ledger(cfg, led)
    return rec


def code_files() -> list[Path]:
    src = C.ROOT / "src" / "trilevel_v1"
    return [Path(B.__file__), Path(__file__), src / "oracle_lagrange.py", src / "oracle_budget.py",
            src / "oracle_solver.py", src / "featgen" / "rounds6.py", src / "extopt" / "meta5_pnl.py",
            src / "extopt" / "meta5_pnl_measures.py", src / "rl" / "data.py", src / "rl" / "env.py",
            src / "rl" / "cont_action.py", src / "rl" / "ppo_eval.py", src / "rl" / "hpo_data.py",
            src / "rl" / "ppo_data.py", src / "rl" / "ppo_n155.py"]


def plan(cfg: dict, saved_startup=None) -> dict:
    p = _base_plan(cfg, saved_startup)
    o = own()
    p["driver_version"] = VERSION
    p["v6_driver_version"] = "meta6-1.0"
    p["oracle"] = {k: v for k, v in o["oracle"].items() if not k.startswith("_") and k != "threads"}
    p["oracle"]["reference_version"] = REF_VERSION
    p["reuse_v6_seed_runs"] = o["reuse_v6_seed_runs"]
    return p


# ------------------------------------------------------------------------------------------------ Oracle
def ref_dir(cfg: dict) -> Path:
    return C.shared_dir(cfg, own()["oracle"]["references"])


def lagrange_reference(cfg: dict, grid, p: dict, threads: int, compute: bool = True) -> dict | None:
    """Lagrangian Oracle path of the full range without the holdout (rows [0, grid.n)), from FLAT / equity0,
    mtm_v2 terminal. Checks as the exact reference: replay equity = solver objective (rel <= 1e-9), minimum hold,
    count <= K. Files: ref_eval_{tag}.parquet (trades, the exact reference's format), .json (record)."""
    import polars as pl
    from hlhist.io import atomic_write_json, atomic_write_parquet
    from .. import oracle_lagrange as LG
    from ..replay import replay
    from ..students import teacher as ST, v2common as V
    from . import teacher as T
    K = T.fold_K(p, grid.history_ns, grid.holdout_ns)
    h = int(p["h_min"])
    tag = T.ref_tag(K, h)
    out = ref_dir(cfg)
    key = C.sha_obj({"ref": T.ref_key(grid), "rows": [0, int(grid.n)], "solver": REF_VERSION,
                     "lagrange_code": C.sha_file(Path(LG.__file__))})
    fj, fp = out / f"ref_eval_{tag}.json", out / f"ref_eval_{tag}.parquet"
    r = C.jread(fj) if fj.exists() and fp.exists() else None
    if r is not None and (r.get("key") != key or not r.get("complete")):
        r = None
    if r is None:
        if not compute:
            return None
        g, hz = grid.g, grid.hz
        t0 = time.perf_counter()
        if K is None:
            pr = LG.solve_penalized(g, h, 0.0)
            trades, obj, n, lam, status, stats = pr.trades, pr.E, pr.n, 0.0, "UNLIMITED", {"passes": 1}
            cert = {"certified_gap_rel": 0.0, "gap_to_K_rel": 0.0, "note": "lam 0 pass: exact unlimited optimum"}
        else:
            sol = LG.solve_lagrange(g, int(K), h, threads=int(threads))
            trades, obj, n, lam, status = sol.trades, sol.objective, sol.n_trades, sol.lam, sol.status
            stats = {k: v for k, v in sol.stats.items() if k != "passes"}
            cert = LG.certificate(g, sol)
        t_solve = time.perf_counter() - t0
        rep = replay(hz, trades, g.equity0, run_id=f"lag_eval_{tag}", terminal=V.TERMINAL)
        ef = rep.summary["equity_final"]
        rel = abs(ef / obj - 1)
        hold_ok = all(int(t["exit"]) - int(t["entry"]) >= h for t in trades if not t["terminal"])
        if not (rel <= 1e-9 and hold_ok and (K is None or n <= K) and len(trades) == n):
            raise RuntimeError(f"Lagrangian reference {tag} failed its checks (rel {rel:.2e}, hold {hold_ok}, "
                               f"n {n}, K {K})")
        r = {"key": key, "period": "eval", "oracle": tag, "solver": "lagrange", "K": K, "h_eff": h,
             "terminal_semantics": V.TERMINAL, "status": status, "lam": float(lam), "objective": float(obj),
             "log_opt": math.log(obj / g.equity0), "n_trades": int(n),
             "open_at_end": bool(len(trades) and trades[-1]["terminal"]), "replay_equity_final": float(ef),
             "replay_rel": rel, "seconds": round(t_solve, 2), "threads": int(threads),
             "certificate": {k: v for k, v in cert.items() if isinstance(v, (int, float, str, type(None)))},
             "solver_stats": {k: v for k, v in stats.items() if isinstance(v, (int, float, str, list, type(None)))},
             "complete": True, "t": C.now()}
        atomic_write_parquet(ST._trades_df(trades), fp)
        atomic_write_json(r, fj)
        C.log(f"  Lagrangian reference {tag}: {status} {n} trades (K {K}), {t_solve:.1f} s")
    trades = ST._trades_of(pl.read_parquet(fp))
    return dict(r, trades=trades, file=C.rel(fp), rows=[0, int(grid.n)], tag=tag, requested_K=K,
                source_sha256=C.sha_file(fp), g=grid.g, hz=grid.hz)


def v6_dir() -> Path:
    return C.ROOT / own()["reuse_v6_seed_runs"]["run"]


def reuse_v6(cfg: dict, tid: str, labels_key: str | None) -> list[int]:
    """Copy the v6 seed runs of this teacher when its v6 labels key equals the v7 one (see the module doc)."""
    if labels_key is None:
        return []
    old = C.jread(v6_dir() / "teachers" / tid / "prepared.json")
    if not old or old.get("labels_key") != labels_key:
        return []
    done = []
    for s in [int(x) for x in own()["seeds"]["search"]] + [int(x) for x in own()["seeds"]["final_extra"]]:
        src = v6_dir() / "runs" / tid / f"s{s}"
        r = C.jread(src / "result.json")
        if not (r and r.get("complete")) or B.seed_result(cfg, tid, s):
            continue
        dst = B.seed_dir(cfg, tid, s)
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        C.jwrite(dict(r, reused={"from": C.rel(src), "rule": "identical labels key (identical Oracle path)",
                                 "t": C.now()}), dst / "result.json")
        done.append(s)
    return done


def prepare(name: str) -> None:
    """Lagrangian Oracle path and the soft labels of one trial (meta6.prepare with the Oracle replaced)."""
    from . import market5, meta5 as M, teacher as T
    B.require_oracle_hash()
    cfg = B.config()
    tr = next(t for t in R.load_ledger(cfg)["trials"] if t["name"] == name)
    tid = tr["teacher_id"]
    with C.file_lock(B.trial_dir(cfg, tid) / "prepare.lock", wait=True):
        if B.prepared(cfg, tid):
            return
        p = S.from_record(tr["params"])
        grid = market5.Grid()
        t0 = time.perf_counter()
        cached = lagrange_reference(cfg, grid, p, 1, compute=False) is not None
        rt = lagrange_reference(cfg, grid, p, int(own()["oracle"]["threads"]))
        t_or = time.perf_counter() - t0
        cal = B.calendar(cfg)
        period = {"fold": M.SLOT, "train": [grid.history_ns, grid.holdout_ns], "train_utc": cal["oracle_utc"],
                  "valid_utc": []}
        t1 = time.perf_counter()
        rec = {"teacher_id": tid, "params": tr["params"], "oracle_cached": cached, "oracle_s": round(t_or, 1),
               "oracle": {"solver": "lagrange", "K": rt.get("K"), "n_trades": rt.get("n_trades"),
                          "status": rt.get("status"), "lam": rt.get("lam"),
                          "certified_gap_rel": rt["certificate"].get("certified_gap_rel"),
                          "gap_to_K_rel": rt["certificate"].get("gap_to_K_rel"), "source_sha256": rt["source_sha256"]}}
        try:
            lab = T.fold_labels(cfg, grid, p, tid, period, rt, C.jread(M.TARGET_CONFIG))
            rec.update(labels_key=lab["manifest"]["key"], rows=int(lab["q"].shape[0]), labels_refused=None)
        except RuntimeError as e:
            if ": labels refused (" not in str(e):
                raise
            rec.update(labels_key=None, rows=None, labels_refused=str(e))
        rec.update(labels_s=round(time.perf_counter() - t1, 1))
        rec["reused_v6_seed_runs"] = reuse_v6(cfg, tid, rec["labels_key"])
        rec["t"] = C.now()
        C.jwrite(rec, B.trial_dir(cfg, tid) / "prepared.json")
    B.log(f"{name}: prepared (Lagrangian Oracle {'cached' if cached else f'solved {t_or:.0f} s'}, "
          f"{rec['oracle']['n_trades']} trades of K {rec['oracle']['K']}"
          + (", labels refused" if rec["labels_refused"] else "")
          + (f", v6 seed runs reused {rec['reused_v6_seed_runs']}" if rec["reused_v6_seed_runs"] else "") + ")")


# ------------------------------------------------------------------------------------------------ configure meta6
def configure() -> None:
    """Point the v6 driver at the v7 config, start list, Oracle and module (this process and its children)."""
    B.CONFIG = CONFIG
    B.MODULE = MODULE
    B.VERSION = VERSION
    B.own = own
    B.startup = startup
    B.seed_trials = seed_trials
    B.code_files = code_files
    B.plan = plan
    B.prepare = prepare


def main(argv=None) -> int:
    import json
    import sys
    configure()
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv == ["--extend-startup"]:
        print(json.dumps(extend_startup(), indent=1))
        return 0
    return B.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
