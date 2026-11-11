"""Target pilot: five ways of learning from the Oracle's result, imitation as the criterion
(docs/student_target_pilot_contract.md, configs/student_target_pilot_20261111.json).

    python -m trilevel_v1.students.tp_run            # status only (nothing is computed)
    python -m trilevel_v1.students.tp_run --run      # supervised production run / resume of a non-exhausted plan
    python -m trilevel_v1.students.tp_run --report   # rebuild reports/student_target_pilot_20261111.md

Stages (fixed caps, never extended by time saved elsewhere; a stopped stage does not block the others):
  prepare        data, labels, reference / teacher / baseline checks, L2_SAVED and the position controls (300 s)
  m123:<oracle>  M1_POSITION, M2_ACTION_RANK, M3_NEXT_EVENT: fit, save, holdout replay, metrics (450 s each)
  m4             f0.5_h0: forced-KEEP delay costs of the frozen 512 states (<= 360 s), M4_CONTROL, M4_DELAY_AUX (600 s)
  m5             f0.5_h0: M5_CONTROL, bounded trajectory optimisation on the training J, M5_ROLLOUT (600 s)
  finish         tables, final checks and the report (300 s)
The 2700 s clock and the 32 GiB process-tree RAM limit are cumulative over resumes and never reopened; a watchdog in
the supervising process kills the worker tree at the wall clock, the RAM limit, a stage cap or a query-portion
timeout."""
from __future__ import annotations

import time

T_START = time.monotonic()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from hlhist.io import atomic_write_json, atomic_write_parquet  # noqa: E402

from . import common as C  # noqa: E402
from . import v2common as V  # noqa: E402

CONFIG = Path(os.environ.get("TRILEVEL_TP_CONFIG", C.ROOT / "configs" / "student_target_pilot_20261111.json"))
MOD_TP = V.MOD_PILOT + ("students/tp_exec.py", "students/tp_metrics.py", "students/tp_labels.py",
                        "students/tp_models.py", "students/tp_run.py")
STAGES = ("prepare", "m123:f0.5_h0", "m123:f4_h120", "m4", "m5", "finish")
A_TIMEOUT, A_KILLED = -10.0, -11.0
D_EXACT_REF, D_EXACT, D_INTERVAL, D_ERROR, D_TIMEOUT, D_PENDING, D_INFEASIBLE = 0, 1, 3, 5, 7, 4, 6
DNAMES = {0: "EXACT_REFERENCE", 1: "EXACT", 3: "INTERVAL", 4: "PENDING", 5: "ERROR", 6: "INFEASIBLE", 7: "TIMEOUT"}


# ------------------------------------------------------------------------------------------------ config / paths
def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def run_id(cfg: dict) -> str:
    key = {"config": C.sha(CONFIG), "v2_run": cfg["inputs"]["v2_run"]}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def run_dir(cfg: dict) -> Path:
    d = C.ROOT / cfg["run"]["root"] / run_id(cfg)
    d.mkdir(parents=True, exist_ok=True)
    return d


def vdir(cfg: dict, o: str, variant: str) -> Path:
    d = run_dir(cfg) / "oracles" / o / variant
    d.mkdir(parents=True, exist_ok=True)
    return d


def _j(p: Path):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def tdir(cfg: dict) -> Path:
    return C.ROOT / cfg["inputs"]["v2_run"] / "B" / "teacher"


def stage_file(cfg: dict, s: str) -> Path:
    d = run_dir(cfg) / "stages"
    d.mkdir(exist_ok=True)
    return d / (s.replace(":", "__") + ".json")


def set_stage(cfg: dict, s: str, **kw) -> dict:
    f = stage_file(cfg, s)
    d = _j(f) or {"stage": s}
    d.update(kw, t=V.now())
    atomic_write_json(d, f)
    return d


def stage_final(cfg: dict, s: str) -> bool:
    return bool((_j(stage_file(cfg, s)) or {}).get("final"))


def clock_closed(clk) -> bool:
    return clk.d.get("status") in ("FINISHED", "PARTIAL_BUDGET_LIMIT", "WORKER_LAUNCH_LIMIT", "WORKER_ERROR") or \
        clk.remaining() <= 0


def attempt_room(first_done: int, retry_done: int, mc: dict, attempt: int) -> int:
    """Attempts still allowed: first attempts <= max_first_attempts, retries <= max_retry_attempts (reserved),
    all <= max_attempts_total."""
    tot = int(mc["max_attempts_total"]) - first_done - retry_done
    own = (int(mc["max_first_attempts"]) - first_done) if attempt == 0 else (int(mc["max_retry_attempts"]) - retry_done)
    return max(0, min(tot, own))


def record_killed_portion(qd: Path, infl: dict, code: float = A_TIMEOUT) -> None:
    """A query portion stopped by the watchdog counts as one attempt of each of its queries."""
    from .. import oracle_bnb as bb
    f = Path(qd) / f"{infl['portion']}.npz"
    if f.exists():
        return
    idx = np.array(infl["idx"], np.int64)
    OUT = np.zeros((len(idx), bb.NOUT))
    OUT[:, 2] = code
    tmp = Path(qd) / f"tmp_{infl['portion']}.npz"
    np.savez(tmp, idx=idx, OUT=OUT, attempt=np.int64(infl.get("attempt", 0)), seconds=np.float64(infl.get("timeout", 0)),
             maxl=np.int64(infl.get("maxl", 0)))
    os.replace(tmp, f)


# ------------------------------------------------------------------------------------------------ supervisor
def watch(proc, rd: Path, clk, cfg: dict, caps: dict, label: str = ""):
    """Poll the worker: RAM of the process tree, the cumulative clock, the cap of the current stage (the poll
    interval is charged to the stage named in inflight.json) and the timeout of a query portion. Kills the tree at
    the first violated limit. Returns (reason or None, returncode, peak RSS GB, last inflight)."""
    import psutil
    me = psutil.Process()
    peak = float(clk.d.get("peak_tree_rss_gb", 0.0))
    ss = clk.d.setdefault("stage_spent", {})
    reason, last, seen, infl = None, time.monotonic(), {}, {}
    tprev = time.monotonic()
    while proc.poll() is None:
        time.sleep(cfg["run"]["poll_seconds"])
        now = time.monotonic()
        dt, tprev = now - tprev, now
        rss = V.tree_rss_gb(me)
        peak = max(peak, rss)
        try:
            infl = _j(rd / "inflight.json") or infl
        except (OSError, ValueError):
            pass
        stg = infl.get("stage")
        if stg:
            ss[stg] = ss.get(stg, 0.0) + dt
        if infl.get("phase") == "queries":
            seen.setdefault(infl.get("portion"), now)
        if clk.remaining() <= 0:
            reason = "wall_clock"
        elif rss > clk.ram_gb:
            reason = "ram"
        elif stg in caps and ss[stg] > float(caps[stg]) + 1.0:
            reason = "stage_cap"
        elif infl.get("phase") == "queries" and now - seen[infl.get("portion")] > float(infl["timeout"]) + 1.0:
            reason = "portion_timeout"
        if reason:
            V.log(f"{label} watchdog: {reason} (stage {stg}, phase {infl.get('phase')}, spent {clk.spent:.1f}s): "
                  "killing the worker tree")
            try:
                for c in psutil.Process(proc.pid).children(recursive=True):
                    c.kill()
            except psutil.Error:
                pass
            proc.kill()
            proc.wait()
            break
        if now - last >= 30.0:
            last = now
            clk.save(peak_tree_rss_gb=peak, status="RUNNING")
            V.log(f"{label}: spent {clk.spent:.0f}s / {clk.limit:.0f}s, stage {stg} {ss.get(stg, 0):.0f}s, "
                  f"tree RSS {rss:.1f} GB (peak {peak:.1f})")
    clk.save(peak_tree_rss_gb=peak)
    return reason, proc.returncode, peak, infl


def freeze_plan(cfg: dict) -> dict:
    """plan.json before any production step: config, code key, input hashes, matrix, limits and the M4 sample
    (rows / spans / groups from the reference trade list only; never from D or the holdout)."""
    from . import tp_labels as LB
    rd = run_dir(cfg)
    f = rd / "plan.json"
    key = V.code_hash(MOD_TP)
    if f.exists():
        p = json.loads(f.read_text())
        if p["code_key"] != key or p["config_sha256"] != C.sha(CONFIG):
            raise RuntimeError("code or config changed after the plan was frozen: a new sub-run with the remaining "
                               "common limit is needed; this run's clock is never reopened")
        return p
    import subprocess
    cfg1 = C.load_config()
    plan1 = json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
    i0, i1, warm = C.eval_bounds(cfg1)
    td = tdir(cfg)
    ins = {}
    for o in cfg["oracles"]:
        po = plan1["oracles"][o]
        exp = cfg["oracle_meta_expected"][o]
        if (po["K_calibration"], po["K_eval"], po["h_min"]) != (exp["K_calibration"], exp["K_eval"], exp["h_min"]):
            raise RuntimeError(f"{o}: K / h_min of the v1 plan != the instruction")
        part = json.loads((td / f"partition_{o}.json").read_text())
        if part.get("key") != cfg["inputs"]["v2_teacher_key"] or not part.get("complete") or \
                part.get("terminal_semantics") != V.TERMINAL or part["K_calibration"] != exp["K_calibration"]:
            raise RuntimeError(f"{o}: v2 teacher partition key / completeness / terminal / K")
        rc, re_ = _j(td / f"ref_calibration_{o}.json"), _j(td / f"ref_eval_{o}.json")
        if rc["K"] != exp["K_calibration"] or re_["K"] != exp["K_eval"] or rc["status"] != "EXACT" or \
                re_["status"] != "EXACT" or rc["terminal_semantics"] != V.TERMINAL:
            raise RuntimeError(f"{o}: references")
        vd = C.ROOT / cfg["inputs"]["v2_run"] / "B" / "variants" / cfg["inputs"]["baseline_variant"].format(oracle=o)
        res = json.loads((vd / "result.json").read_text())
        if res.get("key") != cfg["inputs"]["v2_pilot_key"] or res.get("status") != "COMPLETE":
            raise RuntimeError(f"{o}: baseline key / status")
        ins[o] = {"K_calibration": po["K_calibration"], "K_eval": po["K_eval"], "h_min": po["h_min"], "f": po["f"],
                  "G_star_log_calibration": part["G_star_log"], "ref_calibration_log_opt": rc["log_opt"],
                  "ref_calibration_trades": rc["n_trades"], "ref_eval_log_opt": re_["log_opt"],
                  "ref_eval_trades": re_["n_trades"],
                  "sha256": {"targets": C.sha(td / f"targets_{o}.parquet"),
                             "ref_calibration": C.sha(td / f"ref_calibration_{o}.parquet"),
                             "ref_eval": C.sha(td / f"ref_eval_{o}.parquet"),
                             "features_spec": po["features_spec_sha256"],
                             **{f"baseline_{h}": C.sha(vd / "model" / fn) for h, fn in res["model_info"]["files"].items()}},
                  "baseline_pnl_stored": res["summary"]["equity_final"] - res["summary"]["equity0"]}
    # M4 sample of f0.5_h0 from the calibration reference trade list (change decision rows = fill - 1)
    mc = cfg["m4_sample"]
    o4 = mc["oracle"]
    tr = pl.read_parquet(td / f"ref_calibration_{o4}.parquet")
    fills = np.r_[tr["entry_idx"].to_numpy(), tr.filter(~pl.col("terminal"))["exit_idx"].to_numpy()]
    chg = np.unique(fills - 1)
    L = i0 - 1
    smp = LB.m4_sample(chg, warm, L, mc)
    atomic_write_parquet(pl.DataFrame({"order": np.arange(len(smp["rows"]), dtype=np.int32),
                                       "row": smp["rows"].astype(np.int64), "bin": smp["bin"],
                                       "group": smp["group"]}), rd / "m4_sample_plan.parquet")
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    except OSError:
        head = None
    p = {"run_id": run_id(cfg), "config": str(CONFIG.resolve().relative_to(C.ROOT.resolve())).replace("\\", "/")
         if str(CONFIG.resolve()).startswith(str(C.ROOT.resolve())) else "scratch: " + CONFIG.name,
         "config_sha256": C.sha(CONFIG), "code_key": key, "code_modules": list(MOD_TP), "git_head": head,
         "terminal_semantics": V.TERMINAL, "matrix": cfg["matrix"], "inputs": ins, "budget": cfg["budget"],
         "grid": {"calibration_rows": int(i0), "warmup_rows": int(warm), "L_calibration": int(L)},
         "m4_sample": {"oracle": o4, "rows": int(len(smp["rows"])), "eligible": smp["eligible"], "edges": smp["edges"],
                       "event_candidates": smp["event_candidates"],
                       "per_bin": {str(b): int((smp["bin"] == b).sum()) for b in range(int(mc["bins"]))},
                       "event_group": int((smp["group"] == 0).sum()), "time_group": int((smp["group"] == 1).sum()),
                       "rows_sha256": hashlib.sha256(smp["rows"].astype(np.int64).tobytes()).hexdigest(),
                       "change_rows_from_trades": int(len(chg))},
         "seeds": {"lightgbm": 37, "m4": 37, "m4_sample": 37, "m5": 37},
         "evaluation_rule": cfg["metrics"], "frozen_at": V.now(),
         "note": "frozen before any production step; the M4 sample is written before any query"}
    atomic_write_json(p, f)
    return p


def next_stage(cfg: dict) -> str | None:
    for s in STAGES:
        if not stage_final(cfg, s):
            return s
    return None


def supervise(cfg: dict, threads: int) -> dict:
    import subprocess
    rd = run_dir(cfg)
    b = cfg["budget"]
    freeze_plan(cfg)
    clk = V.Clock(rd / "budget.json", b["wall_seconds"], b["ram_gb_process_tree"], b["scope"])
    if clock_closed(clk):
        V.log(f"run finished or budget exhausted ({clk.d.get('status')}): budget not reopened, nothing computed")
        return status(cfg)
    caps = dict(b["stages"])
    kills = _j(rd / "kills.json") or []
    launches = int(clk.d.get("worker_launches", 0))
    env = dict(os.environ, PYTHONPATH=str(C.ROOT / "src"), PYTHONIOENCODING="utf-8", NUMBA_NUM_THREADS=str(threads),
               OMP_NUM_THREADS=str(threads), POLARS_MAX_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads))
    logf = open(rd / "worker.log", "a", encoding="utf-8")
    clk.start()
    final = None
    while True:
        nxt = next_stage(cfg)
        if nxt is None:
            final = "DONE"
            break
        if clk.remaining() <= 0:
            final = "PARTIAL_BUDGET_LIMIT"
            break
        if launches >= cfg["run"]["max_worker_launches"]:
            final = "WORKER_LAUNCH_LIMIT"
            break
        launches += 1
        clk.save(worker_launches=launches, status="RUNNING")
        atomic_write_json({"stage": nxt, "phase": "launch", "t": V.now()}, rd / "inflight.json")
        cmd = [sys.executable, "-u", "-m", "trilevel_v1.students.tp_run", "--worker", "--threads", str(threads)]
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=str(C.ROOT))
        reason, rc, peak, infl = watch(proc, rd, clk, cfg, caps, label="supervisor")
        if reason:
            kills.append({"reason": reason, "spent": clk.spent, "inflight": infl, "t": V.now(), "launch": launches,
                          "stage_spent": dict(clk.d.get("stage_spent", {}))})
            atomic_write_json(kills, rd / "kills.json")
            stg = infl.get("stage")
            if reason == "portion_timeout":
                record_killed_portion(rd / "m4" / "q", infl)
            elif reason in ("stage_cap", "ram") and stg:
                set_stage(cfg, stg, status="BUDGET_STOPPED" if reason == "stage_cap" else "RAM_LIMIT", final=True,
                          kill=kills[-1])
        clk.save(peak_tree_rss_gb=peak)
        if reason == "wall_clock":
            final = "PARTIAL_BUDGET_LIMIT"
            break
        if reason:
            continue
        if rc == 0:
            continue                      # the loop ends when every stage is final
        kills.append({"reason": "worker_error", "returncode": rc, "spent": clk.spent, "t": V.now(),
                      "inflight": infl, "launch": launches})
        atomic_write_json(kills, rd / "kills.json")
        stg = infl.get("stage")
        if stg and not stage_final(cfg, stg):
            set_stage(cfg, stg, status="ERROR", final=True, note=f"worker exit {rc}")
    logf.close()
    if final != "DONE":
        for s in STAGES:
            if not stage_final(cfg, s):
                set_stage(cfg, s, status="BUDGET_STOPPED" if final == "PARTIAL_BUDGET_LIMIT" else final, final=True,
                          note=f"run ended: {final}")
    clk.stop("FINISHED" if final == "DONE" else final)
    return status(cfg)


def status(cfg: dict) -> dict:
    rd = run_dir(cfg)
    out = {"run_id": run_id(cfg), "run_dir": str(rd), "plan": (rd / "plan.json").exists(),
           "budget": _j(rd / "budget.json"), "stages": {s: (_j(stage_file(cfg, s)) or {}).get("status", "NOT_STARTED")
                                                       for s in STAGES}, "variants": {}}
    for o in cfg["oracles"]:
        for v in cfg["matrix"][o]:
            r = _j(rd / "oracles" / o / v / "result.json")
            out["variants"][f"{o}/{v}"] = r.get("status") if r else "NOT_STARTED"
    return out


# ------------------------------------------------------------------------------------------------ worker context
class SClock:
    """Seconds left in a stage, seen from the worker (the supervisor's accrual is the authority)."""

    def __init__(self, stage: str, cap: float, spent_before: float):
        self.stage, self.cap, self.before = stage, float(cap), float(spent_before)
        self.t0 = time.monotonic()

    def spent(self) -> float:
        return self.before + time.monotonic() - self.t0

    def left(self) -> float:
        return self.cap - self.spent()


class OData:
    """Per-Oracle inputs: frozen BASE+, references, teacher table, labels."""


class Ctx:
    def __init__(self, cfg: dict, threads: int):
        self.cfg, self.threads = cfg, threads
        self.cfg1 = C.load_config()
        self.cfg2 = json.loads((C.ROOT / cfg["inputs"]["v2_config"]).read_text())
        self.plan1 = json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
        self.plan = json.loads((run_dir(cfg) / "plan.json").read_text())
        self._od = {}
        self._grids = None
        self.sh = None

    def grids(self):
        if self._grids is None:
            from ..market import load_frozen
            from . import pipeline as PL
            from .teacher import calibration_grid, eval_grid
            self.sh = PL.Shared.get(self.cfg1)
            m_full = load_frozen()
            _, hz_c, g_c = calibration_grid(m_full)
            del m_full
            _, hz_e, g_e = eval_grid(self.cfg2)
            if g_c.n != self.sh.i0:
                raise RuntimeError("calibration grid rows != development rows")
            min_c = (hz_c.m.t_ns // 60_000_000_000).astype(np.int64)
            min_e = (hz_e.m.t_ns // 60_000_000_000).astype(np.int64)
            self._grids = (hz_c, g_c, hz_e, g_e, min_c, min_e)
        return self._grids

    def oracle(self, o: str) -> OData:
        if o in self._od:
            return self._od[o]
        from .. import oracle_action_targets as oat
        from . import pilot as PI
        from . import tp_labels as LB
        from .teacher import _trades_of
        hz_c, g_c, hz_e, g_e, min_c, min_e = self.grids()
        d = OData()
        d.o = o
        pi = self.plan["inputs"][o]
        d.K_cal, d.K_eval, d.h_min = pi["K_calibration"], pi["K_eval"], pi["h_min"]
        d.h_eff = max(1, int(d.h_min))
        d.G_log = pi["G_star_log_calibration"]
        d.mm = PI.market_matrices(o, self.cfg1, self.plan1, self.sh)
        if d.mm["Xdev"].shape[0] != g_c.n or d.mm["Xev"].shape[0] != g_e.n:
            raise RuntimeError(f"{o}: feature rows != grid rows")
        td = tdir(self.cfg)
        d.ref_c = _trades_of(pl.read_parquet(td / f"ref_calibration_{o}.parquet"))
        d.ref_e = _trades_of(pl.read_parquet(td / f"ref_eval_{o}.parquet"))
        d.st_c = oat.reference_states(g_c, d.ref_c)
        d.st_e = oat.reference_states(g_e, d.ref_e)
        d.side_e = d.st_e["side"].astype(np.int8)
        d.tg = PI.load_teacher(o, td)
        tq = pl.read_parquet(td / f"targets_{o}.parquet", columns=["decision_idx", "ref_action", "state_side"] +
                             [f"{a}_q_log" for a in PI.ACTS] + [f"{a}_qstat" for a in PI.ACTS]).sort("decision_idx")
        d.t_ref_action = tq["ref_action"].to_numpy()
        d.t_side = tq["state_side"].to_numpy()
        d.t_qlog = np.column_stack([tq[f"{a}_q_log"].cast(pl.Float64).fill_null(np.nan).to_numpy() for a in PI.ACTS])
        d.t_qstat = np.column_stack([tq[f"{a}_qstat"].to_numpy() for a in PI.ACTS])
        warm, L = self.sh.warm, g_c.L
        d.warm, d.L = warm, L
        d.lab_pos = LB.position_labels(d.st_c["side"], warm, L)
        d.lab_act = LB.action_labels(d.st_c["ref_action"], d.tg["legal"], d.tg["decision"], warm, L)
        d.lab_ne = LB.next_event(d.st_c["ref_action"], d.st_c["side"], min_c, warm, L)
        k = int(self.cfg.get("smoke", {}).get("train_stride", 1))     # technical smoke only (absent in production)
        if k > 1:
            for lab, keys in ((d.lab_pos, ("rows", "y", "side", "w", "segment")), (d.lab_act, ("rows", "a", "w")),
                              (d.lab_ne, ("rows", "time_cls", "d", "w_time")),
                              (d.lab_ne, ("side_rows", "side_y", "w_side", "side_event"))):
                for kk in keys:
                    lab[kk] = lab[kk][::k]
        self._od[o] = d
        return d


def _inflight(rd: Path, **kw):
    atomic_write_json(dict(kw, t=V.now()), rd / "inflight.json")


def _rss() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e9


# ------------------------------------------------------------------------------------------------ evaluation
def n_reversals(tr) -> int:
    return int(sum(1 for i in range(1, len(tr)) if int(tr["entry"][i]) == int(tr["exit"][i - 1])))


def evaluate(ctx: Ctx, d: OData, vd: Path, variant: str, sim: dict, extra: dict, seconds: float) -> dict:
    """Common holdout evaluation: own replay booked by replay.py (mtm_v2), imitation metrics vs the eval
    reference on every minute, economics (reported, never used for selection)."""
    from ..replay import replay
    from . import tp_exec as EX
    from . import tp_metrics as MT
    from .revalue import check_trades, summarize
    hz_c, g_c, hz_e, g_e, min_c, min_e = ctx.grids()
    tr = sim["trades"]
    t1 = time.perf_counter()
    rep = replay(hz_e, tr, g_e.equity0, run_id=f"tp_{d.o}_{variant}", terminal=V.TERMINAL)
    S = summarize(hz_e, rep, g_e.equity0)
    side = EX.side_after_open(g_e, tr)
    Lp = g_e.L + 1                                    # metric grid: rows <= L (the valuation end)
    met = MT.imitation(d.side_e[:Lp], side[:Lp], min_e[:Lp], 0)
    rel = abs(S["equity_final"] / sim["cash_final_solver"] - 1) if sim["cash_final_solver"] > 0 else None
    chk = {"booking_vs_kernel_rel": rel, "constraints_ok": check_trades(tr, d.K_eval, d.h_eff),
           "entries_refused": S["n_entries_refused"],
           "side_log_equals_trades": bool(np.array_equal(side[:Lp], sim["log"]["side_before"][:Lp]))}
    pc = extra.get("prediction_check", {})
    ok = rel is not None and rel <= 1e-9 and chk["constraints_ok"] and chk["entries_refused"] == 0 and \
        chk["side_log_equals_trades"] and pc.get("ok", True)
    econ = {"pnl_usdc": S["equity_final"] - S["equity0"], "pnl_pct": 100.0 * (S["equity_final"] / S["equity0"] - 1),
            "max_drawdown_close": S["max_drawdown_close"], "fees": S["fees"], "funding": S["funding"],
            "openings": S["n_openings"], "closes_real": S["n_closes"], "reversals": n_reversals(tr),
            "open_at_end": S["open_at_end"], "open_side_at_end": int(side[-1]), "trades": int(len(tr))}
    res = {"oracle": d.o, "variant": variant, "status": "COMPLETE" if ok else "INVALID", "metrics": met,
           "economics": econ, "checks": chk, "seconds": seconds + (time.perf_counter() - t1),
           "terminal_semantics": V.TERMINAL, "K_eval": d.K_eval, "h_min": d.h_min, **extra}
    lg = sim["log"]
    cols = {"t": np.arange(g_e.n, dtype=np.int32), "side_student": side, "side_reference": d.side_e,
            "action": lg["action"]}
    for k in ("outcome", "request", "refused_reason"):
        if k in lg:
            cols[k] = lg[k]
    atomic_write_parquet(pl.DataFrame(cols), vd / "decisions.parquet")
    atomic_write_parquet(pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                                       "side": tr["side"].astype(np.int8), "terminal": tr["terminal"]}),
                         vd / "trades.parquet")
    atomic_write_json(res, vd / "result.json")
    V.log(f"{d.o} {variant}: {res['status']} J {met['J']:.4f} Lpos {met['L_position']:.4f} F1_5 {met['tol5']['f1']:.4f} "
          f"events {met['events_student']}/{met['events_ref']} PnL {econ['pnl_usdc']:+.2f}")
    return res


def _req_from_side(n: int, L: int, side_pred: np.ndarray) -> np.ndarray:
    from . import tp_exec as EX
    req = np.full(n, EX.REQ_KEEP, np.int8)
    req[:L] = side_pred[:L]
    return req


def _done(vd: Path) -> bool:
    r = _j(vd / "result.json")
    return bool(r and r.get("final", True) and r.get("status") in ("COMPLETE", "INVALID", "INSUFFICIENT_LABELS"))


# ------------------------------------------------------------------------------------------------ stage: prepare
def st_prepare(ctx: Ctx, sc: SClock) -> dict:
    from ..replay import replay
    from . import models as M
    from . import policy as P
    from . import tp_exec as EX
    from . import tp_labels as LB
    cfg, rd = ctx.cfg, run_dir(ctx.cfg)
    hz_c, g_c, hz_e, g_e, min_c, min_e = ctx.grids()
    out = {"oracles": {}}
    if not (np.array_equal(np.diff(min_c), np.ones(len(min_c) - 1)) and
            np.array_equal(np.diff(min_e), np.ones(len(min_e) - 1))):
        raise RuntimeError("grid minutes are not contiguous (row != minute)")
    controls = _j(C.ROOT / cfg["inputs"]["controls"])["controls"]
    out["grids"] = {"calibration_n": int(g_c.n), "calibration_L": int(g_c.L), "eval_n": int(g_e.n), "eval_L": int(g_e.L)}
    for o in cfg["oracles"]:
        t0 = time.perf_counter()
        d = ctx.oracle(o)
        ck = {}
        # 1. the reference -> position target -> executor gives exactly the reference (calibration and evaluation)
        for nm, g, st, tr, K in (("calibration", g_c, d.st_c, d.ref_c, d.K_cal), ("evaluation", g_e, d.st_e, d.ref_e,
                                                                                 d.K_eval)):
            pl_ = LB.position_labels(st["side"], 0, g.L)
            req = np.full(g.n, EX.REQ_KEEP, np.int8)
            req[pl_["rows"]] = pl_["side"]
            ex = EX.execute(g, req, K, d.h_min)
            same = all(np.array_equal(ex["trades"][k], tr[k]) for k in ("entry", "exit", "side", "terminal"))
            dec = np.arange(g.n) + 1 <= g.L
            ck[f"{nm}_executor_reproduces_reference"] = bool(same and np.array_equal(ex["log"]["side_before"], st["side"])
                                                             and np.array_equal(ex["log"]["action"][dec],
                                                                                st["ref_action"][dec]))
            ck[f"{nm}_refused"] = int((ex["log"]["outcome"] == EX.O_REFUSED).sum())
            ck[f"{nm}_reference_trades"] = int(len(tr))
        # teacher table = the reconstructed reference states; reference action legal and optimal
        ck["teacher_side_equal"] = bool(np.array_equal(d.t_side, d.st_c["side"]))
        ck["teacher_ref_action_equal"] = bool(np.array_equal(d.t_ref_action, d.st_c["ref_action"]))
        rows = d.lab_act["rows"]
        a = d.lab_act["a"].astype(np.int64)
        ql = d.t_qlog[rows]
        legal = d.tg["legal"][rows]
        mx = np.nanmax(np.where(legal, ql, -np.inf), axis=1)
        ck["action_rows_ref_status_exact_reference"] = int((d.t_qstat[rows, a] == 0).sum())
        ck["action_rows"] = int(len(rows))
        ck["max_legal_qlog_minus_Gstar"] = float(np.max(mx - d.G_log)) if len(rows) else 0.0
        ck["ref_qlog_minus_Gstar_maxabs"] = float(np.max(np.abs(ql[np.arange(len(rows)), a] - d.G_log))) if len(rows) else 0.0
        ck["action_targets_optimal"] = bool(ck["max_legal_qlog_minus_Gstar"] <= 1e-9 and
                                            ck["ref_qlog_minus_Gstar_maxabs"] <= 1e-9 and
                                            ck["action_rows_ref_status_exact_reference"] == len(rows))
        ck["labels_before_holdout"] = bool(d.lab_pos["rows"].max() + 1 <= d.L < g_c.n and
                                           d.lab_ne["rows"].max() + 60 <= d.L)
        ck["ok"] = all(v for k, v in ck.items() if isinstance(v, bool))
        lab = {"position": {"rows": int(len(d.lab_pos["rows"])), "segments": d.lab_pos["segments"],
                            "class_rows": {nm: int((d.lab_pos["y"] == c).sum()) for c, nm in enumerate(("FLAT", "LONG",
                                                                                                        "SHORT"))}},
               "action": {k: v for k, v in d.lab_act.items() if not isinstance(v, np.ndarray)},
               "action_class_rows": {nm: int((d.lab_act["a"] == c).sum()) for c, nm in enumerate(("KEEP", "CLOSE",
                                                                                                  "TO_LONG", "TO_SHORT"))},
               "next_event": {"rows": int(len(d.lab_ne["rows"])), "class_counts": d.lab_ne["class_counts"],
                              "side_rows": int(len(d.lab_ne["side_rows"])),
                              "events_in_side_rows": d.lab_ne["events_in_side_rows"]}}
        # 3. saved L2: replay with the current code, same decisions and equity as stored, then the common metrics
        vd = vdir(cfg, o, "L2_SAVED")
        if not _done(vd):
            t1 = time.perf_counter()
            bvd = C.ROOT / cfg["inputs"]["v2_run"] / "B" / "variants" / cfg["inputs"]["baseline_variant"].format(oracle=o)
            res = json.loads((bvd / "result.json").read_text())
            boosters = M.lgbm_load(bvd / "model", res["model_info"]["files"])
            fl = M.compile_trees(boosters, len(d.mm["names"]) + 4)
            sim = P.simulate(g_e, d.mm["Xev"], d.K_eval, d.h_min, fl, True)
            dec = pl.read_parquet(bvd / "decisions.parquet", columns=["action"])["action"].to_numpy()
            ef0 = float(res["summary"]["equity_final"])
            rep = replay(hz_e, sim["trades"], g_e.equity0, terminal=V.TERMINAL)
            bc = {"equity_final_now": float(rep.summary["equity_final"]), "equity_final_stored": ef0,
                  "actions_equal": bool(np.array_equal(dec, sim["log"]["action"])),
                  "pnl_expected_instruction": cfg["inputs"]["baseline_pnl_expected"][o]}
            bc["rel"] = abs(bc["equity_final_now"] / ef0 - 1)
            bc["ok"] = bc["rel"] <= 1e-12 and bc["actions_equal"] and \
                abs(bc["equity_final_now"] - 1e4 - bc["pnl_expected_instruction"]) <= 0.01
            evaluate(ctx, d, vd, "L2_SAVED", sim, {"model": "saved v2 L2 (LightGBM-15, 3 heads, KEEP = 0), not refitted",
                                                   "prediction_check": {"ok": bc["ok"], **bc}},
                     time.perf_counter() - t1)
        # background: position controls on the evaluation period (PnL compared with stage A of v2)
        for nm, sd in (("FLAT", 0), ("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
            vd = vdir(cfg, o, f"CONTROL_{nm}")
            if _done(vd):
                continue
            t1 = time.perf_counter()
            req = np.full(g_e.n, sd, np.int8)
            sim = EX.execute(g_e, req, d.K_eval, d.h_min)
            ef_a = controls[nm]["summary"]["equity_final"]
            rep = replay(hz_e, sim["trades"], g_e.equity0, terminal=V.TERMINAL)
            pc = {"equity_final_now": float(rep.summary["equity_final"]), "equity_final_stage_A": ef_a,
                  "abs_diff": abs(float(rep.summary["equity_final"]) - ef_a), "ok": True,
                  "note": "background control; the stage-A PnL is shown for comparison (not a gate)"}
            evaluate(ctx, d, vd, f"CONTROL_{nm}", sim, {"model": f"constant request {nm}", "prediction_check": pc},
                     time.perf_counter() - t1)
        ck["seconds"] = time.perf_counter() - t0
        atomic_write_json({"checks": ck, "labels": lab}, rd / "oracles" / o / "prepare.json")
        out["oracles"][o] = {"ok": ck["ok"]}
        V.log(f"prepare {o}: checks ok {ck['ok']} ({ck['seconds']:.1f}s, RSS {_rss():.1f} GB)")
    return {"status": "COMPLETE" if all(v["ok"] for v in out["oracles"].values()) else "CHECK_FAILED", **out}


def _oracle_ok(cfg: dict, o: str) -> bool:
    p = _j(run_dir(cfg) / "oracles" / o / "prepare.json")
    return bool(p and p["checks"]["ok"])


# ------------------------------------------------------------------------------------------------ stage: M1 / M2 / M3
def st_m123(ctx: Ctx, sc: SClock, o: str) -> dict:
    from . import policy as P
    from . import soft as SO
    from . import tp_exec as EX
    from . import tp_labels as LB
    from . import tp_models as TM
    cfg = ctx.cfg
    if not _oracle_ok(cfg, o):
        for v in ("M1_POSITION", "M2_ACTION_RANK", "M3_NEXT_EVENT"):
            atomic_write_json({"oracle": o, "variant": v, "status": "INVALID", "note": "prepare checks failed"},
                              vdir(cfg, o, v) / "result.json")
        return {"status": "INVALID"}
    hz_c, g_c, hz_e, g_e, min_c, min_e = ctx.grids()
    d = ctx.oracle(o)
    th = ctx.threads
    prm = TM.lgbm_params(ctx.cfg1, cfg, th)
    names = d.mm["names"]
    Xdev, Xev = d.mm["Xdev"], d.mm["Xev"]
    mcfg = cfg["models"]
    # M1
    vd = vdir(cfg, o, "M1_POSITION")
    if not _done(vd):
        t0 = time.perf_counter()
        lp = d.lab_pos
        bst, info = TM.fit_multiclass(Xdev[lp["rows"]], lp["y"], lp["w"], 3, mcfg["M1_POSITION"]["num_iterations"], prm,
                                      names)
        chk = TM.save_reload_check(bst, vd / "model" / "m1.txt", Xev, th)
        S = TM.raw(chk.pop("booster"), Xev, th)
        sp = LB.CLS_SIDE[TM.argmax_first(S)]
        sim = EX.execute(g_e, _req_from_side(g_e.n, g_e.L, sp), d.K_eval, d.h_min)
        ins = TM.argmax_first(TM.raw(bst, Xdev[lp["rows"]], th))
        evaluate(ctx, d, vd, "M1_POSITION", sim, {"model": "LightGBM multiclass CE (3 classes), market BASE+",
                                                  "model_info": dict(info, params=_pj(prm)), "prediction_check": chk,
                                                  "train": {"rows": int(len(lp["rows"])), "segments": lp["segments"],
                                                            "in_sample_weighted_accuracy": float(
                                                                np.sum(lp["w"] * (ins == lp["y"])) / lp["w"].sum())}},
                 time.perf_counter() - t0)
    # M2
    vd = vdir(cfg, o, "M2_ACTION_RANK")
    if not _done(vd):
        t0 = time.perf_counter()
        la = d.lab_act
        r = la["rows"]
        tg = d.tg
        rem = np.maximum((tg["n"] - r) / 1440.0, 1.0 / 1440.0)
        side = tg["side"][r]
        ctxm = np.column_stack([(side > 0).astype(float), (side < 0).astype(float), tg["hold_left"][r], tg["left"][r] / rem])
        X = np.ascontiguousarray(np.column_stack([Xdev[r], ctxm]))
        nm2 = names + ["ctx_is_long", "ctx_is_short", "ctx_hold_left_min", "ctx_budget_rate"]
        legal = tg["legal"][r]
        bst, info = TM.fit_pairwise(X, la["a"], legal, la["w"], mcfg["M2_ACTION_RANK"]["num_iterations"], prm, nm2)
        import lightgbm as lgb
        fm = vd / "model" / "m2.txt"
        fm.parent.mkdir(parents=True, exist_ok=True)
        bst.save_model(str(fm))
        bl = lgb.Booster(model_file=str(fm))
        fl = SO.compile_multiclass(bl, X.shape[1])
        ins = SO.choose(TM.raw(bst, X, th), legal)
        sim = P.simulate_soft(g_e, Xev, d.K_eval, d.h_min, fl, True, 0)
        lg = sim["log"]
        decr = np.flatnonzero(np.isfinite(lg["pred"][:, 0]))
        pc = {"rows": int(len(decr))}
        if len(decr):
            from .pilot import _ctx_dec
            Xd = np.column_stack([Xev[decr], _ctx_dec(lg, decr, True)])
            lib, mem = TM.raw(bl, Xd, th), TM.raw(bst, Xd, th)
            used = lg["pred"][decr]
            msk = np.isfinite(used)
            pc["max_abs_kernel_vs_library"] = float(np.max(np.abs(used[msk] - lib[msk])))
            pc["max_abs_saved_vs_memory"] = float(np.max(np.abs(lib - mem)))
            pc["argmax_equal"] = bool(np.array_equal(SO.choose(lib, lg["reason"][decr] == 0), lg["action"][decr]))
            tol = 1e-12 + 1e-10 * np.abs(lib[msk])
            pc["ok"] = bool(np.all(np.abs(used[msk] - lib[msk]) <= tol) and pc["max_abs_saved_vs_memory"] <= 1e-12
                            and pc["argmax_equal"])
        else:
            pc["ok"] = True
        sim["log"]["outcome"] = sim["log"]["choice"]
        evaluate(ctx, d, vd, "M2_ACTION_RANK", sim, {
            "model": "LightGBM 4 logits, pairwise ranking of the reference action vs the other legal actions, "
                     "market BASE+ + L2 context of the own account", "model_info": dict(info, params=_pj(prm)),
            "prediction_check": pc, "train": {"rows": int(len(r)), "groups": la["groups"],
                                              "change_rows": la["change_rows"],
                                              "single_legal_excluded": la["single_legal_excluded"],
                                              "in_sample_weighted_agreement": float(
                                                  np.sum(la["w"] * (ins == la["a"])) / la["w"].sum()),
                                              "in_sample_agreement_change_rows": float(
                                                  (ins[la["a"] != 0] == la["a"][la["a"] != 0]).mean())
                                              if (la["a"] != 0).any() else None}}, time.perf_counter() - t0)
    # M3
    vd = vdir(cfg, o, "M3_NEXT_EVENT")
    if not _done(vd):
        t0 = time.perf_counter()
        ne = d.lab_ne
        c3 = mcfg["M3_NEXT_EVENT"]
        bt, it = TM.fit_multiclass(Xdev[ne["rows"]], ne["time_cls"], ne["w_time"], 5, c3["time"]["num_iterations"],
                                   prm, names)
        bs, is_ = TM.fit_multiclass(Xdev[ne["side_rows"]], ne["side_y"], ne["w_side"], 3, c3["side"]["num_iterations"],
                                    prm, names)
        ct = TM.save_reload_check(bt, vd / "model" / "m3_time.txt", Xev, th)
        cs = TM.save_reload_check(bs, vd / "model" / "m3_side.txt", Xev, th)
        tcls = TM.argmax_first(TM.raw(ct.pop("booster"), Xev, th))
        scls = TM.argmax_first(TM.raw(cs.pop("booster"), Xev, th))
        sp = np.where(tcls == 0, LB.CLS_SIDE[scls], EX.REQ_KEEP).astype(np.int8)
        sim = EX.execute(g_e, _req_from_side(g_e.n, g_e.L, sp), d.K_eval, d.h_min)
        ins_t = TM.argmax_first(TM.raw(bt, Xdev[ne["rows"]], th))
        evaluate(ctx, d, vd, "M3_NEXT_EVENT", sim, {
            "model": "LightGBM time-to-next-change (5 classes) + next-event side (3 classes), market BASE+; "
                     "NOW -> requested side, else KEEP",
            "model_info": {"time": dict(it, params=_pj(prm)), "side": is_},
            "prediction_check": {"time": ct, "side": cs, "ok": ct["ok"] and cs["ok"]},
            "train": {"time_rows": int(len(ne["rows"])), "class_counts": ne["class_counts"],
                      "side_rows": int(len(ne["side_rows"])), "events": ne["events_in_side_rows"],
                      "in_sample_now_recall": float((ins_t[ne["time_cls"] == 0] == 0).mean())
                      if (ne["time_cls"] == 0).any() else None,
                      "in_sample_now_predicted_rows": int((ins_t == 0).sum())},
            "eval_now_minutes": int((tcls == 0).sum())}, time.perf_counter() - t0)
    return {"status": "COMPLETE"}


def _pj(p: dict) -> dict:
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in p.items()}


# ------------------------------------------------------------------------------------------------ stage: M4
def query_status(OUT: np.ndarray, tol: float, E0: float):
    from .. import oracle_bnb as bb
    n = OUT.shape[0]
    st = np.full(n, D_PENDING, np.int8)
    ql = np.full(n, np.nan)
    s = OUT[:, 2]
    okq = (s == bb.OK) | (s == bb.GREEDY_FALLBACK)
    lo, hi = OUT[:, 0], OUT[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        lql = np.log(lo) - math.log(E0)
        lw = np.log(hi) - np.log(lo)
    good = okq & (lo > 0)
    ex = good & (lw <= tol)
    ql[good] = lql[good]
    st[ex] = D_EXACT
    st[good & ~ex] = D_INTERVAL
    st[okq & ~(lo > 0)] = D_INFEASIBLE
    st[(s >= 1) & ~okq] = D_ERROR
    st[(s == A_TIMEOUT) | (s == A_KILLED)] = D_TIMEOUT
    return ql, st


def m4_labels(ctx: Ctx, sc: SClock, d: OData) -> dict:
    """Forced-KEEP delay costs of the frozen sample (checkpointed portions of <= 8 queries under the watchdog)."""
    from .. import oracle_bnb as bb
    from .. import oracle_relaxed as orx
    from .. import oracle_action_targets as oat
    from . import tp_labels as LB
    cfg, rd = ctx.cfg, run_dir(ctx.cfg)
    mc = cfg["m4_sample"]
    hz_c, g_c, hz_e, g_e, min_c, min_e = ctx.grids()
    md = rd / "m4"
    qd = md / "q"
    qd.mkdir(parents=True, exist_ok=True)
    sp = pl.read_parquet(rd / "m4_sample_plan.parquet")
    rows = sp["row"].to_numpy()
    if hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest() != ctx.plan["m4_sample"]["rows_sha256"]:
        raise RuntimeError("M4 sample != frozen plan")
    chg = np.flatnonzero(d.st_c["ref_action"] != 0)
    if len(chg) != ctx.plan["m4_sample"]["change_rows_from_trades"]:
        raise RuntimeError("change rows of the reference states != the trade list of the plan")
    H = list(mc["horizons"])
    fqp = md / "query_plan.parquet"
    if not fqp.exists():
        recs = []
        for si, t in enumerate(rows):
            for hi, h in enumerate(H):
                free = LB.reference_free(d.st_c["ref_action"], int(t), h)
                q = LB.keep_query(d.st_c, d.K_cal, int(t), h)
                recs.append({"state": si, "row": int(t), "h_idx": hi, "d": h, "reference_free": free, **q})
        qp = pl.DataFrame(recs)
        qp = qp.with_columns(pl.when(pl.col("reference_free")).then(-1).otherwise(
            pl.col("reference_free").not_().cast(pl.Int64).cum_sum() - 1).alias("qi"))
        atomic_write_parquet(qp, fqp)
        atomic_write_json({"states": int(len(rows)), "values": int(qp.height),
                           "reference_free_values": int(qp["reference_free"].sum()),
                           "queries": int((~qp["reference_free"]).sum()), "frozen_at": V.now()}, md / "query_plan.json")
    qp = pl.read_parquet(fqp)
    qsel = qp.filter(~pl.col("reference_free")).sort("qi")
    Q = {k: qsel[k].to_numpy() for k in ("kind", "s0", "j0", "q0", "cb0", "r0", "t0")}
    nq = qsel.height

    def load_attempts():
        last = np.zeros((nq, bb.NOUT))
        last[:, 2] = -1
        natt = np.zeros(nq, np.int64)
        first = retry = 0
        files = sorted(qd.glob("p*.npz"))
        for f in files:
            z = np.load(f)
            last[z["idx"]] = z["OUT"]
            natt[z["idx"]] += 1
            if int(z["attempt"]) == 0:
                first += len(z["idx"])
            else:
                retry += len(z["idx"])
        return last, natt, first, retry, len(files)

    fend = md / "queries_end.json"
    qsec = float(cfg["budget"]["m4_query_seconds"])
    if not fend.exists() and nq:
        last0, natt0, f0_, r0_, _ = load_attempts()
        rok0 = np.isin(last0[:, 2], (bb.OVERFLOW_LIVE, bb.OVERFLOW_FLAT, bb.OVERFLOW_EVENTS, A_TIMEOUT, A_KILLED))
        work = ((natt0 == 0).any() and attempt_room(f0_, r0_, mc, 0) > 0) or             (((natt0 == 1) & rok0).any() and attempt_room(f0_, r0_, mc, 1) > 0)
        if not work:                     # nothing left to attempt (resume after a kill): no bounds recomputed
            atomic_write_json({"stop": "nothing_to_attempt", "first_attempts": int(f0_), "retry_attempts": int(r0_),
                               "unattempted": int((natt0 == 0).sum()), "stage_spent": sc.spent(), "t": V.now()}, fend)
    if not fend.exists() and nq:
        t0 = time.perf_counter()
        _inflight(rd, stage="m4", phase="relaxed_bounds")
        rg = orx.rgrid(g_c, d.h_eff)
        nbl = int(mc.get("band_layers", d.K_cal))
        band = orx.solve_relaxed(rg, d.K_cal, oat._r_ref(g_c.n, d.ref_c, d.K_cal), B=nbl, Bu=nbl,
                                 margin=int(mc["band_margin_minutes"]), threads=ctx.threads)
        tb = time.perf_counter() - t0
        bi = _j(md / "band.json") or {"sessions": []}
        bi["sessions"].append({"seconds": tb, "bytes": band.nbytes(), "rss_gb": _rss(), "t": V.now()})
        atomic_write_json(bi, md / "band.json")
        V.log(f"m4: relaxed bounds {tb:.1f}s {band.nbytes() / 1e9:.2f} GB")
        stop = None
        for attempt in (0, 1):
            last, natt, first, retry, nfiles = load_attempts()
            if attempt == 0:
                todo = [i for i in range(nq) if natt[i] == 0]
            else:
                rok = np.isin(last[:, 2], (bb.OVERFLOW_LIVE, bb.OVERFLOW_FLAT, bb.OVERFLOW_EVENTS, A_TIMEOUT, A_KILLED))
                todo = [i for i in range(nq) if natt[i] == 1 and rok[i]]
            ptr = 0
            while ptr < len(todo):
                window = qsec - sc.spent() - 2.0
                if window < 2.0:
                    stop = "query_seconds"
                    break
                room = attempt_room(first, retry, mc, attempt)
                if room <= 0:
                    stop = "attempt_cap_first" if attempt == 0 else "attempt_cap_retry"
                    break
                take = todo[ptr:ptr + min(int(mc["portion_max_queries"]), room)]
                idx = np.array(take, np.int64)
                maxl = int(mc["max_live_positions"] if attempt == 0 else mc["retry_max_live_positions"])
                to = min(float(mc["portion_timeout_seconds"]), window)
                name = f"p{nfiles:05d}"
                _inflight(rd, stage="m4", phase="queries", portion=name, idx=idx.tolist(), attempt=attempt, timeout=to,
                          maxl=maxl)
                tq = time.perf_counter()
                OUT = bb.run_queries(rg, band, {k: v[idx] for k, v in Q.items()}, margin=mc["search_margin_rel"],
                                     tol_tail=mc["tail_slack_rel"], maxl=maxl)
                secs = time.perf_counter() - tq
                tmp = qd / f"tmp_{name}.npz"
                np.savez(tmp, idx=idx, OUT=OUT, attempt=np.int64(attempt), seconds=np.float64(secs), maxl=np.int64(maxl))
                os.replace(tmp, qd / f"{name}.npz")
                _inflight(rd, stage="m4", phase="between")
                nfiles += 1
                ptr += len(idx)
                if attempt == 0:
                    first += len(idx)
                else:
                    retry += len(idx)
            if stop:
                break
        last, natt, first, retry, nfiles = load_attempts()
        atomic_write_json({"stop": stop or "plan_exhausted", "portions": nfiles, "first_attempts": first,
                           "retry_attempts": retry, "unattempted": int((natt == 0).sum()),
                           "seconds_queries_incl_bounds": time.perf_counter() - t0, "stage_spent": sc.spent(),
                           "t": V.now()}, fend)
        del band, rg
        import gc
        gc.collect()
    last, natt, first, retry, nfiles = load_attempts()
    ql, qs = query_status(last, float(mc["q_log_exact"]), g_c.equity0)
    # D = G* - Q_log(KEEP d); reference-free values are exactly 0
    S = len(rows)
    D = np.full((S, len(H)), np.nan)
    DS = np.full((S, len(H)), D_PENDING, np.int8)
    st_idx, h_idx = qp["state"].to_numpy(), qp["h_idx"].to_numpy()
    free = qp["reference_free"].to_numpy()
    qi = qp["qi"].to_numpy()
    D[st_idx[free], h_idx[free]] = 0.0
    DS[st_idx[free], h_idx[free]] = D_EXACT_REF
    nf = ~free
    if nq:
        DS[st_idx[nf], h_idx[nf]] = qs[qi[nf]]
        ex = nf & (qs[np.maximum(qi, 0)] == D_EXACT)
        D[st_idx[ex], h_idx[ex]] = d.G_log - ql[qi[ex]]
    neg = np.isfinite(D) & (D < 0)
    tiny = neg & (D >= -float(mc["negative_noise_zeroed"]))
    big_neg = int((neg & ~tiny).sum())
    zeroed = {"count": int(tiny.sum()), "max_abs": float(np.max(-D[tiny])) if tiny.any() else 0.0}
    D[tiny] = 0.0
    if big_neg:
        DS[neg & ~tiny] = D_ERROR
        D[neg & ~tiny] = np.nan
    ok_mask = np.isfinite(D)
    complete = ok_mask.all(axis=1)
    bins = sp["bin"].to_numpy()
    atomic_write_parquet(pl.DataFrame({"state": np.arange(S), "row": rows, "bin": bins, "group": sp["group"].to_numpy(),
                                       **{f"D_{h}": D[:, k] for k, h in enumerate(H)},
                                       **{f"status_{h}": DS[:, k] for k, h in enumerate(H)}}).with_columns(
        *[pl.col(f"D_{h}").fill_nan(None) for h in H]), md / "delay_labels.parquet")
    att_status = {DNAMES.get(int(k), str(k)): int((qs == k).sum()) for k in np.unique(qs)}
    summ = {"states_planned": int(S), "values_planned": int(S * len(H)), "reference_free_values": int(free.sum()),
            "queries_planned": int(nq), "first_attempts": int(first), "retry_attempts": int(retry),
            "attempts_total": int(first + retry), "query_status": att_status,
            "values_exact": int(ok_mask.sum()), "states_complete": int(complete.sum()),
            "bins_complete": int(len(np.unique(bins[complete]))), "negative_beyond_tolerance": big_neg,
            "negative_noise_zeroed": zeroed, "queries_end": _j(fend), "band": _j(md / "band.json"),
            "positive_values": {str(h): int((D[:, k] > 0).sum()) for k, h in enumerate(H)}}
    atomic_write_json(summ, md / "delay_summary.json")
    return {"D": D, "complete": complete, "bins": bins, "rows": rows, "summary": summ, "H": H}


def st_m4(ctx: Ctx, sc: SClock) -> dict:
    from . import tp_exec as EX
    from . import tp_labels as LB
    from . import tp_models as TM
    cfg, rd = ctx.cfg, run_dir(ctx.cfg)
    o = cfg["m4_sample"]["oracle"]
    if not _oracle_ok(cfg, o):
        for v in ("M4_DELAY_AUX", "M4_CONTROL"):
            atomic_write_json({"oracle": o, "variant": v, "status": "INVALID", "note": "prepare checks failed"},
                              vdir(cfg, o, v) / "result.json")
        return {"status": "INVALID"}
    d = ctx.oracle(o)
    hz_c, g_c, hz_e, g_e, min_c, min_e = ctx.grids()
    t0 = time.perf_counter()
    lab = m4_labels(ctx, sc, d)
    t_lab = time.perf_counter() - t0
    mc = cfg["models"]["M4"]
    lp = d.lab_pos
    _inflight(rd, stage="m4", phase="fit")
    pre = TM.prep_fit(d.mm["Xdev"][lp["rows"]])
    Z = TM.prep_apply(pre, d.mm["Xdev"][lp["rows"]])
    Zev = TM.prep_apply(pre, d.mm["Xev"])
    # auxiliary arrays: u_d = log1p(D_d / b_d), b_d = q90 of the positive values; inactive horizons disabled
    D, H = lab["D"], lab["H"]
    has = np.isfinite(D).any(axis=1)
    U = np.full_like(D, np.nan)
    M = np.isfinite(D)
    active, bvals = [], {}
    for k, h in enumerate(H):
        pos = D[:, k][np.isfinite(D[:, k]) & (D[:, k] > 0)]
        if len(pos):
            b = max(float(np.quantile(pos, 0.9)), 1e-9)
            bvals[str(h)] = b
            U[:, k] = np.log1p(D[:, k] / b)
            active.append(h)
        else:
            bvals[str(h)] = None
            M[:, k] = False
    complete_active = np.all(np.isfinite(D[:, [H.index(h) for h in active]]), axis=1) if active else np.zeros(len(D), bool)
    n_comp = int(complete_active.sum())
    bins_comp = int(len(np.unique(lab["bins"][complete_active])))
    if n_comp < 128 or bins_comp < 5 or not active:
        lab_status = "INSUFFICIENT_LABELS"
    elif n_comp < len(D):
        lab_status = "PARTIAL_LABELS"
    else:
        lab_status = "COMPLETE"
    sel = has & M.any(axis=1)
    bsel = lab["bins"][sel]
    present = np.unique(bsel)
    cnt = {int(b): int((bsel == b).sum()) for b in present}
    Vw = np.array([1.0 / (len(present) * cnt[int(b)]) for b in bsel]) if sel.any() else np.zeros(0)
    Vw = Vw / Vw.mean() if len(Vw) else Vw
    perm = np.random.default_rng(int(cfg["m4_sample"]["seed"])).permutation(int(sel.sum()))
    Za = TM.prep_apply(pre, d.mm["Xdev"][lab["rows"][sel]])[perm]
    aux = {"Z": Za, "U": U[sel][perm], "M": M[sel][perm], "V": Vw[perm]}
    info_aux = {"label_status": lab_status, "states_complete_active": n_comp, "bins_complete_active": bins_comp,
                "active_horizons": active, "b": bvals, "aux_states_used": int(sel.sum()),
                "time_bins_present": [int(b) for b in present], "delay_summary": lab["summary"],
                "label_seconds": t_lab}
    out = {}
    for variant, lam in (("M4_CONTROL", 0.0), ("M4_DELAY_AUX", float(mc["aux_weight"]["M4_DELAY_AUX"]))):
        vd = vdir(cfg, o, variant)
        if _done(vd):
            continue
        if variant == "M4_DELAY_AUX" and lab_status == "INSUFFICIENT_LABELS":
            atomic_write_json({"oracle": o, "variant": variant, "status": "INSUFFICIENT_LABELS", "aux": info_aux},
                              vd / "result.json")
            continue
        t1 = time.perf_counter()
        th_, tinfo = TM.mlp_train(Z, lp["y"], lp["w"], aux, mc, lam, 37)   # same aux batches, lam = 0: no effect
        TM.mlp_save(th_, pre, vd / "model" / "m4.npz", {"variant": variant, "aux_weight": lam})
        th2, pre2 = TM.mlp_load(vd / "model" / "m4.npz")
        S1 = TM.mlp_forward(th_, Zev)[1]
        S2 = TM.mlp_forward(th2, TM.prep_apply(pre2, d.mm["Xev"]))[1]
        pc = {"max_abs": float(np.max(np.abs(S1 - S2))), "decisions_equal": bool(np.array_equal(
            TM.argmax_first(S1), TM.argmax_first(S2)))}
        pc["ok"] = bool(np.all(np.abs(S1 - S2) <= 1e-12 + 1e-10 * np.abs(S1)) and pc["decisions_equal"])
        sp_ = LB.CLS_SIDE[TM.argmax_first(S2)]
        sim = EX.execute(g_e, _req_from_side(g_e.n, g_e.L, sp_), d.K_eval, d.h_min)
        ins = TM.argmax_first(TM.mlp_forward(th_, Z)[1])
        a_tr = TM.mlp_forward(th_, Za)[2] if len(Za) else np.zeros((0, 3))
        mse_aux = {str(h): float(np.mean((a_tr[aux["M"][:, k], k] - aux["U"][aux["M"][:, k], k]) ** 2))
                   if aux["M"][:, k].any() else None for k, h in enumerate(H)}
        out[variant] = evaluate(ctx, d, vd, variant, sim, {
            "model": f"shared tanh(32) network, 3 position logits + 3 delay outputs, aux weight {lam}",
            "model_info": {"train": tinfo, "aux_weight": lam}, "prediction_check": pc, "aux": info_aux,
            "label_status": lab_status if variant == "M4_DELAY_AUX" else None,
            "train": {"rows": int(len(lp["rows"])), "in_sample_weighted_accuracy": float(
                np.sum(lp["w"] * (ins == lp["y"])) / lp["w"].sum()), "aux_mse_u_in_sample": mse_aux}},
            time.perf_counter() - t1)
    return {"status": "COMPLETE", "labels": lab_status}


# ------------------------------------------------------------------------------------------------ stage: M5
def st_m5(ctx: Ctx, sc: SClock) -> dict:
    from ..replay import replay
    from . import tp_exec as EX
    from . import tp_labels as LB
    from . import tp_metrics as MT
    from . import tp_models as TM
    cfg, rd = ctx.cfg, run_dir(ctx.cfg)
    o = cfg["m4_sample"]["oracle"]
    if not _oracle_ok(cfg, o):
        for v in ("M5_ROLLOUT", "M5_CONTROL"):
            atomic_write_json({"oracle": o, "variant": v, "status": "INVALID", "note": "prepare checks failed"},
                              vdir(cfg, o, v) / "result.json")
        return {"status": "INVALID"}
    d = ctx.oracle(o)
    hz_c, g_c, hz_e, g_e, min_c, min_e = ctx.grids()
    mc = cfg["models"]["M5"]
    lp = d.lab_pos
    md = rd / "m5"
    md.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    _inflight(rd, stage="m5", phase="control_fit")
    pre = TM.prep_fit(d.mm["Xdev"][lp["rows"]])
    Z = TM.prep_apply(pre, d.mm["Xdev"][lp["rows"]])
    Zev = TM.prep_apply(pre, d.mm["Xev"])
    p = Z.shape[1]
    fc = md / "control.npz"
    if fc.exists():
        z = np.load(fc)
        W0, b0, cinfo = z["W"], z["b"], json.loads(bytes(z["info"]).decode())
    else:
        W0, b0, cinfo = TM.softmax_fit(Z, lp["y"].astype(np.int64), lp["w"], float(mc["alpha"]), int(mc["maxiter"]),
                                       float(mc["gtol"]))
        cinfo["seconds"] = time.perf_counter() - t0
        tmp = md / "control.tmp.npz"
        np.savez(tmp, W=W0, b=b0, med=pre["med"], mu=pre["mu"], sd=pre["sd"],
                 info=np.frombuffer(json.dumps(cinfo).encode(), np.uint8))
        os.replace(tmp, fc)
    theta0 = np.c_[W0, b0].ravel()
    warm, L = d.warm, d.L
    ref_side_c = d.st_c["side"].astype(np.int8)

    def run_train(theta):
        T = theta.reshape(3, p + 1)
        S = TM.linear_scores(Z, T[:, :p], T[:, p])
        req = np.full(g_c.n, EX.REQ_KEEP, np.int8)
        req[lp["rows"]] = LB.CLS_SIDE[TM.argmax_first(S)]
        return EX.execute(g_c, req, d.K_cal, d.h_min, warm_keep=warm)

    Lc = g_c.L + 1

    def fitness(theta):
        ex = run_train(theta)
        return MT.imitation(ref_side_c[:Lc], ex["log"]["side_before"][:Lc], min_c[:Lc], warm)

    fitness(TM.centre(theta0, p))                     # JIT warm-up (counted in the stage, not in the 416 runs)
    tb = time.perf_counter()
    fitness(TM.centre(theta0, p))                     # benchmark of one full fitness run after warm-up
    per_run = max(time.perf_counter() - tb, 1e-3)
    _inflight(rd, stage="m5", phase="es")
    es = TM.es_optimise(theta0, p, fitness, mc["es"], sc.left, per_run * 1.25, log=V.log)
    hist = pl.DataFrame(es["history"])
    atomic_write_parquet(hist, md / "fitness_history.parquet")
    np.savez(md / "best.npz", theta=es["best_theta"], control=es["control_theta"], med=pre["med"], mu=pre["mu"],
             sd=pre["sd"])
    # checks: the best candidate's J re-computed through the reporting path (trade list -> sides -> metrics) and
    # the booking of the training rollouts of the control and the best (plus two sampled candidates' J)
    chk = {}
    _inflight(rd, stage="m5", phase="checks")
    for nm, th in (("control", es["control_theta"]), ("best", es["best_theta"])):
        ex = run_train(th)
        side2 = EX.side_after_open(g_c, ex["trades"])[:Lc]
        m2 = MT.imitation(ref_side_c[:Lc], side2, min_c[:Lc], warm)
        rep = replay(hz_c, ex["trades"], g_c.equity0, terminal=V.TERMINAL)
        rel = abs(rep.summary["equity_final"] / ex["cash_final_solver"] - 1) if ex["cash_final_solver"] > 0 else None
        stored = es["control_metrics"] if nm == "control" else es["best_metrics"]
        chk[nm] = {"J_fitness": stored["J"], "J_reporting_path": m2["J"], "J_equal": m2["J"] == stored["J"],
                   "sides_equal": bool(np.array_equal(side2, ex["log"]["side_before"][:Lc])),
                   "booking_rel": rel, "openings": ex["openings"], "constraints_ok": bool(
                       ex["openings"] <= d.K_cal and all(int(x["exit"]) - int(x["entry"]) >= d.h_eff
                                                          for x in ex["trades"] if not x["terminal"])),
                   "first_fill_after_warmup": bool(len(ex["trades"]) == 0 or int(ex["trades"]["entry"].min()) > warm),
                   "train_metrics": {k: m2[k] for k in ("J", "L_position", "accuracy", "events_ref", "events_student",
                                                        "missed_tol5", "extra_tol5")}}
    hrow = es["history"][min(len(es["history"]) - 1, 5)]
    chk["ok"] = all(chk[k]["J_equal"] and chk[k]["sides_equal"] and chk[k]["booking_rel"] is not None and
                    chk[k]["booking_rel"] <= 1e-9 and chk[k]["constraints_ok"] and chk[k]["first_fill_after_warmup"]
                    for k in ("control", "best"))
    chk["selection_uses_holdout"] = False
    es_info = {"status": es["status"], "generations": es["generations"], "fitness_runs": es["runs"],
               "per_run_seconds": per_run, "s0": es["s0"], "best_idx": es["best_idx"],
               "J_train_control": es["control_metrics"]["J"], "J_train_best": es["best_metrics"]["J"],
               "train_control": {k: es["control_metrics"][k] for k in ("L_position", "events_student", "extra_tol5")},
               "train_best": {k: es["best_metrics"][k] for k in ("L_position", "events_student", "extra_tol5")},
               "train_f1_tol5": {"control": es["control_metrics"]["tol5"]["f1"], "best": es["best_metrics"]["tol5"]["f1"]},
               "changed": bool(es["best_idx"] != 0), "checks": chk, "control_fit": cinfo,
               "seconds_es": time.perf_counter() - t0, "sampled_history_row": hrow}
    atomic_write_json(es_info, md / "es.json")
    for variant, th in (("M5_CONTROL", es["control_theta"]), ("M5_ROLLOUT", es["best_theta"])):
        vd = vdir(cfg, o, variant)
        if _done(vd):
            continue
        t1 = time.perf_counter()
        T = th.reshape(3, p + 1)
        np.savez(vd / "model.npz", W=T[:, :p], b=T[:, p], med=pre["med"], mu=pre["mu"], sd=pre["sd"])
        z = np.load(vd / "model.npz")
        S1 = TM.linear_scores(Zev, T[:, :p], T[:, p])
        S2 = TM.linear_scores(TM.prep_apply({k: z[k] for k in ("med", "mu", "sd")}, d.mm["Xev"]), z["W"], z["b"])
        pc = {"max_abs": float(np.max(np.abs(S1 - S2))), "decisions_equal": bool(np.array_equal(
            TM.argmax_first(S1), TM.argmax_first(S2)))}
        pc["ok"] = bool(np.all(np.abs(S1 - S2) <= 1e-12 + 1e-10 * np.abs(S1)) and pc["decisions_equal"]) and chk["ok"]
        sp_ = LB.CLS_SIDE[TM.argmax_first(S2)]
        sim = EX.execute(g_e, _req_from_side(g_e.n, g_e.L, sp_), d.K_eval, d.h_min)
        evaluate(ctx, d, vd, variant, sim, {
            "model": "linear 3-score position policy on standardised market BASE+" +
                     (" (weighted softmax regression)" if variant == "M5_CONTROL" else
                      " after the bounded trajectory optimisation of the training J"),
            "prediction_check": pc, "es": es_info if variant == "M5_ROLLOUT" else {
                "control_fit": cinfo, "J_train": es["control_metrics"]["J"]},
            "status_es": es["status"] if variant == "M5_ROLLOUT" else None}, time.perf_counter() - t1)
    return {"status": "COMPLETE", "es": es["status"]}


# ------------------------------------------------------------------------------------------------ stage: finish
def st_finish(ctx: Ctx, sc: SClock) -> dict:
    from .tp_report import build, table
    rows = table(ctx.cfg)
    out = run_dir(ctx.cfg)
    atomic_write_parquet(pl.DataFrame(rows), out / "summary_table.parquet")
    build(ctx.cfg)
    return {"status": "COMPLETE", "rows": len(rows)}


# ------------------------------------------------------------------------------------------------ worker
def worker(threads: int) -> int:
    import numba
    from ..featgen.campaign4 import high_qos
    high_qos()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    cfg = load_config()
    freeze_plan(cfg)                                  # verifies code / config against the frozen plan
    rd = run_dir(cfg)
    bud = _j(rd / "budget.json") or {}
    snap = dict(bud.get("stage_spent", {}))
    caps = cfg["budget"]["stages"]
    ctx = Ctx(cfg, threads)
    fns = {"prepare": st_prepare, "m4": st_m4, "m5": st_m5, "finish": st_finish}
    for s in STAGES:
        if stage_final(cfg, s):
            continue
        sc = SClock(s, caps[s], snap.get(s, 0.0))
        _inflight(rd, stage=s, phase="start")
        set_stage(cfg, s, status="RUNNING", final=False)
        t0 = time.perf_counter()
        try:
            if s.startswith("m123:") and s.split(":", 1)[1] not in cfg["oracles"]:
                r = {"status": "SKIPPED_NOT_IN_CONFIG"}
            elif s.startswith("m123:"):
                r = st_m123(ctx, sc, s.split(":", 1)[1])
            else:
                r = fns[s](ctx, sc)
            set_stage(cfg, s, final=True, seconds_this_session=time.perf_counter() - t0,
                      **{k: v for k, v in r.items() if k != "oracles"}, oracles=r.get("oracles"))
        except Exception as e:  # noqa: BLE001 - a technical error is INVALID of the stage, the others still run
            import traceback
            V.log(f"stage {s}: ERROR {e!r}")
            set_stage(cfg, s, status="ERROR", final=True, error=repr(e), tb=traceback.format_exc()[-4000:])
        V.log(f"stage {s}: {(_j(stage_file(cfg, s)) or {}).get('status')} ({time.perf_counter() - t0:.1f}s, "
              f"RSS {_rss():.1f} GB)")
    _inflight(rd, stage=None, phase="done")
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="target pilot (no arguments: status)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.worker:
        return worker(a.threads)
    if a.run:
        from ..featgen.campaign4 import high_qos
        high_qos()
        st = supervise(cfg, a.threads)
        V.log(f"run status: {json.dumps(st, default=str)[:2000]}")
        return 0
    if a.report:
        from .tp_report import build
        print(build(cfg))
        return 0
    print(json.dumps(status(cfg), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
