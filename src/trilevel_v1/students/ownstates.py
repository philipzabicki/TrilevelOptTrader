"""L2 also trained on its own states: one bounded round for f0.5_h0 and f4_h120 (docs/l2_own_states_contract.md,
configs/l2_own_states_pilot.json).

    python -m trilevel_v1.students.ownstates            # status (nothing is computed)
    python -m trilevel_v1.students.ownstates --run      # supervised production run; resume = the same command
    python -m trilevel_v1.students.ownstates --report   # rebuild reports/l2_own_states_pilot_20261111.md

Per Oracle (fixed order):
  1. the saved v2 L2 baseline is replayed on the holdout and compared with its stored result (code check);
  2. the baseline runs its own account on calibration (FLAT / 10 000, forced KEEP in the warm-up month, then alone
     to 2026-08-01, K_calibration global); the state before every action is the Student's (reference_states of its
     own trade list), checked against the kernel's decision log;
  3. a frozen plan of up to 1000 states (uniform in time, open LONG, open SHORT) and all their legal action queries
     is written before any query;
  4. KEEP and every legal action of each state are valued by the exact pruned search (oracle_bnb) on relaxed
     bounds centred on the Student's remaining budget, in portions of <= 16 queries with an atomic checkpoint; a
     watchdog in the supervising process kills a portion after its timeout (<= 60 s) and the Oracle at its deadline;
  5. L2_own_states = the baseline's LightGBM-15 L2 fitted once from scratch on the teacher rows and the complete own
     states with the 50 / 50 source weights, frozen, replayed on the holdout with its own account (mtm_v2).
The clock (1800 s) and RAM limit (32 GB, process tree) are cumulative and never reopened."""
from __future__ import annotations

import time

T_START = time.monotonic()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from hlhist.io import atomic_write_json, atomic_write_parquet  # noqa: E402

from . import common as C  # noqa: E402
from . import v2common as V  # noqa: E402

# the production config; TRILEVEL_OWNSTATES_CONFIG only for technical smoke tests on a scratch copy (own run id)
CONFIG = Path(os.environ.get("TRILEVEL_OWNSTATES_CONFIG", C.ROOT / "configs" / "l2_own_states_pilot.json"))
MOD_OWN = V.MOD_PILOT + ("students/ownstates.py",)
MOD_QUERY = ("oracle_budget.py", "oracle_action_targets.py", "oracle_relaxed.py", "oracle_bnb.py", "market.py",
             "sizing.py", "costs.py", "students/ownstates.py")
ACTS = ("keep", "close", "to_long", "to_short")
GROUPS = ("uniform_time", "open_long", "open_short", "uniform_fill", "all_available")
# per-action value status of the own-state table (codes 0..6 as oracle_action_targets.QSTATUS, 7 added here)
Q_EXACT, Q_NONE, Q_INTERVAL, Q_PENDING, Q_ERROR, Q_INFEASIBLE, Q_TIMEOUT = 1, 2, 3, 4, 5, 6, 7
QNAMES = {1: "EXACT", 2: "NONE", 3: "INTERVAL", 4: "PENDING", 5: "ERROR", 6: "BASELINE_INFEASIBLE", 7: "TIMEOUT"}
# status of one query attempt (column 2 of OUT from oracle_bnb; negative codes are written by this module)
A_TIMEOUT = -10.0
A_KILLED = -11.0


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


def odir(cfg: dict, o: str) -> Path:
    d = run_dir(cfg) / "oracles" / o
    d.mkdir(parents=True, exist_ok=True)
    return d


def v2_dir(cfg: dict) -> Path:
    return C.ROOT / cfg["inputs"]["v2_run"]


def _j(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def oracle_seed(o: str) -> int:
    return 37 + zlib.crc32(o.encode())


def rss_gb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return mi.rss / 1e9


# ------------------------------------------------------------------------------------------------ worker clock
class WClock:
    """Spent production seconds seen from the worker: spent at launch (from the supervisor) + own monotonic time
    since the module was imported (the supervisor's clock is the authority; a small safety margin covers the
    launch latency)."""

    def __init__(self, spent0: float, limit: float):
        self.spent0, self.limit = float(spent0), float(limit)

    def spent(self) -> float:
        return self.spent0 + (time.monotonic() - T_START)


def oracle_deadline(cfg: dict, i: int) -> float:
    b = cfg["budget"]
    return min(float(b["wall_seconds"]), float(b["per_oracle_initial_seconds"]) * (i + 1))


# ------------------------------------------------------------------------------------------------ pure pieces
def rollout(g, Xm: np.ndarray, K: int | None, h_min: int, fl, warm: int) -> dict:
    """The L2 kernel (policy.run_policy, unchanged) on its own account over the whole grid g; decisions with a fill
    at an open <= warm are blocked (forced KEEP of the warm-up rows t < warm; the account is FLAT there)."""
    from ..oracle_budget import eff_hold
    from ..oracle_solver import TRADE_DTYPE
    from . import policy as P
    if Xm.shape[0] != g.n:
        raise ValueError("market rows != grid minutes")
    exe = g.exe.copy()
    exe[1:warm + 1] = False
    out = P.run_policy(np.ascontiguousarray(Xm, dtype=np.float64), K is not None, g.n, g.L, exe,
                       -1 if K is None else int(K), eff_hold(h_min), g.pe, g.fo, g.X, g.Y, g.lotf, g.equity0,
                       bool(getattr(g, "mtm", False)), *fl.args())
    (e, x, s, term, cash, used, side, usedl, hold, brate, lcash, reason, pred, act, choice) = out
    tr = np.zeros(len(e), dtype=TRADE_DTYPE)
    tr["entry"], tr["exit"], tr["side"], tr["terminal"] = e, x, s, term
    return {"trades": tr, "cash_final_solver": float(cash), "openings": int(used),
            "log": {"side_before": side, "used_before": usedl, "hold_left": hold, "budget_rate": brate,
                    "cash_before_solver": lcash, "reason": reason, "pred": pred, "action": act, "choice": choice}}


def own_states(g, ro: dict, K, h_eff: int, warm: int) -> dict:
    """Account state of the Student before each action (reference_states of its own trades), legality, and the
    checks against the kernel's log (side / budget / cash bitwise, reason codes after the warm-up)."""
    from .. import oracle_action_targets as oat
    st = oat.reference_states(g, ro["trades"])
    lg = ro["log"]
    reasons, c_after = oat.legality(g, st, K, h_eff)
    n, L = g.n, g.L
    t = np.arange(n)
    dec = (t >= warm) & (t + 1 <= L)
    chk = {"side_equal": bool(np.array_equal(st["side"], lg["side_before"])),
           "used_equal": bool(np.array_equal(st["used"], lg["used_before"].astype(np.int64))),
           "cash_equal": bool(np.array_equal(st["cash"], lg["cash_before_solver"])),
           "reasons_equal_after_warmup": bool(np.array_equal(reasons[dec], lg["reason"][dec])),
           "warmup_flat": bool((st["side"][:warm + 1] == 0).all() and (st["used"][:warm + 1] == 0).all())}
    hl = np.where(st["side"] != 0, np.maximum(0, st["entry"] + h_eff - (t + 1)), 0)
    chk["hold_left_equal"] = bool(np.array_equal(hl, lg["hold_left"]))
    chk["ok"] = all(chk.values())
    return {"st": st, "reasons": reasons, "c_after": c_after, "check": chk}


def candidates(reasons: np.ndarray, warm: int, L: int) -> np.ndarray:
    t = np.arange(reasons.shape[0])
    ok = (t >= warm) & (t + 1 <= L) & (reasons[:, 0] == 0) & (reasons[:, 1:] == 0).any(axis=1)
    return np.flatnonzero(ok)


def _vdc_order(m: int) -> np.ndarray:
    """Visiting order of m time-sorted items such that every prefix is spread over time (van der Corput)."""
    if m <= 0:
        return np.zeros(0, np.int64)
    bits = max(1, int(math.ceil(math.log2(m))))
    M = 1 << bits
    seen = np.zeros(m, bool)
    out = []
    for k in range(M):
        r = int(bin(k)[2:].zfill(bits)[::-1], 2)          # bit reversal = vdc(k) * M
        i = (r * m) // M
        if not seen[i]:
            seen[i] = True
            out.append(i)
    return np.array(out, np.int64)


def sample_plan(cand: np.ndarray, side: np.ndarray, age: np.ndarray, scfg: dict, seed: int) -> dict:
    """Frozen selection of the states (indices into the candidate rows cand, time-sorted) and their order.
    side / age per candidate. Returns {'pos': positions into cand in visiting order, 'group': group code,
    'strata': stratum (-1 for the uniform streams), 'edges': stratum edges}."""
    rng = np.random.default_rng(seed)
    N = len(cand)
    mx = int(scfg["max_states"])
    group = np.full(N, -1, np.int8)
    strata = np.full(N, -1, np.int16)
    edges = {}
    if N <= mx:
        group[:] = 4
    else:
        nu = min(int(scfg["uniform_time"]), N)
        pos = np.floor((np.arange(nu) + rng.uniform()) * N / nu).astype(np.int64)
        group[pos] = 0
        na, nt = int(scfg["age_bins"]), int(scfg["time_bins"])
        t0, t1 = int(cand[0]), int(cand[-1])
        for gcode, sgn, quota in ((1, 1, int(scfg["open_long"])), (2, -1, int(scfg["open_short"]))):
            idx = np.flatnonzero(side == sgn)
            if not len(idx):
                edges[GROUPS[gcode]] = None
                continue
            ea = np.quantile(age[idx], np.arange(1, na) / na)
            ab = np.searchsorted(ea, age[idx], side="right")
            tb = np.minimum(((cand[idx] - t0) * nt) // (t1 - t0 + 1), nt - 1)
            sidx = ab * nt + tb
            edges[GROUPS[gcode]] = {"age_edges": ea.tolist(), "time_edges": [t0 + (t1 - t0 + 1) * k // nt
                                                                                for k in range(nt + 1)],
                                    "candidates": int(len(idx)),
                                    "per_stratum": np.bincount(sidx, minlength=na * nt).tolist()}
            perms = [rng.permutation(idx[sidx == s]) for s in range(na * nt)]
            ptr = [0] * (na * nt)
            picked = 0
            while picked < quota and any(ptr[s] < len(perms[s]) for s in range(na * nt)):
                for s in range(na * nt):
                    if picked >= quota:
                        break
                    while ptr[s] < len(perms[s]):
                        c = perms[s][ptr[s]]
                        ptr[s] += 1
                        if group[c] >= 0:                 # duplicate of an earlier group: skipped
                            continue
                        group[c] = gcode
                        strata[c] = s
                        picked += 1
                        break
        need = mx - int((group >= 0).sum())
        if need > 0:
            rest = np.flatnonzero(group < 0)
            take = min(need, len(rest))
            if take:
                p2 = rest[np.floor((np.arange(take) + rng.uniform()) * len(rest) / take).astype(np.int64)]
                group[p2] = 3
    streams = []
    for codes in ((0, 3, 4), (1,), (2,)):
        p = np.flatnonzero(np.isin(group, codes))           # time-sorted (cand is sorted)
        streams.append(list(p[_vdc_order(len(p))]))
    order, ptr = [], [0, 0, 0]
    pattern = (0, 1, 0, 2)
    while any(ptr[s] < len(streams[s]) for s in range(3)):
        for s in pattern:
            if ptr[s] < len(streams[s]):
                order.append(streams[s][ptr[s]])
                ptr[s] += 1
    order = np.array(order, np.int64)
    return {"pos": order, "group": group[order], "strata": strata[order], "edges": edges}


def state_queries(g, st: dict, c_after: np.ndarray, reasons: np.ndarray, K, rows: np.ndarray) -> dict:
    """Queries of KEEP and every legal action of each state row (oracle_action_targets._query_of on the Student's
    own state: cash / q / entry / remaining K inherited; no reference shortcut)."""
    from .. import oracle_action_targets as oat
    out = {k: [] for k in ("state", "row", "action", "kind", "s0", "j0", "q0", "cb0", "r0", "t0")}
    for si, t in enumerate(rows):
        t = int(t)
        for a in range(4):
            if reasons[t, a] != 0:
                continue
            q = oat._query_of(g, st, c_after, K, t, a)
            out["state"].append(si)
            out["row"].append(t)
            out["action"].append(a)
            for k in ("kind", "s0", "j0", "q0", "cb0", "r0", "t0"):
                out[k].append(q[k])
    typ = {"state": np.int64, "row": np.int64, "action": np.int8, "kind": np.int64, "s0": np.int64, "j0": np.int64,
           "q0": np.float64, "cb0": np.float64, "r0": np.int64, "t0": np.int64}
    return {k: np.array(v, dtype=typ[k]) for k, v in out.items()}


def max_openings(kind: np.ndarray, j0: np.ndarray, t0: np.ndarray, L: int, h: int) -> np.ndarray:
    """Upper bound of the openings any legal continuation of a query can still make (counted like r0 of oracle_bnb:
    kind 1 includes the forced opening at j0). Openings are fills <= L; after an opening at j the next one (a
    reversal, or an opening after a close at e >= j + h) is at a fill >= j + h. kind 0 (flat from t0): first opening
    >= t0; kind 1: j0, then >= j0 + h; kind 2 (position entered at j0, from t0): first new opening (reversal)
    >= max(t0, j0 + h). With r0 >= this bound the budget constraint can never bind, so the value of the query is
    the unlimited (K = None) value from the same state."""
    h = max(1, int(h))
    a = np.where(kind == 1, j0, np.where(kind == 2, np.maximum(t0, j0 + h), t0)).astype(np.int64)
    return np.where(a <= L, (L - a) // h + 1, 0).astype(np.int64)


def query_keys(Q: dict, scope: dict) -> list[str]:
    """Exact cache key of every query: the full start state (floats as exact hex) and the scope."""
    sc = json.dumps(scope, sort_keys=True)
    keys = []
    for i in range(len(Q["kind"])):
        eng = int(Q["engine"][i]) if "engine" in Q else 0
        s = (f"{sc}|{int(Q['kind'][i])}|{int(Q['s0'][i])}|{int(Q['j0'][i])}|{float(Q['q0'][i]).hex()}|"
             f"{float(Q['cb0'][i]).hex()}|{int(Q['r0'][i])}|{int(Q['t0'][i])}|{eng}")
        keys.append(hashlib.sha1(s.encode()).hexdigest()[:20])
    return keys


def query_status(OUT: np.ndarray, tol: float, E0: float):
    """Per query: (q_log, width, status code Q_*) from the final attempt rows (column 2 = bnb status or A_*)."""
    from .. import oracle_bnb as bb
    n = OUT.shape[0]
    st = np.full(n, Q_PENDING, np.int8)
    ql = np.full(n, np.nan)
    w = np.full(n, np.nan)
    s = OUT[:, 2]
    okq = (s == bb.OK) | (s == bb.GREEDY_FALLBACK)
    lo, hi = OUT[:, 0], OUT[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        lql = np.log(lo) - math.log(E0)
        lw = np.log(hi) - np.log(lo)
    good = okq & (lo > 0)
    ex = good & (lw <= tol)
    ql[good] = lql[good]
    w[good] = lw[good]
    st[ex] = Q_EXACT
    st[good & ~ex] = Q_INTERVAL
    st[okq & ~(lo > 0)] = Q_INFEASIBLE
    st[(s >= 1) & ~okq] = Q_ERROR
    st[(s == A_TIMEOUT) | (s == A_KILLED)] = Q_TIMEOUT
    # s == -1 (never attempted) stays PENDING
    return ql, w, st


def assemble(n_states: int, reasons_rows: np.ndarray, Q: dict, ql: np.ndarray, qs: np.ndarray) -> dict:
    """Per state: Q_log / status per action, targets A(s, a) = Q_log(a) - Q_log(KEEP) from exact values only,
    completeness (KEEP and every legal non-KEEP action exact)."""
    qlog = np.full((n_states, 4), np.nan)
    qst = np.full((n_states, 4), Q_NONE, np.int8)
    si, a = Q["state"], Q["action"].astype(np.int64)
    qlog[si, a] = ql
    qst[si, a] = qs
    legal = reasons_rows == 0
    ex = qst == Q_EXACT
    keep_ok = ex[:, 0] & legal[:, 0]
    tgt = np.full((n_states, 4), np.nan)
    for b in range(1, 4):
        m = ex[:, b] & keep_ok
        tgt[m, b] = qlog[m, b] - qlog[m, 0]
    tgt[keep_ok, 0] = 0.0
    complete = keep_ok & np.all(~legal[:, 1:] | ex[:, 1:], axis=1) & legal[:, 1:].any(axis=1)
    k = np.isfinite(tgt[:, 1:]).sum(axis=1)               # non-KEEP targets (as k_t of the baseline)
    return {"qlog": qlog, "qstat": qst, "target": tgt, "complete": complete, "k": k}


def mixture_weights(k_H: np.ndarray, k_S: np.ndarray, share_S: float = 0.5) -> dict:
    """w_H = (1 - share) / k per teacher row, w_S = share * (N_H / N_S) / k per own state (per legal pair outside
    KEEP). Sum over the pairs: (1 - share) N_H and share N_H; total N_H (the baseline's sum with 1 / k)."""
    N_H, N_S = int(len(k_H)), int(len(k_S))
    if N_S == 0:
        return {"status": "NO_COMPLETE_OWN_STATES", "N_H": N_H, "N_S": 0, "W_H": None, "W_S": None}
    if (k_H <= 0).any() or (k_S <= 0).any():
        raise ValueError("a training row without a target")
    W_H = (1.0 - share_S) / k_H
    W_S = share_S * (N_H / N_S) / k_S
    return {"status": "OK", "N_H": N_H, "N_S": N_S, "W_H": W_H, "W_S": W_S,
            "sum_H": float((W_H * k_H).sum()), "sum_S": float((W_S * k_S).sum())}


# ------------------------------------------------------------------------------------------------ supervisor
def _write_inflight(d: Path, **kw):
    atomic_write_json(dict(kw, t=V.now()), d / "inflight.json")


def record_killed_portion(qd: Path, infl: dict, code: float) -> None:
    """A portion stopped by the watchdog counts as one attempt of each of its queries (status TIMEOUT / KILLED)."""
    from .. import oracle_bnb as bb
    f = qd / f"{infl['portion']}.npz"
    if f.exists():
        return
    idx = np.array(infl["idx"], np.int64)
    OUTk = np.zeros((len(idx), bb.NOUT))
    OUTk[:, 2] = code
    np.savez(qd / f"tmp_{infl['portion']}.npz", idx=idx, OUT=OUTk, attempt=np.int64(infl["attempt"]),
             seconds=np.float64(infl.get("timeout", 0.0)), maxl=np.int64(infl.get("maxl", 0)))
    os.replace(qd / f"tmp_{infl['portion']}.npz", f)


def status(cfg: dict) -> dict:
    rd = run_dir(cfg)
    out = {"run_id": run_id(cfg), "run_dir": str(rd), "plan": (rd / "plan.json").exists(),
           "budget": _j(rd / "budget.json"), "kills": _j(rd / "kills.json"), "oracles": {}}
    for o in cfg["oracles"]:
        d = rd / "oracles" / o
        s = _j(d / "status.json") or {"status": "NOT_STARTED"}
        prog = _j(d / "progress.json")
        out["oracles"][o] = {"status": s.get("status"), "phase": s.get("phase"), "progress": prog}
    out["status"] = _j(rd / "status.json")
    return out


def freeze_plan(cfg: dict) -> dict:
    """plan.json: config, code key, inputs (hashes) and budgets, written once before any production step."""
    rd = run_dir(cfg)
    f = rd / "plan.json"
    key = V.code_hash(MOD_OWN)
    if f.exists():
        p = json.loads(f.read_text())
        if p["code_key"] != key or p["config_sha256"] != C.sha(CONFIG):
            raise RuntimeError("code or config changed after the plan was frozen: a new run (config version) is "
                               "needed; the clock of this run is never reopened")
        return p
    import subprocess
    from .teacher import oracle_meta
    cfg2 = V.load_config()
    v2 = v2_dir(cfg)
    meta = {o: m for o, m in oracle_meta(cfg2).items() if o in cfg["oracles"]}
    ins = {}
    for o in cfg["oracles"]:
        vd = v2 / "B" / "variants" / cfg["inputs"]["baseline_variant"].format(oracle=o)
        res = json.loads((vd / "result.json").read_text())
        part = json.loads((v2 / "B" / "teacher" / f"partition_{o}.json").read_text())
        if res.get("key") != cfg["inputs"]["v2_pilot_key"] or res.get("status") != "COMPLETE":
            raise RuntimeError(f"{o}: baseline key / status")
        if part.get("key") != cfg["inputs"]["v2_teacher_key"] or not part.get("complete") or \
                part.get("terminal_semantics") != V.TERMINAL:
            raise RuntimeError(f"{o}: teacher partition key / completeness / terminal")
        if part["K_calibration"] != meta[o]["K_calibration"]:
            raise RuntimeError(f"{o}: K_calibration")
        ins[o] = {"baseline_dir": str(vd.relative_to(C.ROOT)).replace("\\", "/"),
                  "baseline_files_sha256": {h: C.sha(vd / "model" / fn) for h, fn in
                                            res["model_info"]["files"].items()},
                  "baseline_params": res["model_info"]["params"], "baseline_train_minutes": res["train_minutes"],
                  "baseline_pnl": res["summary"]["equity_final"] - res["summary"]["equity0"],
                  "teacher_targets_sha256": C.sha(v2 / "B" / "teacher" / f"targets_{o}.parquet"),
                  "teacher_rows_complete": part["rows_complete"], "G_star_log_reference": part["G_star_log"],
                  **meta[o]}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    except OSError:
        head = None
    try:
        cfg_path = str(CONFIG.resolve().relative_to(C.ROOT.resolve())).replace("\\", "/")
    except ValueError:
        cfg_path = "scratch config (technical test): " + CONFIG.name
    p = {"run_id": run_id(cfg), "config": cfg_path,
         "config_sha256": C.sha(CONFIG), "code_key": key, "code_modules": list(MOD_OWN), "git_head": head,
         "terminal_semantics": V.TERMINAL, "oracles": cfg["oracles"], "inputs": ins, "budget": cfg["budget"],
         "frozen_at": V.now(), "note": "frozen before any production step; samples are frozen per Oracle before "
                                       "any query (oracles/<o>/sample_plan.json)"}
    atomic_write_json(p, f)
    return p


def watch(proc, rd: Path, clk, cfg: dict, label: str = ""):
    """Watchdog of one worker process: every poll the RAM of the whole process tree, the cumulative clock, the
    timeout of the current query portion (measured from its first sighting here) and the deadline of the current
    non-query phase (spent seconds of the clock). The tree is killed at the first violated limit (while the worker
    runs, not after it returns). Returns (reason or None, returncode, peak tree RSS GB, last inflight)."""
    import psutil
    me = psutil.Process()
    peak = float(clk.d.get("peak_tree_rss_gb", 0.0))
    reason, last, seen, infl = None, time.monotonic(), {}, {}
    while proc.poll() is None:
        time.sleep(cfg["run"]["poll_seconds"])
        rss = V.tree_rss_gb(me)                        # this process + the worker tree
        peak = max(peak, rss)
        try:
            infl = _j(rd / "inflight.json") or {}
        except (OSError, ValueError):
            pass
        sp = clk.spent
        if infl.get("phase") == "queries":
            seen.setdefault((infl.get("oracle"), infl.get("portion")), time.monotonic())
        if clk.remaining() <= 0:
            reason = "wall_clock"
        elif rss > clk.ram_gb:
            reason = "ram"
        elif infl.get("phase") == "queries" and time.monotonic() - seen[(infl.get("oracle"), infl.get(
                "portion"))] > float(infl["timeout"]) + 1.0:
            reason = "portion_timeout"
        elif infl.get("phase") not in ("queries", "done") and infl.get("deadline_spent") is not None and                 sp > float(infl["deadline_spent"]) + 1.0:
            reason = "oracle_deadline"
        if reason:
            V.log(f"{label} watchdog: {reason} at spent {sp:.1f}s (inflight {infl.get('phase')} {infl.get('oracle')} "
                  f"portion {infl.get('portion')}): killing the worker tree")
            try:
                for c in psutil.Process(proc.pid).children(recursive=True):
                    c.kill()
            except psutil.Error:
                pass
            proc.kill()
            proc.wait()
            break
        if time.monotonic() - last >= 30.0:
            last = time.monotonic()
            clk.save(peak_tree_rss_gb=peak, status="RUNNING")
            V.log(f"{label}: spent {sp:.0f}s / {clk.limit:.0f}s, tree RSS {rss:.1f} GB (peak {peak:.1f})")
    clk.save(peak_tree_rss_gb=peak)
    return reason, proc.returncode, peak, infl


def supervise(cfg: dict, threads: int) -> dict:
    import subprocess
    rd = run_dir(cfg)
    b = cfg["budget"]
    freeze_plan(cfg)
    clk = V.Clock(rd / "budget.json", b["wall_seconds"], b["ram_gb_process_tree"], b["scope"])
    kills = _j(rd / "kills.json") or []
    if clk.d.get("status") in ("FINISHED", "PARTIAL_BUDGET_LIMIT", "WORKER_LAUNCH_LIMIT") or clk.remaining() <= 0:
        V.log(f"run finished or budget exhausted ({clk.d.get('status')}): not reopened")
        if clk.remaining() <= 0 and clk.d.get("status") != "FINISHED":
            clk.save(status="PARTIAL_BUDGET_LIMIT")
        return final_status(cfg)
    launches = int(clk.d.get("worker_launches", 0))
    env = dict(os.environ, PYTHONPATH=str(C.ROOT / "src"), PYTHONIOENCODING="utf-8", NUMBA_NUM_THREADS=str(threads),
               OMP_NUM_THREADS=str(threads), POLARS_MAX_THREADS=str(threads))
    logf = open(rd / "worker.log", "a", encoding="utf-8")
    clk.start()
    final = None
    while True:
        if clk.remaining() <= 0:
            final = "PARTIAL_BUDGET_LIMIT"
            break
        if launches >= cfg["run"]["max_worker_launches"]:
            final = "WORKER_LAUNCH_LIMIT"
            break
        launches += 1
        clk.save(worker_launches=launches, status="RUNNING")
        cmd = [sys.executable, "-u", "-m", "trilevel_v1.students.ownstates", "--worker", "--threads", str(threads),
               "--spent0", repr(clk.spent)]
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=str(C.ROOT))
        reason, rc, peak, infl = watch(proc, rd, clk, cfg, label="supervisor")
        if reason:
            kills.append({"reason": reason, "spent": clk.spent, "inflight": infl, "t": V.now(), "launch": launches})
            atomic_write_json(kills, rd / "kills.json")
            if infl.get("phase") == "queries" and infl.get("oracle"):
                # the stopped portion counts as one attempt of each of its queries (never re-run as a first try)
                record_killed_portion(rd / "oracles" / infl["oracle"] / "q", infl,
                                      A_TIMEOUT if reason == "portion_timeout" else A_KILLED)
        clk.save(peak_tree_rss_gb=peak)
        if reason in ("wall_clock",):
            final = "PARTIAL_BUDGET_LIMIT"
            break
        if reason:                       # portion timeout / Oracle deadline / RAM: the worker resumes and records
            continue
        if proc.returncode == 0:
            final = "DONE"
            break
        final = "WORKER_ERROR"
        kills.append({"reason": "worker_error", "returncode": proc.returncode, "spent": clk.spent, "t": V.now(),
                      "launch": launches})
        atomic_write_json(kills, rd / "kills.json")
        break
    logf.close()
    if final != "DONE":
        for o in cfg["oracles"]:
            s = _j(odir(cfg, o) / "status.json") or {}
            if not s.get("final"):
                _set_status(odir(cfg, o), status="PARTIAL_BUDGET_LIMIT" if final == "PARTIAL_BUDGET_LIMIT" else final,
                            final=True, note=f"run ended: {final}")
    st = final_status(cfg)
    clk.stop("FINISHED" if final == "DONE" else final, run_status=st.get("status"))
    return final_status(cfg)


def final_status(cfg: dict) -> dict:
    rd = run_dir(cfg)
    per = {}
    for o in cfg["oracles"]:
        s = _j(rd / "oracles" / o / "status.json") or {"status": "NOT_STARTED"}
        per[o] = s
    bud = _j(rd / "budget.json") or {}
    sts = [per[o].get("status") for o in cfg["oracles"]]
    overall = "COMPLETE" if all(s == "COMPLETE" for s in sts) else "PARTIAL" if any(
        s in ("COMPLETE", "PARTIAL_SAMPLE") for s in sts) else (sts[0] if len(set(sts)) == 1 else "MIXED")
    st = {"run_id": run_id(cfg), "status": overall, "oracles": {o: per[o].get("status") for o in cfg["oracles"]},
          "spent_seconds": bud.get("spent_seconds"), "peak_tree_rss_gb": bud.get("peak_tree_rss_gb"),
          "t": V.now()}
    atomic_write_json(st, rd / "status.json")
    return st


# ------------------------------------------------------------------------------------------------ worker
class Ctx:
    """Data shared by both Oracles inside one worker session."""

    def __init__(self, cfg: dict, threads: int):
        from ..market import load_frozen
        from . import pipeline as PL
        from .teacher import calibration_grid, eval_grid
        self.cfg, self.threads = cfg, threads
        self.cfg2 = V.load_config()
        self.cfg1 = C.load_config()
        self.plan1 = json.loads((V.v1_dir(self.cfg2) / "plan.json").read_text())
        self.sh = PL.Shared.get(self.cfg1)
        m_full = load_frozen()
        _, self.hz_c, self.g_c = calibration_grid(m_full)
        del m_full
        _, self.hz_e, self.g_e = eval_grid(self.cfg2)
        if self.g_c.n != self.sh.i0:
            raise RuntimeError("calibration grid rows != development rows")


class Timer:
    def __init__(self, f: Path):
        self.f = f
        self.d = _j(f) or {}

    def add(self, k: str, s: float):
        self.d[k] = self.d.get(k, 0.0) + float(s)
        atomic_write_json(self.d, self.f)


def _set_status(d: Path, **kw):
    s = _j(d / "status.json") or {}
    s.update(kw)
    s["t"] = V.now()
    atomic_write_json(s, d / "status.json")
    return s


def load_baseline(ctx: Ctx, o: str):
    from . import models as M
    vd = v2_dir(ctx.cfg) / "B" / "variants" / ctx.cfg["inputs"]["baseline_variant"].format(oracle=o)
    res = json.loads((vd / "result.json").read_text())
    files = res["model_info"]["files"]
    boosters = M.lgbm_load(vd / "model", files)
    return vd, res, boosters


def baseline_check(ctx: Ctx, o: str, po: dict, mm: dict, fl, vd: Path, res: dict) -> dict:
    """Replay of the saved baseline with the current code: same decisions and final equity as stored."""
    from ..replay import replay
    from . import policy as P
    sim = P.simulate(ctx.g_e, mm["Xev"], po["K_eval"], po["h_min"], fl, True)
    rep = replay(ctx.hz_e, sim["trades"], ctx.g_e.equity0, run_id=f"check_{o}", terminal=V.TERMINAL)
    dec = pl.read_parquet(vd / "decisions.parquet", columns=["action"])["action"].to_numpy()
    ef, ef0 = float(rep.summary["equity_final"]), float(res["summary"]["equity_final"])
    out = {"equity_final_now": ef, "equity_final_stored": ef0, "rel": abs(ef / ef0 - 1),
           "actions_equal": bool(np.array_equal(dec, sim["log"]["action"])), "openings": sim["openings"]}
    out["ok"] = out["rel"] <= 1e-12 and out["actions_equal"]
    return out


def teacher_rows(ctx: Ctx, o: str, res: dict) -> dict:
    from . import pilot as PI
    from .teacher import tdir
    tg = PI.load_teacher(o, tdir(ctx.cfg2))
    if tg["n"] != ctx.sh.i0:
        raise RuntimeError("teacher rows != development rows")
    tr = PI.train_rows(tg, ctx.sh.warm, ctx.sh.i0, True)
    if len(tr["rows"]) != res["train_minutes"]:
        raise RuntimeError("teacher training rows != the baseline's")
    return tr


def run_oracle(ctx: Ctx, o: str, i: int, clock: WClock) -> dict:
    from .. import oracle_action_targets as oat
    from .. import oracle_bnb as bb
    from .. import oracle_relaxed as orx
    from ..replay import replay
    from . import models as M
    from . import pilot as PI
    from .revalue import check_trades
    from .teacher import CAL_DATA_HASH, oracle_meta
    cfg, rd = ctx.cfg, run_dir(ctx.cfg)
    d = odir(cfg, o)
    tm = Timer(d / "timing.json")
    s = _j(d / "status.json") or {}
    if s.get("final"):
        return s
    deadline = oracle_deadline(cfg, i)
    reserve = float(cfg["budget"]["reserve_seconds_per_oracle"])
    qc = cfg["queries"]
    meta = oracle_meta(ctx.cfg2)[o]
    K, h_min, h_eff = meta["K_calibration"], meta["h_min"], meta["h_eff"]
    po = dict(ctx.plan1["oracles"][o], K_eval=meta["K_eval"], h_min=h_min)
    warm, i0 = ctx.sh.warm, ctx.sh.i0
    g, hz = ctx.g_c, ctx.hz_c

    def inflight(phase, dl=None, **kw):
        _write_inflight(rd, phase=phase, oracle=o, deadline_spent=deadline if dl is None else dl, **kw)

    # a kill of the previous session inside a non-query phase of this Oracle at its deadline -> final partial
    kills = _j(rd / "kills.json") or []
    if kills and kills[-1].get("reason") in ("oracle_deadline", "ram") and \
            (kills[-1].get("inflight") or {}).get("oracle") == o and \
            (kills[-1].get("inflight") or {}).get("phase") != "queries" and not s.get("killed_handled"):
        k = kills[-1]
        st_ = "PARTIAL_BUDGET_LIMIT" if k["reason"] == "oracle_deadline" else "RAM_LIMIT"
        V.log(f"{o}: previous session killed in phase {k['inflight'].get('phase')} ({k['reason']}) -> {st_}")
        return _set_status(d, status=st_, final=True, killed_handled=True, kill=k)
    if clock.spent() >= deadline - 2.0:
        return _set_status(d, status="PARTIAL_BUDGET_LIMIT", final=True, note="Oracle window exhausted")
    inflight("prepare")
    t0 = time.perf_counter()
    _set_status(d, status="RUNNING", phase="prepare", deadline_spent=deadline)
    mm = PI.market_matrices(o, ctx.cfg1, ctx.plan1, ctx.sh)
    if mm["Xdev"].shape[0] != g.n:
        raise RuntimeError("development features rows != calibration grid")
    vd, res, boosters = load_baseline(ctx, o)
    p = len(mm["names"]) + 4
    fl = M.compile_trees(boosters, p)
    tm.add("load_inputs", time.perf_counter() - t0)

    # 1. baseline check (holdout replay with the current code)
    fbc = d / "baseline_check.json"
    if not fbc.exists():
        t1 = time.perf_counter()
        bc = baseline_check(ctx, o, po, mm, fl, vd, res)
        bc["seconds"] = time.perf_counter() - t1
        atomic_write_json(bc, fbc)
        tm.add("baseline_check", bc["seconds"])
        V.log(f"{o}: baseline check {bc}")
    bc = _j(fbc)
    if not bc["ok"]:
        return _set_status(d, status="CHECK_FAILED", final=True, note="saved baseline does not replay as stored")

    # 2. rollout on calibration + own states (computed once and saved; a resume reloads the saved trades / log)
    t1 = time.perf_counter()
    inflight("rollout")
    from ..oracle_solver import TRADE_DTYPE
    fro, frt, frl = d / "rollout.json", d / "rollout_trades.parquet", d / "rollout_log.parquet"
    if fro.exists() and frt.exists() and frl.exists():
        roj = _j(fro)
        tdf = pl.read_parquet(frt)
        trs = np.zeros(tdf.height, dtype=TRADE_DTYPE)
        trs["entry"], trs["exit"] = tdf["entry_idx"].to_numpy(), tdf["exit_idx"].to_numpy()
        trs["side"], trs["terminal"] = tdf["side"].to_numpy(), tdf["terminal"].to_numpy()
        if hashlib.sha256(trs.tobytes()).hexdigest()[:16] != roj["trades_sha"]:
            raise RuntimeError("saved rollout trades hash")
        ldf = pl.read_parquet(frl)
        lg = {"hold_left": ldf["hold_left"].to_numpy(), "budget_rate": ldf["budget_rate"].to_numpy(),
              "action": ldf["action"].to_numpy()}
        st = oat.reference_states(g, trs)
        reasons, c_after = oat.legality(g, st, K, h_eff)
        ro = {"trades": trs}
    else:
        ro = rollout(g, mm["Xdev"], K, h_min, fl, warm)
        os_ = own_states(g, ro, K, h_eff, warm)
        rep = replay(hz, ro["trades"], g.equity0, run_id=f"rollout_{o}", terminal=V.TERMINAL)
        rel = abs(rep.summary["equity_final"] / ro["cash_final_solver"] - 1)
        th = hashlib.sha256(ro["trades"].tobytes()).hexdigest()[:16]
        roj = {"oracle": o, "K_calibration": K, "h_eff": h_eff, "warmup_rows": warm, "trades_sha": th,
               "openings": ro["openings"], "n_trades": int(len(ro["trades"])),
               "closes_real": int((~ro["trades"]["terminal"]).sum()),
               "open_at_end": bool(len(ro["trades"]) and ro["trades"]["terminal"][-1]),
               "choices": {k: int((ro["log"]["choice"] == c).sum()) for c, k in enumerate(
                   ("keep_no_legal", "keep_not_positive", "action", "keep_fill_not_executable", "boundary"))},
               "in_sample_equity_final": float(rep.summary["equity_final"]), "booking_vs_kernel_rel": rel,
               "constraints_ok": check_trades(ro["trades"], K, h_eff), "state_check": os_["check"],
               "minutes_long": int((os_["st"]["side"] > 0).sum()),
               "minutes_short": int((os_["st"]["side"] < 0).sum()), "seconds": time.perf_counter() - t1,
               "note": "in-sample account of the baseline on its own training period (diagnostic, not an "
                       "evaluation)"}
        roj["ok"] = bool(os_["check"]["ok"] and rel <= 1e-9 and roj["constraints_ok"])
        lg = ro["log"]
        atomic_write_parquet(pl.DataFrame({"entry_idx": ro["trades"]["entry"], "exit_idx": ro["trades"]["exit"],
                                           "side": ro["trades"]["side"], "terminal": ro["trades"]["terminal"]}), frt)
        atomic_write_parquet(pl.DataFrame({"t": np.arange(g.n, dtype=np.int32), "side_before": lg["side_before"],
                                           "used_before": lg["used_before"], "hold_left": lg["hold_left"],
                                           "budget_rate": lg["budget_rate"], "action": lg["action"],
                                           "choice": lg["choice"]}), frl)
        atomic_write_parquet(rep.ledger, d / "rollout_ledger.parquet")
        atomic_write_json(roj, fro)
        st, reasons, c_after = os_["st"], os_["reasons"], os_["c_after"]
        V.log(f"{o}: rollout {roj['openings']} openings, {roj['closes_real']} real closes, in-sample equity "
              f"{roj['in_sample_equity_final']:.2f}, checks {roj['ok']} ({roj['seconds']:.1f}s)")
    if not roj["ok"]:
        return _set_status(d, status="CHECK_FAILED", final=True, note="rollout / own-state checks", rollout=roj)
    tm.add("rollout", time.perf_counter() - t1)

    # 3. frozen sample plan and query plan (before any query)
    fsp, fqp = d / "sample_plan.parquet", d / "query_plan.parquet"
    scope = {"data_hash": CAL_DATA_HASH, "terminal": V.TERMINAL, "oracle": o, "f": meta["f"], "h_eff": h_eff,
             "K": K, "margin": qc["search_margin_rel"], "tol_tail": qc["tail_slack_rel"], "tol": qc["q_log_exact"],
             "code": V.code_hash(MOD_QUERY)}
    if not (fsp.exists() and fqp.exists()):
        t1 = time.perf_counter()
        cand = candidates(reasons, warm, g.L)
        side_c = st["side"][cand].astype(np.int64)
        age_c = np.where(side_c != 0, (cand + 1) - st["entry"][cand], 0)
        spl = sample_plan(cand, side_c, age_c, cfg["sample"], oracle_seed(o))
        rows = cand[spl["pos"]]
        if len(rows) and (rows.min() < warm or rows.max() >= i0):
            raise RuntimeError("sampled state in the warm-up or at / after 2026-08-01")
        n_rows = g.n
        rem = np.maximum((n_rows - rows) / 1440.0, 1.0 / 1440.0)
        sp = pl.DataFrame({
            "order": np.arange(len(rows), dtype=np.int32), "row": rows.astype(np.int32),
            "group": [GROUPS[x] for x in spl["group"]], "stratum": spl["strata"].astype(np.int16),
            "minute_start": pl.Series(hz.m.t_ns[rows], dtype=pl.Int64).cast(pl.Datetime("ns", "UTC")),
            "state_side": st["side"][rows].astype(np.int8), "state_q": st["q"][rows],
            "state_entry_idx": st["entry"][rows].astype(np.int32), "state_cash": st["cash"][rows],
            "state_used": st["used"][rows].astype(np.int32), "state_left": (K - st["used"][rows]).astype(np.int32),
            "state_age_min": np.where(st["side"][rows] != 0, rows + 1 - st["entry"][rows], 0).astype(np.int32),
            "ctx_hold_left_min": lg["hold_left"][rows].astype(np.float64),
            "ctx_budget_rate": lg["budget_rate"][rows], "budget_rate_check": (K - st["used"][rows]) / rem,
            "student_action": lg["action"][rows].astype(np.int8),
            **{f"{a}_reason": reasons[rows, j] for j, a in enumerate(ACTS)}})
        if not np.array_equal(sp["ctx_budget_rate"].to_numpy(), sp["budget_rate_check"].to_numpy()):
            raise RuntimeError("budget-rate context of the log != state")
        Q = state_queries(g, st, c_after, reasons, K, rows)
        Q["n_max_openings"] = max_openings(Q["kind"], Q["j0"], Q["t0"], g.L, h_eff)
        Q["engine"] = (Q["r0"] >= Q["n_max_openings"]).astype(np.int8)    # 1: budget cannot bind -> unlimited
        keys = query_keys(Q, scope)
        first = {}
        dup = np.full(len(keys), -1, np.int64)
        for qi, kk in enumerate(keys):
            if kk in first:
                dup[qi] = first[kk]
            else:
                first[kk] = qi
        qp = pl.DataFrame({"qi": np.arange(len(keys), dtype=np.int64), **{k: v for k, v in Q.items()},
                           "key": keys, "dup_of": dup})
        atomic_write_parquet(sp, fsp)
        atomic_write_parquet(qp, fqp)
        atomic_write_json({"oracle": o, "seed": oracle_seed(o), "candidates": int(len(cand)),
                           "states_planned": int(len(rows)), "queries_planned": int(len(keys)),
                           "queries_unique": int(len(first)), "duplicates_in_plan": int((dup >= 0).sum()),
                           "queries_unlimited_equivalent": int(Q["engine"].sum()),
                           "groups": {gname: int((sp["group"] == gname).sum()) for gname in GROUPS},
                           "edges": spl["edges"], "first_cost_batch_states": cfg["sample"]["first_cost_batch_states"],
                           "scope": scope, "frozen_at": V.now(),
                           "rule": "frozen before any teacher answer; see config sample"}, d / "sample_plan.json")
        tm.add("sampling", time.perf_counter() - t1)
        V.log(f"{o}: sample plan {len(rows)} states, {len(keys)} queries ({len(first)} unique)")
    sp = pl.read_parquet(fsp)
    qp = pl.read_parquet(fqp)
    spj = _j(d / "sample_plan.json")
    if spj["scope"] != scope:
        raise RuntimeError("query scope changed after the plan was frozen")
    rows = sp["row"].to_numpy().astype(np.int64)
    Q = {k: qp[k].to_numpy() for k in ("state", "row", "action", "kind", "s0", "j0", "q0", "cb0", "r0", "t0",
                                       "n_max_openings", "engine")}
    dup = qp["dup_of"].to_numpy()
    nq = len(dup)
    # the state of the plan is still the Student's state of this rollout
    if not (np.array_equal(sp["state_cash"].to_numpy(), st["cash"][rows]) and
            np.array_equal(sp["state_side"].to_numpy(), st["side"][rows].astype(np.int8))):
        raise RuntimeError("frozen sample states != rollout states")

    # 4. queries (portions, checkpoints, watchdog)
    qd = d / "q"
    qd.mkdir(exist_ok=True)
    fend = d / "queries_end.json"
    inflight("between")

    def load_attempts():
        last = np.zeros((nq, bb.NOUT))
        last[:, 2] = -1
        natt = np.zeros(nq, np.int64)
        first_status = np.full(nq, np.nan)
        files = sorted(qd.glob("p*.npz"))
        for f in files:
            z = np.load(f)
            ix = z["idx"]
            last[ix] = z["OUT"]
            natt[ix] += 1
            fs = np.isnan(first_status[ix])
            first_status[ix[fs]] = z["OUT"][fs, 2]
        return last, natt, first_status, len(files)

    def total_attempts_all() -> int:
        tot = 0
        for oo in cfg["oracles"]:
            for f in (rd / "oracles" / oo / "q").glob("p*.npz") if (rd / "oracles" / oo / "q").exists() else []:
                tot += len(np.load(f)["idx"])
        return tot

    if not fend.exists():
        t1 = time.perf_counter()
        inflight("relaxed_bounds")
        sc = qc["band"][o]
        rS = oat._r_ref(g.n, ro["trades"], K)
        rg = orx.rgrid(g, h_eff)
        need_k = bool(((Q["engine"] == 0) & (dup < 0)).any())
        need_u = bool(((Q["engine"] == 1) & (dup < 0)).any())
        band = orx.solve_relaxed(rg, K, rS, B=int(sc["band_down"]), Bu=int(sc["band_up"]),
                                 margin=int(qc["band_margin_minutes"]), threads=ctx.threads) if need_k else None
        band_u = orx.solve_relaxed(rg, None, threads=ctx.threads) if need_u else None
        bands = {0: band, 1: band_u}
        t_band = time.perf_counter() - t1
        tm.add("relaxed_bounds", t_band)
        nb = sum(b_.nbytes() for b_ in bands.values() if b_ is not None)
        V.log(f"{o}: relaxed bounds {t_band:.1f}s (K band {need_k}, unlimited {need_u}), {nb / 1e9:.2f} GB, "
              f"RSS {rss_gb():.1f} GB")
        bandinfo = _j(d / "band.json") or {"sessions": []}
        bandinfo["sessions"].append({"seconds": t_band, "bytes": nb, "k_band": need_k, "unlimited_band": need_u,
                                     "band_down": sc["band_down"],
                                     "band_up": sc["band_up"], "center": "student_remaining_budget",
                                     "rS_first": int(rS[0]), "rS_last": int(rS[-1]), "rss_gb": rss_gb(), "t": V.now()})
        atomic_write_json(bandinfo, d / "band.json")
        safety = 3.0
        maxq = int(qc["portion_max_queries"])
        tmax = float(qc["portion_timeout_seconds"])
        cap = int(cfg["budget"]["max_action_attempts_total"])
        stop = None
        n_first = int(cfg["sample"]["first_cost_batch_states"])
        for attempt in (0, 1):
            last, natt, fst, nfiles = load_attempts()
            if attempt == 0:
                todo = [qi for qi in range(nq) if dup[qi] < 0 and natt[qi] == 0]
            else:
                retry_ok = np.isin(last[:, 2], (bb.OVERFLOW_LIVE, bb.OVERFLOW_FLAT, bb.OVERFLOW_EVENTS, A_TIMEOUT,
                                                A_KILLED))
                todo = [qi for qi in range(nq) if dup[qi] < 0 and natt[qi] == 1 and retry_ok[qi]]
            ptr = 0
            while ptr < len(todo):
                window = deadline - reserve - clock.spent() - safety
                if window < 5.0:
                    stop = "oracle_window_reserve"
                    break
                done_all = total_attempts_all()
                if done_all >= cap:
                    stop = "attempt_cap"
                    break
                if attempt == 1:
                    kl = _j(rd / "kills.json") or []
                    n_to = sum(1 for k_ in kl if k_.get("reason") == "portion_timeout" and
                               (k_.get("inflight") or {}).get("oracle") == o and
                               (k_.get("inflight") or {}).get("attempt") == 1)
                    if n_to >= int(qc["max_retry_portion_timeouts_per_oracle"]):
                        stop = "retry_timeout_cap"
                        break
                if attempt == 0:
                    size = maxq
                    maxl = int(qc["max_live_positions"])
                else:
                    q0s = last[todo[ptr], 2]
                    size = int(qc["retry_portion_queries"])
                    maxl = int(qc["retry_max_live_positions"]) if q0s not in (A_TIMEOUT, A_KILLED) else \
                        int(qc["max_live_positions"])
                size = min(size, cap - done_all)
                eng = int(Q["engine"][todo[ptr]])
                take = []
                for qi in todo[ptr:ptr + size]:
                    if int(Q["engine"][qi]) != eng:
                        break
                    take.append(qi)
                idx = np.array(take, np.int64)
                to = min(tmax, window)
                name = f"p{nfiles:05d}"
                inflight("queries", dl=clock.spent() + to, portion=name, idx=idx.tolist(), attempt=attempt,
                         timeout=to, maxl=maxl, engine=eng)
                tq = time.perf_counter()
                sub = {k: Q[k][idx] for k in ("kind", "s0", "j0", "q0", "cb0", "r0", "t0")}
                if eng == 1:
                    sub["r0"] = np.zeros(len(idx), np.int64)          # unlimited search: no budget layer
                OUT = bb.run_queries(rg, bands[eng], sub, margin=qc["search_margin_rel"],
                                     tol_tail=qc["tail_slack_rel"], maxl=maxl)
                secs = time.perf_counter() - tq
                np.savez(qd / f"tmp_{name}.npz", idx=idx, OUT=OUT, attempt=np.int64(attempt), seconds=np.float64(secs),
                         maxl=np.int64(maxl), engine=np.int64(eng))
                os.replace(qd / f"tmp_{name}.npz", qd / f"{name}.npz")
                inflight("between")
                tm.add("queries" if attempt == 0 else "retries", secs)
                nfiles += 1
                ptr += len(idx)
                natt[idx] += 1
                done_q = int(((natt > 0) & (dup < 0)).sum())
                st_counts = {bb.STATUS_NAMES.get(int(k_), str(k_)): int((OUT[:, 2] == k_).sum())
                             for k_ in np.unique(OUT[:, 2])}
                prog = {"oracle": o, "attempt_pass": attempt, "engine": eng, "portions": nfiles, "queries_unique_done": done_q,
                        "queries_unique": int((dup < 0).sum()), "last_portion_seconds": secs,
                        "last_portion_status": st_counts, "spent": clock.spent(), "deadline": deadline,
                        "attempts_total_run": total_attempts_all(), "t": V.now()}
                atomic_write_json(prog, d / "progress.json")
                V.log(f"{o}: pass {attempt} portion {name}: {len(idx)} q {secs:.2f}s {st_counts} | "
                      f"{done_q}/{prog['queries_unique']} | spent {clock.spent():.0f}/{deadline:.0f}s")
                if attempt == 0 and not (d / "cost_sample.json").exists():
                    cs_q = np.flatnonzero(Q["state"] < n_first)
                    if natt[cs_q[dup[cs_q] < 0]].min() > 0:
                        l2, _, _, _ = load_attempts()
                        cs_files = sorted(qd.glob("p*.npz"))
                        atomic_write_json({"states": n_first, "queries": int(len(cs_q)),
                                           "query_seconds": float(sum(float(np.load(f)["seconds"]) for f in cs_files)),
                                           "relaxed_bounds_seconds": t_band,
                                           "status": {bb.STATUS_NAMES.get(int(k_), str(k_)): int((l2[cs_q, 2] == k_).sum())
                                                      for k_ in np.unique(l2[cs_q, 2])},
                                           "groups": sp["group"][:n_first].value_counts().to_dicts(),
                                           "rows": rows[:n_first].tolist(), "t": V.now()}, d / "cost_sample.json")
            if stop:
                break
        last, natt, fst, nfiles = load_attempts()
        unattempted = int(((natt == 0) & (dup < 0)).sum())
        atomic_write_json({"oracle": o, "stop": stop or "plan_exhausted", "portions": nfiles,
                           "unattempted_unique_queries": unattempted, "spent": clock.spent(), "t": V.now()}, fend)
        del band, band_u, bands, rg
        import gc
        gc.collect()
    qend = _j(fend)

    # 5. own-state targets, refit, holdout replay (inside the reserve)
    inflight("refit")
    t1 = time.perf_counter()
    last, natt, fst, nfiles = load_attempts()
    for qi in np.flatnonzero(dup >= 0):                 # exact duplicates of the plan: the cached result
        last[qi] = last[dup[qi]]
    E0 = g.equity0
    ql, w, qs = query_status(last, qc["q_log_exact"], E0)
    rs_rows = np.column_stack([sp[f"{a}_reason"].to_numpy() for a in ACTS])
    A = assemble(len(rows), rs_rows, Q, ql, qs)
    ap = pl.DataFrame({"qi": np.arange(nq), "state": Q["state"], "row": Q["row"], "action": Q["action"],
                       "q_lo": last[:, 0], "q_hi": last[:, 1], "bnb_status": last[:, 2], "attempts": natt,
                       "first_status": fst, "cache_of": dup, "q_log": ql, "width_log": w, "qstat": qs,
                       "minutes": last[:, 3], "max_live": last[:, 4], "out_of_band": last[:, 5],
                       "engine": Q["engine"], "n_max_openings": Q["n_max_openings"], "r0": Q["r0"]})
    atomic_write_parquet(ap, d / "own_queries.parquet")
    ot = sp.with_columns(*[pl.Series(f"{a}_q_log", A["qlog"][:, j]).fill_nan(None) for j, a in enumerate(ACTS)],
                         *[pl.Series(f"{a}_qstat", A["qstat"][:, j]) for j, a in enumerate(ACTS)],
                         *[pl.Series(f"{a}_target", A["target"][:, j]).fill_nan(None) for j, a in enumerate(ACTS)],
                         pl.Series("complete", A["complete"]), pl.Series("k", A["k"]))
    atomic_write_parquet(ot, d / "own_targets.parquet")
    comp = A["complete"]
    qcounts = {QNAMES[c]: int((qs[dup < 0] == c).sum()) for c in QNAMES if (qs[dup < 0] == c).any()}
    summary_q = {"states_planned": int(len(rows)), "states_complete": int(comp.sum()),
                 "states_incomplete": int((~comp).sum()), "queries_planned": int(nq),
                 "queries_unique": int((dup < 0).sum()), "cache_hits_in_plan": int((dup >= 0).sum()),
                 "attempts": int(natt.sum()), "retried": int((natt > 1).sum()), "query_status_unique": qcounts,
                 "first_attempt_status": {bb.STATUS_NAMES.get(int(k_), str(int(k_))): int((fst == k_).sum())
                                          for k_ in np.unique(fst[np.isfinite(fst)])},
                 "out_of_band_queries": int((last[dup < 0, 5] > 0).sum()), "queries_end": qend,
                 "queries_unlimited_equivalent": int((Q["engine"][dup < 0] == 1).sum()),
                 "complete_states_unlimited_only": int(sum(1 for si in np.flatnonzero(comp) if
                                                           (Q["engine"][Q["state"] == si] == 1).all())),
                 "complete_by_group": {gname: int(comp[sp["group"].to_numpy() == gname].sum()) for gname in GROUPS}}
    tm.add("assemble", time.perf_counter() - t1)
    V.log(f"{o}: own states complete {summary_q['states_complete']}/{summary_q['states_planned']} {qcounts}")
    full_sample = summary_q["states_complete"] == summary_q["states_planned"]

    tr = teacher_rows(ctx, o, res)
    N_H = len(tr["rows"])
    S_idx = np.flatnonzero(comp)
    if clock.spent() > deadline - 5.0:
        return _set_status(d, status="PARTIAL_BUDGET_LIMIT", final=True, phase="refit", own=summary_q,
                           note="no time left for the refit inside the Oracle window")
    mw = mixture_weights(tr["k"].astype(np.int64), A["k"][S_idx].astype(np.int64))
    if mw["status"] == "NO_COMPLETE_OWN_STATES":
        return _set_status(d, status="NO_COMPLETE_OWN_STATES", final=True, own=summary_q, N_H=N_H, N_S=0)
    t1 = time.perf_counter()
    names = mm["names"] + tr["ctx_names"]
    rS_ = rows[S_idx]
    ctxS = np.column_stack([(st["side"][rS_] > 0).astype(float), (st["side"][rS_] < 0).astype(float),
                            lg["hold_left"][rS_].astype(float), lg["budget_rate"][rS_]])
    X = np.ascontiguousarray(np.vstack([np.column_stack([mm["Xdev"][tr["rows"]], tr["ctx"]]),
                                        np.column_stack([mm["Xdev"][rS_], ctxS])]))
    Y = np.vstack([tr["Y3"], A["target"][S_idx][:, 1:]])
    W = np.r_[mw["W_H"], mw["W_S"]]
    src = np.r_[np.zeros(N_H, np.int8), np.ones(len(S_idx), np.int8)]
    params = dict(res["model_info"]["params"])
    if params != M.lgbm_params(ctx.cfg1, "lgbm15", ctx.threads):
        raise RuntimeError("baseline params != lgbm15 of the v1 config with the run threads")
    wsum = {}
    for h_ in range(3):
        m_ = np.isfinite(Y[:, h_])
        wsum[M.HEAD_NAMES[h_]] = {"teacher_rows": int((m_ & (src == 0)).sum()), "own_rows": int((m_ & (src == 1)).sum()),
                                  "teacher_weight": float(W[m_ & (src == 0)].sum()),
                                  "own_weight": float(W[m_ & (src == 1)].sum())}
    wtot = {"teacher": float(sum(v["teacher_weight"] for v in wsum.values())),
            "own": float(sum(v["own_weight"] for v in wsum.values()))}
    # the fit path reproduces the saved baseline from H alone with its weights 1 / k (same code, data, params)
    fbr = d / "baseline_refit_check.json"
    if not fbr.exists():
        t2 = time.perf_counter()
        bH, _ = M.lgbm_fit(X[:N_H], tr["Y3"], tr["W"], params, names)
        heads = {}
        for h_, b_ in bH.items():
            ref_txt = (vd / "model" / res["model_info"]["files"][M.HEAD_NAMES[h_]]).read_text()
            new_txt = b_.model_to_string()
            ref_txt, new_txt = ref_txt.replace("\r\n", "\n"), new_txt.replace("\r\n", "\n")
            sep = "\nparameters:\n"
            heads[M.HEAD_NAMES[h_]] = {"text_equal": new_txt == ref_txt,
                                       "trees_equal": new_txt.split(sep)[0] == ref_txt.split(sep)[0]}
        brc = {"heads": heads, "ok": len(heads) == len(res["model_info"]["files"]) and
               all(v["trees_equal"] for v in heads.values()), "seconds": time.perf_counter() - t2}
        atomic_write_json(brc, fbr)
        tm.add("baseline_refit_check", brc["seconds"])
        del bH
        V.log(f"{o}: baseline refit reproduction {brc}")
    brc = _j(fbr)
    if not brc["ok"]:
        return _set_status(d, status="CHECK_FAILED", final=True, note="refit path does not reproduce the baseline",
                           own=summary_q)
    vid = f"{o}__BASEPLUS__l2_own_states"
    vdn = d / "model_l2_own_states"
    vdn.mkdir(exist_ok=True)
    inflight("refit")
    boost_new, info = M.lgbm_fit(X, Y, W, params, names)
    files = M.lgbm_save(boost_new, vdn / "model")
    loaded = M.lgbm_load(vdn / "model", files)
    fl_new = M.compile_trees(loaded, X.shape[1])
    fit_s = time.perf_counter() - t1
    tm.add("refit", fit_s)
    del X
    # 6. holdout replay of the frozen model with its own account
    t1 = time.perf_counter()
    inflight("holdout_replay")
    from . import policy as P
    sim = P.simulate(ctx.g_e, mm["Xev"], po["K_eval"], po["h_min"], fl_new, True)
    lgv = sim["log"]
    decr = np.flatnonzero(np.isfinite(lgv["pred"]).any(axis=1))
    pc = {"rows": int(len(decr)), "ok": True}
    if len(decr):
        Xd = np.column_stack([mm["Xev"][decr], PI._ctx_dec(lgv, decr, True)])
        lib = np.column_stack([loaded[h_].predict(Xd, num_threads=ctx.threads) if h_ in loaded else
                               np.full(len(decr), np.nan) for h_ in range(3)])
        mem = np.column_stack([boost_new[h_].predict(Xd, num_threads=ctx.threads) if h_ in boost_new else
                               np.full(len(decr), np.nan) for h_ in range(3)])
        used = lgv["pred"][decr]
        msk = np.isfinite(used)
        pc["max_abs_kernel_vs_library"] = float(np.max(np.abs(used[msk] - lib[msk]))) if msk.any() else 0.0
        pc["max_abs_saved_vs_memory"] = float(np.nanmax(np.abs(lib - mem)))
        pc["ok"] = pc["max_abs_kernel_vs_library"] <= 1e-12 and pc["max_abs_saved_vs_memory"] <= 1e-12
    extra = {"model": "L2_own_states: LightGBM-15 regression L2 (baseline settings) on teacher + own-state targets, "
                      "50 / 50 source weights", "model_info": dict(info, params=params, files=files, fit_seconds=fit_s),
             "train": {"N_H": N_H, "N_S": int(len(S_idx)), "weights_by_head": wsum, "weights_total": wtot,
                       "weight_total_expected": float(N_H), "share_own": wtot["own"] / (wtot["own"] + wtot["teacher"]),
                       "teacher_k_sum": int(tr["k"].sum()), "own_k_hist": {str(v): int((A["k"][S_idx] == v).sum())
                                                                            for v in (1, 2, 3)}},
             "prediction_check": pc, "own_states": summary_q, "baseline_check": bc, "baseline_refit_check": brc,
             "key": V.code_hash(MOD_OWN)}
    rr = PI._replay_result(vid, "l2_own_states", o, po, ctx.g_e, ctx.hz_e, sim, mm["Xev"], True, extra, vdn)
    rr["seconds_replay"] = time.perf_counter() - t1
    atomic_write_json(rr, vdn / "result.json")
    tm.add("holdout_replay", rr["seconds_replay"])
    status_ = ("COMPLETE" if full_sample else "PARTIAL_SAMPLE") if rr["status"] == "COMPLETE" else "CHECK_FAILED"
    pnl_new = rr["summary"]["equity_final"] - rr["summary"]["equity0"]
    pnl_old = res["summary"]["equity_final"] - res["summary"]["equity0"]
    V.log(f"{o}: {status_} N_S={len(S_idx)} PnL baseline {pnl_old:+.2f} -> own states {pnl_new:+.2f}")
    return _set_status(d, status=status_, final=True, phase="done", own=summary_q, N_H=N_H, N_S=int(len(S_idx)),
                       pnl_baseline=pnl_old, pnl_own_states=pnl_new, replay_status=rr["status"], rss_gb=rss_gb())


def worker(threads: int, spent0: float) -> int:
    import numba
    from ..featgen.campaign4 import high_qos
    high_qos()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    cfg = load_config()
    freeze_plan(cfg)                                   # verifies code / config against the frozen plan
    clock = WClock(spent0, cfg["budget"]["wall_seconds"])
    rd = run_dir(cfg)
    todo = [o for o in cfg["oracles"] if not (_j(odir(cfg, o) / "status.json") or {}).get("final")]
    if not todo:
        return 0
    t0 = time.perf_counter()
    _write_inflight(rd, phase="load_shared", oracle=todo[0],
                    deadline_spent=oracle_deadline(cfg, cfg["oracles"].index(todo[0])))
    ctx = Ctx(cfg, threads)
    tl = Timer(rd / "timing_shared.json")
    tl.add("load_shared", time.perf_counter() - t0)
    V.log(f"worker: shared data loaded in {time.perf_counter() - t0:.1f}s (spent {clock.spent():.0f}s), "
          f"RSS {rss_gb():.1f} GB")
    for i, o in enumerate(cfg["oracles"]):
        if o not in todo:
            continue
        try:
            s = run_oracle(ctx, o, i, clock)
        except Exception as e:  # noqa: BLE001 - a status, never a zero; the other Oracle still runs
            import traceback
            V.log(f"{o}: ERROR {e!r}")
            s = _set_status(odir(cfg, o), status="ERROR", final=True, error=repr(e), tb=traceback.format_exc()[-3000:])
        V.log(f"{o}: {s.get('status')}")
    _write_inflight(rd, phase="done", oracle=None, deadline_spent=None)
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="L2 own-states pilot (no arguments: status)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--spent0", type=float, default=0.0)
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.worker:
        return worker(a.threads, a.spent0)
    if a.run:
        from ..featgen.campaign4 import high_qos
        high_qos()
        st = supervise(cfg, a.threads)
        V.log(f"run status: {json.dumps(st, default=str)}")
        from .report_own import build
        build(cfg)
        return 0
    if a.report:
        from .report_own import build
        print(build(cfg))
        return 0
    print(json.dumps(status(cfg), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
