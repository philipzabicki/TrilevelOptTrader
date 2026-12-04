"""Exit / stop / exposure diagnostics of the DeltaE policies in the condition-B evaluation (protocol
reports/rl_b_exit_diag_v1/protocol.md, written before any PnL was computed). Development only; no training.

    python -m trilevel_v1.rl.exit_diag plan                 # freeze the protocol hash
    python -m trilevel_v1.rl.exit_diag run [--only feb_s37] # paired replays of open positions
    python -m trilevel_v1.rl.exit_diag tighten [--only ...] # full condition-B evaluation with SL tighten-only
    python -m trilevel_v1.rl.exit_diag report

Branch pass per segment: slot 0 replays the recorded actor actions of b_eval_diag_v1 (checked bit for bit). At a
branch point (state before the actor's decision at position age 30 / 120 / 360 min) slot 0 is copied
(hlsim.HlEnv.copy_env) into the branches A CLOSE, B FIXED, B' (twin of B, isolation check), C ACTOR SL/TP,
D TIGHTEN ONLY (engine switch sl_tighten_only), and for exposure > 5x the E REDUCE candidates. Values after 60 and
240 decision steps (branch step included); a hypothetical close of the rest is the engine's Close in a scratch copy
in the following step.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import b_diag as BD
from . import data as rldata
from . import handmade_reward as HR
from . import hpo_data as HD
from . import hpo_run as R
from . import meta_reward_v2 as MR

OUT = rldata.RL_ROOT / "runs" / "b_exit_diag_v1"
SRC = BD.OUT
REPORT = Path("reports/rl_b_exit_diag_v1")
PROTOCOL = REPORT / "protocol.md"
SZ = MR.SZ_SCALE
AGES = (30, 120, 360)
HORIZONS = (60, 240)
EXPO_CAP = 5.0
NOOP, CLOSE = 0, 1
LONGS, SHORTS = (2, 3, 4, 5), (6, 7, 8, 9)
SPECIAL = ("feb", 37, "2026-02-06")
BR = ("A", "B", "B2", "C", "D", "E")
ACC = ("eq", "fees", "funding", "turnover", "sl_n", "tp_n", "liq", "term", "pos", "sl_away", "sl_away_ff",
       "sl_cancel", "sl_block", "sl_set", "tp_set")
CHK = ("equity_after", "fees", "turnover", "pos_after", "sl_px_end", "sl_n", "tp_n")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "plan.json"
    sha = _sha(PROTOCOL)
    if p.exists():
        old = R._j(p)
        if old["protocol_sha256"] != sha:
            raise SystemExit("protocol changed after the plan was frozen: new run id needed")
        return old
    d = {"protocol": str(PROTOCOL).replace("\\", "/"), "protocol_sha256": sha, "ages": AGES, "horizons": HORIZONS,
         "expo_cap": EXPO_CAP, "special": SPECIAL, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
         "git": HR._git(), "source": str(SRC).replace("\\", "/")}
    R._jw(d, p)
    return d


def _check_plan():
    p = OUT / "plan.json"
    if not p.exists() or R._j(p)["protocol_sha256"] != _sha(PROTOCOL):
        raise SystemExit("run `exit_diag plan` first (protocol hash missing or changed)")


# ------------------------------------------------------------------------------------------------ positions
def positions(d) -> list[dict]:
    """Positions of one segment from the recorded decisions (polars frame sorted by step)."""
    pb, pa = d["pos_act_before"].to_numpy(), d["pos_act_after"].to_numpy()
    t = BD.classify(pb, pa)
    t[d["act_fill_lots"].to_numpy() == 0] = ""
    n = d.height
    starts = np.flatnonzero((t == "open") | (t == "reversal"))
    flat = np.flatnonzero(d["pos_after"].to_numpy() == 0)
    eq_b, eq_a = d["equity_before"].to_numpy(), d["equity_after"].to_numpy()
    fees = np.concatenate([[0.0], np.cumsum(d["fees"].to_numpy())])
    out = []
    for j, s in enumerate(starts):            # per position (hundreds at most), not per row
        f = flat[np.searchsorted(flat, s):]
        e1 = int(f[0]) if f.size else n - 1
        e2 = int(starts[j + 1]) if j + 1 < starts.size else n - 1
        end = min(e1, e2)
        how = "flat" if (f.size and e1 <= e2) else ("reversal" if j + 1 < starts.size else "open_end")
        out.append({"pos_id": j, "start": int(s), "end": end, "end_how": how, "side": int(np.sign(pa[s])),
                    "pnl_net": float(eq_a[end] - eq_b[s]), "fees": float(fees[end + 1] - fees[s])})
    return out


def branch_points(d, pos: list[dict], special: bool) -> list[dict]:
    n = d.height
    pb, mk, eb = d["pos_before"].to_numpy(), d["mark_before"].to_numpy(), d["equity_before"].to_numpy()
    lev = d["lev_after"].to_numpy()
    days = d["time_utc"].dt.date().cast(str).to_numpy()
    spec, peak_age = None, None
    if special:
        # amendment 1: the position with the most negative net PnL accrued during the day (UTC), whenever it started;
        # extra points (outside the aggregates): age 1 and the state at its highest equity before the decision
        dpnl = np.where(days == SPECIAL[2], d["equity_after"].to_numpy() - eb, 0.0)
        cs = np.concatenate([[0.0], np.cumsum(dpnl)])
        loss = [(cs[p["end"] + 1] - cs[p["start"]], p) for p in pos]
        lo = min(loss, key=lambda x: x[0])
        if lo[0] < 0:
            spec = lo[1]["pos_id"]
            st, en = lo[1]["start"], lo[1]["end"]
            peak_age = int(np.argmax(eb[st + 1:en + 1])) + 1
    ev = []
    for p in pos:
        ages = list(AGES) + (sorted({1, peak_age} - set(AGES)) if p["pos_id"] == spec else [])
        for w in ages:
            k = p["start"] + w
            if k > p["end"] or k >= n:
                continue
            if np.sign(pb[k]) != p["side"]:
                raise RuntimeError(f"position bookkeeping: step {k} pos {pb[k]} side {p['side']}")
            hz = {str(h): h for h in HORIZONS}
            if p["pos_id"] == spec:
                hz["exit"] = p["end"] - k + 1
            expo = abs(pb[k]) / SZ * mk[k] / eb[k]
            ev.append({"pos_id": p["pos_id"], "age": w, "k0": k, "hz": hz, "expo0": float(expo), "eq0": float(eb[k]),
                       "pos0": int(pb[k]), "side": p["side"], "lev0": int(lev[k - 1]), "special": p["pos_id"] == spec,
                       "in_protocol": w in AGES, "pos_start": p["start"], "pos_end": p["end"],
                       "pos_end_how": p["end_how"], "pos_pnl_net": p["pnl_net"], "pos_fees": p["fees"]})
    return ev


# ------------------------------------------------------------------------------------------------ branch pass
def _acc0(last_sl: float = 0.0):
    d = {k: (False if k == "term" else 0.0) for k in ACC}
    d["_last_sl"] = last_sl        # last stop level of the position, also across a cancel (sl_away_ff)
    return d


def branch_segment(seg: dict, d, events: list[dict], actor, fs, threads: int, device, log=print):
    import torch
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from .hpo_train import Obs
    c, env_cfg, market, hlsim = BD._env(seg)
    levs = [int(x) for x in env_cfg["leverages"]]
    acts = d.select("a_order", "a_lev", "a_sl", "a_tp").to_numpy().astype(np.int64)
    n = acts.shape[0]
    # pool from the largest overlap of event lifetimes [k0, k0 + max horizon]
    life = np.array([[e["k0"], e["k0"] + max(e["hz"].values())] for e in events], np.int64).reshape(-1, 2)
    conc = 0
    if len(life):
        pts = np.concatenate([np.stack([life[:, 0], np.ones(len(life))], 1), np.stack([life[:, 1] + 1, -np.ones(len(life))], 1)])
        pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
        conc = int(np.cumsum(pts[:, 1]).max())
    B = 1 + conc * (len(BR) + 3 + len(BR))      # branches, 4 E candidates at the first step, close scratches
    core = hlsim.HlEnv(market, env_cfg, B, threads)
    obs = Obs(env_cfg, fs, device)
    out = core.reset_at([MR.ns(seg["start"])] * B)
    keys = ["obs", "t", "mask", "lev_mask"] + [k for k in ("sl_mask", "tp_mask") if k in out]
    cur = {k: np.array(out[k]) for k in keys}
    lev_now = np.asarray(out["lev"]).astype(np.int64).copy()
    pos_now = np.zeros(B, np.int64)
    free = list(range(1, B))
    by_k: dict[int, list[dict]] = {}
    for e in events:
        by_k.setdefault(e["k0"], []).append(e)
    live, rows = [], []
    main = {f: np.zeros(n) for f in ("equity_after", "fees", "turnover", "pos_after")}
    new_f = {f: np.zeros(n) for f in ("sl_px_pre", "sl_px_post", "sl_px_end", "sl_block")}
    twin_bad = 0
    fees0 = np.zeros(n + 1)
    last = n - 1
    last_sl0 = 0.0

    def take():
        if not free:
            raise RuntimeError("slot pool exhausted")
        return free.pop(0)

    def copy(src, dst, tighten=False):
        core.copy_env(src, dst)
        core.set_sl_tighten_only(dst, tighten)
        for k in keys:
            cur[k][dst] = cur[k][src]
        lev_now[dst], pos_now[dst] = lev_now[src], pos_now[src]

    with torch.no_grad():
        for k in range(n):
            A = np.zeros((B, 4), np.int64)
            A[:, 1] = [levs.index(int(x)) for x in lev_now]
            A[0] = acts[k]
            for e in by_k.get(k, []):
                e["last_sl0"] = float(last_sl0)
                s = {"A": take(), "B": take(), "B2": take(), "C": take(), "D": take()}
                for b, i in s.items():
                    copy(0, i, tighten=(b == "D"))
                cands = []
                if e["expo0"] > EXPO_CAP:
                    for o in (SHORTS if e["side"] > 0 else LONGS):
                        i = take()
                        copy(0, i)
                        cands.append((o, i))
                e.update(slots=s, cands=cands, acc={b: _acc0(e["last_sl0"]) for b in (*BR, "ACT")}, res={}, first={}, closes={},
                         scratch={}, e_status=("not_eligible" if e["expo0"] <= EXPO_CAP else "pending"))
                live.append(e)
            # actions of the live branches
            need = []
            for e in live:
                h = k - e["k0"]          # steps already taken
                s = e["slots"]
                if h == 0:
                    A[s["A"], 0] = CLOSE
                    for o, i in e["cands"]:
                        A[i, 0] = o
                for b in ("C", "D"):
                    if b in s and pos_now[s[b]] != 0 and not e["acc"][b]["term"]:
                        need.append(s[b])
                # hypothetical close of the rest after each completed horizon
                for lab, H in e["hz"].items():
                    if h == H:
                        for b, i in list(s.items()) + [("ACT", 0)]:
                            if b == "B2":
                                continue
                            if e["acc"][b]["term"]:      # account exhausted: nothing left to close
                                e["closes"][(lab, b)] = {"eq": e["acc"][b]["eq"], "fees": 0.0, "req": 0, "fill": 0}
                                continue
                            j = take()
                            copy(i, j)
                            A[j, 0] = CLOSE
                            A[j, 2] = A[j, 3] = 0
                            e["scratch"][(lab, b)] = j
            if need:
                td = obs.td({kk: cur[kk][need] for kk in keys})
                with set_exploration_type(ExplorationType.DETERMINISTIC):
                    for r, i in enumerate(need):                # one slot at a time, as in the evaluation
                        a = actor(td[r:r + 1].clone(False))["action"].cpu().numpy()[0]
                        A[i, 2], A[i, 3] = a[2], a[3]
            out = core.step(np.ascontiguousarray(A))
            for kk in keys:
                cur[kk] = np.array(out[kk])
            lev_now = np.asarray(out["lev_after"]).astype(np.int64).copy()
            pos_now = np.asarray(out["pos_after"]).astype(np.int64).copy()
            for f in main:
                main[f][k] = float(np.asarray(out[f])[0])
            for f in new_f:
                new_f[f][k] = float(np.asarray(out[f])[0])
            fees0[k + 1] = fees0[k] + float(out["fees"][0])
            if np.sign(int(out["pos_act_after"][0])) != np.sign(int(out["pos_before"][0])):
                last_sl0 = 0.0                       # a new position (open / reversal) or flat at the order
            if new_f["sl_px_post"][k] > 0:
                last_sl0 = new_f["sl_px_post"][k]
            if main["pos_after"][k] == 0:
                last_sl0 = 0.0
            keep = []
            for e in live:
                h = k - e["k0"] + 1
                s = e["slots"]
                if h == 1:
                    for b in ("A",):
                        i = s[b]
                        e["first"][b] = {"req": abs(int(out["pos_act_before"][i])), "fill": abs(int(out["act_fill_lots"][i])),
                                         "pos_after_act": int(out["pos_act_after"][i])}
                    if e["cands"]:
                        best = None
                        info = []
                        for o, i in e["cands"]:
                            pa_ = int(out["pos_act_after"][i])
                            ex = abs(pa_) / SZ * float(out["mark_after"][i]) / max(float(out["equity_after"][i]), 1e-9)
                            ok = (int(out["act_fill_lots"][i]) != 0 and np.sign(pa_) == e["side"] and ex <= EXPO_CAP)
                            info.append({"order": o, "fill": int(out["act_fill_lots"][i]), "pos_act_after": pa_,
                                         "expo": ex, "ok": bool(ok)})
                            if ok and (best is None or ex > best[2]):
                                best = (o, i, ex)
                        e["e_cands"] = info
                        for o, i in e["cands"]:
                            if best is None or i != best[1]:
                                free.append(i)
                        if best is None:
                            e["e_status"] = "no_feasible_reduction"
                        else:
                            s["E"] = best[1]
                            e["e_status"] = "ok"
                            e["first"]["E"] = {"order": best[0], "expo_exec": best[2],
                                               "fill": abs(int(out["act_fill_lots"][best[1]])),
                                               "pos_after_act": int(out["pos_act_after"][best[1]])}
                            # E's decision step: accumulate below from this step on
                        e["cands"] = []
                for b, i in list(s.items()) + [("ACT", 0)]:
                    x = e["acc"][b]
                    if x["term"]:
                        continue
                    x["eq"] = float(out["equity_after"][i])
                    for q, f in (("fees", "fees"), ("funding", "funding"), ("turnover", "turnover"), ("sl_n", "sl_n"),
                                 ("tp_n", "tp_n"), ("liq", "liquidated")):
                        x[q] += float(out[f][i])
                    x["pos"] = int(out["pos_after"][i])
                    pre, post, pa_ = float(out["sl_px_pre"][i]), float(out["sl_px_post"][i]), int(out["pos_act_after"][i])
                    if pre > 0 and post > 0 and ((pa_ > 0 and post < pre) or (pa_ < 0 and post > pre)):
                        x["sl_away"] += 1
                    ls = x["_last_sl"]
                    if post > 0 and ls > 0 and ((pa_ > 0 and post < ls) or (pa_ < 0 and post > ls)):
                        x["sl_away_ff"] += 1
                    if post > 0:
                        x["_last_sl"] = post
                    if int(out["pos_after"][i]) == 0 or np.sign(int(out["pos_after"][i])) != e["side"]:
                        x["_last_sl"] = 0.0
                    x["sl_cancel"] += float(out["sl_cancel"][i])
                    x["sl_block"] += float(out["sl_block"][i] > 0)
                    x["sl_set"] += float(out["sl_set"][i])
                    x["tp_set"] += float(out["tp_set"][i])
                    x["term"] = bool(out["terminated"][i])
                i1, i2 = s["B"], s["B2"]
                if any(np.asarray(out[f])[i1] != np.asarray(out[f])[i2] for f in CHK):
                    twin_bad += 1
                for (lab, b), j in list(e["scratch"].items()):
                    e["closes"][(lab, b)] = {"eq": float(out["equity_after"][j]), "fees": float(out["fees"][j]),
                                             "req": abs(int(out["pos_act_before"][j])),
                                             "fill": abs(int(out["act_fill_lots"][j]))}
                    free.append(j)
                e["scratch"] = {}
                for lab, H in e["hz"].items():
                    if h == H:
                        e["res"][lab] = {b: dict(v) for b, v in e["acc"].items()}
                hmax = max(e["hz"].values())
                if h >= hmax + 1 or k == last:
                    free.extend(v for v in s.values())
                    rows += _rows(e, seg["name"])
                else:
                    keep.append(e)
            live = keep
            free.sort()
            if bool(np.asarray(out["terminated"])[0]):
                last = k
                for e in live:
                    free.extend(e["slots"].values())
                    rows += _rows(e, seg["name"])
                live = []
                break
    nn = last + 1
    stored = {f: d[f].to_numpy()[:nn] for f in main}
    mc = {f: bool(np.array_equal(main[f][:nn], stored[f])) for f in main}
    chk = {"segment": seg["name"], "main_replay_equal": mc, "twin_b_mismatch_steps": twin_bad, "pool_slots": B,
           "max_concurrent_events": conc, "events": len(events)}
    return rows, chk, {f: v[:nn] for f, v in new_f.items()}


def _rows(e: dict, seg: str) -> list[dict]:
    base = {k: e[k] for k in ("pos_id", "age", "k0", "expo0", "eq0", "pos0", "side", "lev0", "special", "in_protocol",
                              "pos_start", "pos_end", "pos_end_how", "pos_pnl_net", "pos_fees", "e_status")}
    base["segment"] = seg
    fa = e["first"].get("A", {})
    fe = e["first"].get("E", {})
    base.update({"a_req_lots": fa.get("req"), "a_fill_lots": fa.get("fill"), "a_pos_after_act": fa.get("pos_after_act"),
                 "e_order": fe.get("order"), "e_expo_exec": fe.get("expo_exec"), "e_fill_lots": fe.get("fill"),
                 "e_pos_after_act": fe.get("pos_after_act"), "e_cands": json.dumps(e.get("e_cands", []))})
    out = []
    for lab, H in e["hz"].items():
        v = e["res"].get(lab)
        for b in ("A", "B", "C", "D", "E", "ACT"):
            if b == "E" and "E" not in e["slots"]:
                continue
            r = dict(base, horizon=lab, H=H, branch=b, complete=v is not None)
            for q in ACC:
                r[q] = (v[b][q] if v is not None else None)
            cl = e["closes"].get((lab, b))
            r.update({"eq_close": cl["eq"] if cl else None, "fees_close": cl["fees"] if cl else None,
                      "close_req_lots": cl["req"] if cl else None, "close_fill_lots": cl["fill"] if cl else None})
            out.append(r)
    return out


def _load_actor(block: str, seed: int):
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    HR.activate()
    c = MR.transfer_cfg()
    fs, X = R.block_table(c, block)
    fw = HM.FeatureWindow(X)
    cd = HR.control_dir(block, seed)
    ck = cd / R._j(cd / "run.json")["checkpoints"]["98"]["path"]
    return c, fs, load_eval_actor(ck, fw, R.device())[0], ck


def run_pair(block: str, seed: int, log=print) -> dict:
    import polars as pl
    from hlhist.io import atomic_write_parquet
    _check_plan()
    dst = OUT / "pairs" / f"{block}_s{seed}"
    if (dst / "summary.json").exists():
        return R._j(dst / "summary.json")
    c, fs, actor, ck = _load_actor(block, seed)
    src = R._j(SRC / "pairs" / f"{block}_s{seed}" / "summary.json")
    if src["checkpoint_sha256"] != R._sha_file(ck):
        raise RuntimeError("checkpoint differs from b_eval_diag_v1")
    Dall = pl.read_parquet(SRC / "pairs" / f"{block}_s{seed}" / "decisions.parquet")
    t0 = time.perf_counter()
    rows, checks, trace = [], [], []
    for seg in HD.segments(c, block):
        d = Dall.filter(pl.col("segment") == seg["name"]).sort("step")
        pos = positions(d)
        ev = branch_points(d, pos, special=(block, seed) == SPECIAL[:2])
        r, chk, nf = branch_segment(seg, d, ev, actor, fs, R.threads(), R.device(), log)
        rows += r
        checks.append(chk)
        trace.append(d.head(len(nf["sl_px_end"])).with_columns(*[pl.Series(k, v) for k, v in nf.items()]))
        log(json.dumps({"pair": f"{block}_s{seed}", **chk}))
    Bt = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.lit(block).alias("block"), pl.lit(seed).alias("seed"))
    dst.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(Bt, dst / "replays.parquet")
    atomic_write_parquet(pl.concat(trace), dst / "actor_path.parquet")
    summ = {"block": block, "seed": seed, "checkpoint_sha256": src["checkpoint_sha256"], "checks": checks,
            "protocol_sha256": _sha(PROTOCOL), "elapsed_s": round(time.perf_counter() - t0, 1),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "git": HR._git()}
    R._jw(summ, dst / "summary.json")
    log(json.dumps({"pair": f"{block}_s{seed}", "s": summ["elapsed_s"]}))
    return summ


# ------------------------------------------------------------------------------------------------ full B, tighten-only
TFIELDS = ("sl_px_pre", "sl_px_post", "sl_px_end", "sl_block")


def trace_segment_tight(seg: dict, actor, fs, threads: int, device, tighten: bool):
    import torch
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from .hpo_train import Obs
    c, env_cfg, market, hlsim = BD._env(seg)
    core = hlsim.HlEnv(market, env_cfg, 1, threads)
    core.set_sl_tighten_only(0, tighten)
    obs = Obs(env_cfg, fs, device)
    out = core.reset_at([MR.ns(seg["start"])])
    n = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
    F = tuple(dict.fromkeys(MR._fields() + BD.REC + TFIELDS))
    rec = {k: np.zeros((1, n), np.float64) for k in F}
    acts = np.zeros((n, 4), np.int64)
    with torch.no_grad():
        for k in range(n):
            td = obs.td(out)
            with set_exploration_type(ExplorationType.DETERMINISTIC):
                acts[k] = actor(td[0:1].clone(False))["action"].cpu().numpy()[0]
            out = core.step(np.ascontiguousarray(acts[k:k + 1]))
            for f in F:
                rec[f][:, k] = np.asarray(out[f], np.float64)
            if (np.asarray(out["terminated"]) | np.asarray(out["truncated"])).all():
                rec = {f: v[:, :k + 1] for f, v in rec.items()}
                acts = acts[:k + 1]
                break
    return rec, acts, env_cfg


def tighten_pair(block: str, seed: int, log=print) -> dict:
    import polars as pl
    from hlhist.io import atomic_write_parquet
    _check_plan()
    dst = OUT / "tighten" / f"{block}_s{seed}"
    if (dst / "summary.json").exists():
        return R._j(dst / "summary.json")
    c, fs, actor, ck = _load_actor(block, seed)
    stored = R._j(HR.STUDY / "eval" / f"{block}_s{seed}.json")[HR.CONTROL]
    env = HD.env_config(c, "central")["env"]
    t0 = time.perf_counter()
    segs, dec = [], []
    for seg in HD.segments(c, block):
        rec, acts, env_cfg = trace_segment_tight(seg, actor, fs, R.threads(), R.device(), True)
        s = MR._summ({k: v for k, v in rec.items() if k in MR._fields()}, env_cfg, seg)[0]
        n = acts.shape[0]
        term = rec["terminated"][0].astype(bool)
        s["active_minutes"] = int(term.argmax()) + 1 if term.any() else n
        s["segment_minutes"] = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
        s["exhausted_at_utc"] = None
        s["sl_blocked_away"] = int((rec["sl_block"][0] == 1).sum())
        s["sl_blocked_cancel"] = int((rec["sl_block"][0] == 2).sum())
        segs.append(s)
        dd = {f: rec[f][0] for f in (*BD.REC, *TFIELDS)}
        dd.update({"segment": [seg["name"]] * n, "step": np.arange(n), "a_order": acts[:, 0], "a_lev": acts[:, 1],
                   "a_sl": acts[:, 2], "a_tp": acts[:, 3]})
        dec.append(pl.DataFrame(dd))
        log(json.dumps({"pair": f"{block}_s{seed}", "segment": seg["name"], "pnl": s["pnl_usd"],
                        "blocked": [s["sl_blocked_away"], s["sl_blocked_cancel"]]}))
    res = HR.block_result(segs, env)
    D = pl.concat(dec).with_columns(pl.lit(block).alias("block"), pl.lit(seed).alias("seed"))
    dst.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(D, dst / "decisions.parquet")
    summ = {"block": block, "seed": seed, "tighten": {k: v for k, v in res.items()}, "stored": stored,
            "checkpoint_sha256": R._sha_file(ck), "protocol_sha256": _sha(PROTOCOL),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "git": HR._git()}
    R._jw(json.loads(json.dumps(summ, default=str)), dst / "summary.json")
    log(json.dumps({"pair": f"{block}_s{seed}", "pnl": res["pnl_usd"], "stored": stored["pnl_usd"], "s": summ["elapsed_s"]}))
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "tighten", "report"])
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
        return 0
    if a.cmd == "report":
        from . import exit_diag_report as XR
        XR.report()
        return 0
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    fn = run_pair if a.cmd == "run" else tighten_pair
    for b, s in BD.PAIRS:
        if a.only and f"{b}_s{s}" not in a.only.split(","):
            continue
        fn(b, s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
