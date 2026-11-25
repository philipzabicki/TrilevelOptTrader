"""Evaluation-mode diagnosis of the pilot-2 frozen policies (configs/rl_eval_mode_v1.json, user instruction 2026-11-25).

    python -m trilevel_v1.rl.eval_mode plan                 # windows, seeds, checkpoints, stored evaluations -> plan.json
    python -m trilevel_v1.rl.eval_mode run [--worker k/n]   # 24 agents x {A, B, C, D}
    python -m trilevel_v1.rl.eval_mode table                # aggregation, comparisons, report tables

Four conditions on the same market minutes of every month: A deterministic + 4 h resets, B deterministic + continuous
(stored transfer evaluation), C stochastic + 4 h resets, D stochastic + continuous. One engine batch per agent and
segment holds the deterministic slot and the 8 stochastic slots (continuous) or those 9 slots for every 4 h window
(resets). Stochastic actions: inverse CDF of the masked actor distributions at seeded uniforms shared by all rewards and
by C / D at the same market minute. meta_reward_v2 artefacts are only read; outputs go to data/rl/runs/eval_mode_v1
and reports/rl_eval_mode_v1.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD
from . import hpo_run as R
from . import meta_reward_v2 as MR

CFG = Path("configs/rl_eval_mode_v1.json")
STUDY = rldata.RL_ROOT / "runs" / "eval_mode_v1"
REPORT = Path("reports/rl_eval_mode_v1")
CONDS = ("A", "B", "C", "D")


def cfg() -> dict:
    return R._j(CFG)


def rp() -> dict:
    return cfg()["research_parameters"]


def src() -> dict:
    return cfg()["source"]


def agents() -> list[tuple[str, str, int]]:
    s = src()
    return [(m, b, t) for m in s["rewards"] for b in s["blocks"] for t in s["training_seeds"]]


# ------------------------------------------------------------------------------------------------ windows / draws
def windows(seg: dict, hours: float) -> list[dict]:
    """Consecutive non-overlapping windows from the segment start; a remainder shorter than `hours` is a shorter last
    window (tail_rule shorter_window). Offsets in decision minutes from the segment start."""
    s, e = HD.utc(seg["start"]), HD.utc(seg["end"])
    step = dt.timedelta(hours=hours)
    out, t, k = [], s, 0
    while t < e:
        u = min(t + step, e)
        out.append({"name": f"{seg['name']}_w{k:03d}", "start": t.isoformat(), "end": u.isoformat(),
                    "days": (u - t).total_seconds() / 86400.0, "offset": int((t - s).total_seconds() // 60),
                    "steps": int((u - t).total_seconds() // 60)})
        t, k = u, k + 1
    return out


def uniforms(rep: int, block_index: int, seg_index: int, n: int) -> np.ndarray:
    base = int(rp()["stochastic"]["sampling_seed_base"])
    return np.random.default_rng([base, rep, block_index, seg_index]).random((n, 4))


def icdf(dist, u):
    """Inverse-CDF draw of every element of a FactoredMaskedCategorical; u [B, K] float64 in [0, 1)."""
    import torch
    out = []
    for k, p in enumerate(dist.parts):
        pr = p.probs.double()
        c = pr.cumsum(-1)
        idx = (c <= u[:, k:k + 1] * c[:, -1:]).sum(-1).clamp_max(pr.shape[-1] - 1)
        if not bool((pr.gather(-1, idx[:, None]) > 0).all()):
            raise RuntimeError("drew a masked element")
        out.append(idx)
    return torch.stack(out, -1)


# ------------------------------------------------------------------------------------------------ plan
def plan_path() -> Path:
    return STUDY / "plan.json"


def plan() -> dict:
    return R._j(plan_path())


def make_plan() -> dict:
    if plan_path().exists():
        return plan()
    c = MR.transfer_cfg()
    s, r = src(), rp()
    blocks = {}
    for bi, b in enumerate(s["blocks"]):
        segs = []
        for si, seg in enumerate(HD.segments(c, b)):
            w = windows(seg, r["window_hours"])
            segs.append({**seg, "index": si, "minutes": int(round(seg["days"] * 1440)), "windows": len(w),
                         "full_windows": sum(x["steps"] == r["window_hours"] * 60 for x in w),
                         "tail_minutes": [x["steps"] for x in w if x["steps"] != r["window_hours"] * 60]})
        blocks[b] = {"index": bi, "segments": segs, "days": sum(x["days"] for x in segs),
                     "windows": sum(x["windows"] for x in segs)}
    ags = {}
    for m, b, t in agents():
        d = MR.tdir(m, b, t)
        rec = R._j(d / "run.json")
        it = str(s["checkpoint_iteration"])
        ck = d / rec["checkpoints"][it]["path"]
        ags[f"{m}/{b}_s{t}"] = {"ckpt": str(ck).replace("\\", "/"), "ckpt_sha256": R._sha_file(ck),
                                "decisions": rec["checkpoints"][it].get("decisions"),
                                "stored": {k: rec["evals"][it][k] for k in ("score", "pnl_usd")}}
    flat = {b: R._j(MR.STUDY / "replay" / f"baselines_{b}.json")["flat"] for b in s["blocks"]}
    p = {"schema": "rl_eval_mode_v1_plan", "created_utc": MR._now(), "git": MR._git(), "config_sha256": R._sha_file(CFG),
         "source_commit": s["commit"], "blocks": blocks, "agents": ags,
         "flat_pilot2": {b: {"score": v["score"], "pnl_usd": v["pnl_usd"], "fees_usd": v["fees_usd"]} for b, v in flat.items()},
         "stochastic": r["stochastic"], "tail_rule": r["tail_rule"], "exhaustion": r["exhaustion"],
         "holdout_start": "2026-08-01T00:00:00+00:00"}
    for b in s["blocks"]:
        for sg in blocks[b]["segments"]:
            if HD.utc(sg["end"]) > HD.utc(p["holdout_start"]):
                raise RuntimeError("holdout")
    STUDY.mkdir(parents=True, exist_ok=True)
    R._jw(p, plan_path())
    REPORT.mkdir(parents=True, exist_ok=True)
    R._jw(p, REPORT / "plan.json")
    return p


# ------------------------------------------------------------------------------------------------ engine batch
def run_batch(c: dict, seg: dict, starts: list[str], episode_ms: float, n_steps: int, det: np.ndarray,
              ufun, actor, dims, fs) -> dict:
    """One engine batch: slot p resets at starts[p]; det[p] = mode, else inverse CDF at ufun(k) [P, 4]."""
    import hlsim
    import torch
    from . import env as E
    from . import hpo_eval as EV
    from . import meta_reward as M
    from .hpo_train import Obs
    env_cfg = EV.segment_env_cfg(c, seg, "central")
    env_cfg["episode_len_ms"] = float(episode_ms)
    market, _ = E.make_market(seg["name"])
    P = len(starts)
    core = hlsim.HlEnv(market, env_cfg, P, R.threads())
    obs = Obs(env_cfg, fs, R.device())
    out = core.reset_at([MR.ns(x) for x in starts])
    F = MR._fields()
    rec = {k: np.zeros((P, n_steps), np.float64) for k in F}
    net = M.actor_net(actor)
    params = dict(net.named_parameters())
    detm = torch.from_numpy(det).to(R.device())[:, None]
    with torch.no_grad():
        for k in range(n_steps):
            td = obs.td(out)
            d = M.dist_of(net, params, td, dims)
            u = torch.from_numpy(ufun(k)).to(R.device())
            a = torch.where(detm, d.mode, icdf(d, u))
            out = core.step(np.ascontiguousarray(a.cpu().numpy().astype(np.int64)))
            for f in F:
                rec[f][:, k] = np.asarray(out[f], np.float64)
            if (np.asarray(out["terminated"]) | np.asarray(out["truncated"])).all():
                rec = {f: v[:, :k + 1] for f, v in rec.items()}
                break
    return {"rec": rec, "env_cfg": env_cfg}


def summ_slots(rec: dict, env_cfg: dict, segs: list[dict]) -> list[dict]:
    """Per slot summary (hpo_eval.summarise_segment + exposure); segs[p] = the window / segment of slot p."""
    from . import hpo_eval as EV
    P = rec["equity_after"].shape[0]
    term = rec["terminated"].astype(bool)
    lasts = [int(term[i].argmax()) if term[i].any() else rec["equity_after"].shape[1] - 1 for i in range(P)]
    s = EV.summarise_segment({k: v.copy() for k, v in rec.items()}, env_cfg, segs[0])["per_policy"]
    out = []
    for i in range(P):
        x = {k: v for k, v in s[i].items() if k not in ("equity_curve", "data_limited_by_reason")}
        x.update({"segment": segs[i]["name"], "start": segs[i]["start"], "end": segs[i]["end"], "days": segs[i]["days"]})
        x.update(MR._exposure(rec, i, lasts[i]))
        out.append(x)
    return out


def run_agent(m: str, b: str, t: int, log=print) -> dict:
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    dst = STUDY / "agents" / m / f"{b}_s{t}.json"
    if dst.exists():
        return R._j(dst)
    p = plan()
    a = p["agents"][f"{m}/{b}_s{t}"]
    ck = Path(a["ckpt"])
    if R._sha_file(ck) != a["ckpt_sha256"]:
        raise RuntimeError("checkpoint changed")
    c = MR.transfer_cfg()
    fs, X = R.block_table(c, b)
    actor, st = load_eval_actor(ck, HM.FeatureWindow(X), R.device())
    dims = tuple(st["dims"])
    reps = int(rp()["stochastic"]["repetitions"])
    hours = float(rp()["window_hours"])
    bi = p["blocks"][b]["index"]
    t0 = time.perf_counter()
    cont = {"B": [], **{f"D{r}": [] for r in range(reps)}}
    win = {"A": [], **{f"C{r}": [] for r in range(reps)}}
    det = np.array([True] + [False] * reps)
    for si, seg in enumerate(HD.segments(c, b)):
        n = int(round(seg["days"] * 1440))
        U = np.stack([uniforms(r, bi, si, n) for r in range(reps)])          # [reps, n, 4]
        # continuous: slot 0 deterministic, slots 1..reps stochastic
        r_ = run_batch(c, seg, [seg["start"]] * (reps + 1), (HD.utc(seg["end"]) - HD.utc(seg["start"])).total_seconds() * 1e3,
                       n, det, lambda k: np.concatenate([np.zeros((1, 4)), U[:, k]], 0), actor, dims, fs)
        ss = summ_slots(r_["rec"], r_["env_cfg"], [seg] * (reps + 1))
        cont["B"].append(ss[0])
        for r in range(reps):
            cont[f"D{r}"].append(ss[r + 1])
        # resets: windows grouped by length (one batch per length); per window slot 0 deterministic + reps stochastic
        ws = windows(seg, hours)
        for L in sorted({w["steps"] for w in ws}):
            grp = [w for w in ws if w["steps"] == L]
            starts, segs_, dmask, offs, reps_ = [], [], [], [], []
            for w in grp:
                for q in range(reps + 1):
                    starts.append(w["start"])
                    segs_.append(w)
                    dmask.append(q == 0)
                    offs.append(w["offset"])
                    reps_.append(max(q - 1, 0))
            offs, reps_ = np.array(offs), np.array(reps_)
            r_ = run_batch(c, seg, starts, L * 60_000.0, L, np.array(dmask),
                           lambda k: U[reps_, offs + k], actor, dims, fs)
            ss = summ_slots(r_["rec"], r_["env_cfg"], segs_)
            for j, x in enumerate(ss):
                x["window"] = segs_[j]["name"]
                (win["A"] if dmask[j] else win[f"C{reps_[j]}"]).append(x)
        log(json.dumps({"agent": f"{m}/{b}_s{t}", "segment": seg["name"], "wall_s": round(time.perf_counter() - t0, 1)}))
    env = HD.env_config(c, "central")["env"]
    out = {"agent": f"{m}/{b}_s{t}", "ckpt_sha256": a["ckpt_sha256"], "wall_s": round(time.perf_counter() - t0, 1),
           "continuous": {k: MR._block_result(v, env) for k, v in cont.items()},
           "reset": {k: reset_result(v, env) for k, v in win.items()}}
    B = out["continuous"]["B"]
    st_ = a["stored"]
    out["reproduction"] = {"stored": st_, "replayed": {"score": B["score"], "pnl_usd": B["pnl_usd"]},
                           "equal": bool(abs(B["pnl_usd"] - st_["pnl_usd"]) < 1e-6 and abs(B["score"] - st_["score"]) < 1e-9)}
    if not out["reproduction"]["equal"]:
        out["reproduction"]["per_slot_path"] = per_slot(c, b, ck, st_)
    dst.parent.mkdir(parents=True, exist_ok=True)
    R._jw(out, dst)
    log(json.dumps({"agent": out["agent"], "repro": out["reproduction"]["equal"], "B": round(B["score"], 6),
                    "A": round(out["reset"]["A"]["score"], 6), "wall_s": out["wall_s"]}))
    return out


def per_slot(c: dict, b: str, ck: Path, stored: dict) -> dict:
    """Stored evaluation path (hpo_eval.evaluate_block, one slot, actor module) for a mismatch diagnosis."""
    r = R.evaluate_ckpt(c, b, ck, "central")
    return {"score": r["score"], "pnl_usd": r["pnl_usd"],
            "equal_stored": bool(abs(r["pnl_usd"] - stored["pnl_usd"]) < 1e-6 and abs(r["score"] - stored["score"]) < 1e-9)}


def reset_result(ws: list[dict], env: dict) -> dict:
    floor, e0 = float(env["min_equity_terminate_usd"]), float(env["equity0_usd"])
    days = sum(w["days"] for w in ws)
    lg = [math.log(max(w["equity_end"], floor) / e0) for w in ws]
    st = [w["steps"] for w in ws]
    return {"score": sum(lg) / days, "days": days, "accounts": len(ws),
            "pnl_usd_per_account": float(np.mean([w["pnl_usd"] for w in ws])),
            "pnl_usd_sum": float(sum(w["pnl_usd"] for w in ws)),
            "fees_usd": float(sum(w["fees_usd"] for w in ws)), "turnover_usd": float(sum(w["turnover_usd"] for w in ws)),
            "funding_usd": float(sum(w["funding_usd"] for w in ws)),
            "exhausted": int(sum(w["exhausted"] for w in ws)), "liquidations": int(sum(w["liquidations"] for w in ws)),
            "exposure_mean_signed": float(np.average([w["exposure_mean_signed"] for w in ws], weights=st)),
            "exposure_mean_abs": float(np.average([w["exposure_mean_abs"] for w in ws], weights=st)),
            "share_long": float(np.average([w["share_long"] for w in ws], weights=st)),
            "share_short": float(np.average([w["share_short"] for w in ws], weights=st)),
            "accounts_positive": int(sum(x > 0 for x in lg)), "accounts_negative": int(sum(x < 0 for x in lg)),
            "windows": [{k: w[k] for k in ("window", "pnl_usd", "fees_usd", "turnover_usd", "exhausted",
                                           "exposure_mean_signed", "position_changes")} for w in ws]}


def run(worker=None, log=print):
    if not plan_path().exists():
        raise RuntimeError("write the plan first")
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, (m, b, t) in enumerate(agents()):
        if i % n == k:
            run_agent(m, b, t, log=log)


# ------------------------------------------------------------------------------------------------ table
METRICS = ("score", "turnover_usd", "fees_usd", "exposure_mean_signed", "exhausted", "pnl")


def _cell(r: dict, cont: bool) -> dict:
    return {"score": r["score"], "turnover_usd": r["turnover_usd"], "fees_usd": r["fees_usd"],
            "exposure_mean_signed": r["exposure_mean_signed"],
            "exhausted": int(r["exhausted"]) if cont else r["exhausted"],
            "pnl": r["pnl_usd"] if cont else r["pnl_usd_per_account"],
            "accounts": 1 if cont else r["accounts"]}


def table() -> dict:
    p = plan()
    s = src()
    reps = int(rp()["stochastic"]["repetitions"])
    res = {}
    for m, b, t in agents():
        a = R._j(STUDY / "agents" / m / f"{b}_s{t}.json")
        x = {"A": _cell(a["reset"]["A"], False), "B": _cell(a["continuous"]["B"], True),
             "C_reps": [_cell(a["reset"][f"C{r}"], False) for r in range(reps)],
             "D_reps": [_cell(a["continuous"][f"D{r}"], True) for r in range(reps)],
             "reproduction": a["reproduction"]}
        for cnd in ("C", "D"):
            rr = x[f"{cnd}_reps"]
            x[cnd] = {k: float(np.mean([q[k] for q in rr])) for k in rr[0]}
            x[cnd]["score_sd"] = float(np.std([q["score"] for q in rr], ddof=1))
            x[cnd]["score_min"] = float(min(q["score"] for q in rr))
            x[cnd]["score_max"] = float(max(q["score"] for q in rr))
            x[cnd]["turnover_sd"] = float(np.std([q["turnover_usd"] for q in rr], ddof=1))
            x[cnd]["exhausted_total"] = int(sum(q["exhausted"] for q in rr))
        res[f"{m}/{b}_s{t}"] = x
    pairs = [(b, t) for b in s["blocks"] for t in s["training_seeds"]]
    diffs, ranks, effects = {}, {}, {}
    for b, t in pairs:
        key = f"{b}_s{t}"
        g = {m: res[f"{m}/{key}"] for m in s["rewards"]}
        dd = {}
        for cnd in CONDS:
            for o in ("delta_usd", "jan"):
                k = f"mix-{o}"
                if cnd in ("A", "B"):
                    dd[f"{cnd}:{k}"] = {"score": g["mix"][cnd]["score"] - g[o][cnd]["score"],
                                        "turnover_usd": g["mix"][cnd]["turnover_usd"] - g[o][cnd]["turnover_usd"]}
                else:
                    v = [g["mix"][f"{cnd}_reps"][r]["score"] - g[o][f"{cnd}_reps"][r]["score"] for r in range(reps)]
                    tv = [g["mix"][f"{cnd}_reps"][r]["turnover_usd"] - g[o][f"{cnd}_reps"][r]["turnover_usd"] for r in range(reps)]
                    dd[f"{cnd}:{k}"] = {"score": float(np.mean(v)), "score_sd": float(np.std(v, ddof=1)),
                                        "mix_better_reps": int(sum(x > 0 for x in v)), "turnover_usd": float(np.mean(tv))}
        diffs[key] = dd
        ranks[key] = {cnd: sorted(s["rewards"], key=lambda mm: -g[mm][cnd]["score"]) for cnd in CONDS}
        ef = {}
        for m in s["rewards"]:
            q = g[m]
            ef[m] = {"C-A": q["C"]["score"] - q["A"]["score"], "D-B": q["D"]["score"] - q["B"]["score"],
                     "B-A": q["B"]["score"] - q["A"]["score"], "D-C": q["D"]["score"] - q["C"]["score"],
                     "turnover C/A": q["C"]["turnover_usd"] / max(q["A"]["turnover_usd"], 1e-9),
                     "turnover D/B": q["D"]["turnover_usd"] / max(q["B"]["turnover_usd"], 1e-9)}
        effects[key] = ef
    out = {"created_utc": MR._now(), "git": MR._git(), "plan_sha256": R._sha_file(plan_path()),
           "reproduction_all_equal": all(v["reproduction"]["equal"] for v in res.values()),
           "flat_pilot2": p["flat_pilot2"], "results": res, "differences": diffs, "rankings": ranks, "effects": effects}
    REPORT.mkdir(parents=True, exist_ok=True)
    R._jw(out, STUDY / "table.json")
    R._jw(out, REPORT / "table.json")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "run", "table"])
    ap.add_argument("--worker")
    a = ap.parse_args(argv)
    R.STUDY = STUDY          # scaler JSONs of hpo_run go to this study, never to meta_reward_v2
    if a.stage == "plan":
        p = make_plan()
        print(json.dumps({b: {"days": v["days"], "windows": v["windows"]} for b, v in p["blocks"].items()}))
    elif a.stage == "run":
        run(a.worker)
    else:
        t = table()
        print(json.dumps({"reproduction_all_equal": t["reproduction_all_equal"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
