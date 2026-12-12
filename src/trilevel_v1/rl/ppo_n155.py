"""Stage-3 PPO pilot of the redesigned pipeline (configs/rl_ppo_n155_pilot_v1.json).

n155 (netsearch5_v1) as the signal network inside separate actor and critic, trained from scratch by PPO with the fixed
s00 settings on the continuous action space, 1000 USDC, taker_backstop_v1 liquidation; 3 common folds x seeds 37-39.
Per training: checkpoints every 1 003 520 decisions up to 6 021 120; each is replayed on the fold's 2 early-stopping
weeks; the best one (ties -> earlier) is replayed on the validation month.

  python -m trilevel_v1.rl.ppo_n155 --plan | --build | --smoke | --run [--parallel 3] | --job F S | --status | --report
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD

CFG = Path(os.environ.get("TRILEVEL_PPO_N155_CFG", "configs/rl_ppo_n155_pilot_v1.json"))
PIPE = Path("configs/pipeline_redesign_v1.json")
NS5 = Path("data/results/trilevel/netsearch5_v1")
RUN = rldata.RL_ROOT / "runs" / json.loads(CFG.read_text(encoding="utf-8")).get("run_dir", "ppo_n155_pilot_v1")
BOUNDARY = rldata.HOLDOUT_START_PIPELINE
NS = rldata.NS
STEP = 1_003_520
THR = [k * STEP for k in range(1, 7)]
WARM_ROW = 43_200
FEE_CUT = "2025-05-05T02:00:00+00:00"
THREADS = 6


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jo(p):
    p = Path(p)
    return _j(p) if p.exists() else None


def _jw(obj, p) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def log(msg) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def utc(s: str) -> dt.datetime:
    return HD.utc(s)


def cfg() -> dict:
    return _j(CFG)


def folds() -> list[dict]:
    return _j(PIPE)["calendar"]["folds"]["items"]


# ------------------------------------------------------------------------------------------- configuration
def n155_arch() -> dict:
    a = dict(_j(NS5 / "trials" / "n155" / "proposal.json")["arch"])
    for k in ("dropout_attn", "dropout_ff", "dropout_res", "head_dropout"):
        a[k] = 0.0                                   # user 2026-12-10: no dropout in PPO
    return a


def variants() -> dict:
    """Named PPO overrides of the config (v2: entropy grid); v1 has one unnamed variant."""
    return cfg().get("variants") or {"": {}}


def P(variant: str = "") -> dict:
    spec = {"family": "n155", "window": int(n155_arch()["window"]), "arch": n155_arch()}
    pp = {k: v for k, v in cfg()["ppo"].items() if not k.startswith("_")}
    pp.update({k: v for k, v in variants()[variant].items() if not k.startswith("_")})
    return {"actor": dict(spec), "critic": dict(spec), "ppo": pp}


def env_cfg() -> dict:
    from . import ppo_data as PD
    env = dict(HD.env_config(PD.base_cfg(), "central")["env"])
    env["liquidation_model"] = cfg()["user_decisions"]["liquidation_model"]
    env["equity0_usd"] = float(cfg()["user_decisions"]["account_usd"])
    env["min_equity_terminate_usd"] = 10.0
    return env


# ------------------------------------------------------------------------------------------------ fragments
def _cuts() -> list[dt.datetime]:
    c = {utc(_j(PIPE)["calendar"]["warmup"]["usable_from"]), utc(FEE_CUT), BOUNDARY}
    c |= {utc(f["train"][1]) for f in folds()}
    return sorted(c)


def fragment_plan() -> list[dict]:
    out = []
    cuts = _cuts()
    for a, b in zip(cuts[:-1], cuts[1:]):
        t = a
        while t < b:
            e = min(t + dt.timedelta(days=7), b)
            out.append({"name": f"s3_{t:%Y%m%d%H%M}_{e:%Y%m%d%H%M}", "start": t.isoformat(), "end": e.isoformat()})
            t = e
    return out


def eval_periods(fold: dict) -> dict:
    k = fold["id"]
    return {"es": {"name": f"s3_es{k}", "start": utc(fold["early_stopping"][0]).isoformat(),
                   "end": utc(fold["early_stopping"][1]).isoformat()},
            "val": {"name": f"s3_val{k}", "start": utc(fold["validation"][0]).isoformat(),
                    "end": utc(fold["validation"][1]).isoformat()}}


def segment(p: dict) -> dict:
    return {**p, "days": (utc(p["end"]) - utc(p["start"])).total_seconds() / 86400.0}


def _built(name: str, rng) -> bool:
    m = _jo(rldata.RL_ROOT / "fragments" / name / "meta.json")
    return m is not None and m.get("s3_range") == list(rng)


def build_one(item: dict) -> str:
    """Training fragment (kind train) or continuous evaluation fragment (kind eval: starts 1 h before the period for
    the book, funding only inside it, meta t_end_ns / segment as hpo_data.build_eval_fragment)."""
    rng = (item["start"], item["end"])
    if _built(item["name"], rng):
        return f"{item['name']} kept"
    s, e = utc(item["start"]), utc(item["end"])
    t0 = time.perf_counter()
    if item["kind"] == "train":
        p = rldata.build_fragment(s, e, item["name"], daily=True, seed_book_days=30, boundary=BOUNDARY,
                                  fee_uncertain="max")
    else:
        p = rldata.build_fragment(s - dt.timedelta(hours=1), e, item["name"], daily=True, fund_start=s,
                                  seed_book_days=30, boundary=BOUNDARY, fee_uncertain="max")
    m = _j(p / "meta.json")
    m["t_end_ns"] = int(e.timestamp()) * NS        # usable to the true end, also after the last snapshot (gap days)
    if item["kind"] == "eval":
        m["t_end_ns"] = int(e.timestamp()) * NS
        m["segment"] = [item["start"], item["end"]]
        m["seed_book_days"] = 30
    m["s3_range"] = list(rng)
    _jw(m, p / "meta.json")
    return f"{item['name']} built {time.perf_counter() - t0:.0f} s"


def build(workers: int = 6) -> None:
    items = [{**f, "kind": "train"} for f in fragment_plan()]
    for f in folds():
        items += [{**p, "kind": "eval"} for p in eval_periods(f).values()]
    log(f"{len(items)} fragments")
    with cf.ProcessPoolExecutor(workers) as ex:
        for r in ex.map(build_one, items):
            log(r)


# ---------------------------------------------------------------------------------------- feature table
class Rows:
    """Observation time -> last X row available at it (available_at = the minute's close)."""

    def __init__(self, available_at: np.ndarray):
        self.avail = np.asarray(available_at, np.int64)
        self.n_dev = int(self.avail.size)

    def rows(self, t_obs):
        r = np.searchsorted(self.avail, np.asarray(t_obs, np.int64), side="right") - 1
        if (r < 0).any():
            raise ValueError("observation before the first feature row")
        return r


def inputs():
    meta = _j(NS5 / "inputs" / "X.json")
    p = NS5 / "inputs" / "X.npz"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != meta["sha256"]:
        raise RuntimeError("netsearch5 inputs/X.npz changed")
    z = np.load(p)
    if not z["available"].all():
        raise RuntimeError("unavailable feature rows (not expected after the gap repair)")
    return z["X"], z["available_at"], meta


def table(fold: dict, X, avail_at) -> tuple[np.ndarray, dict]:
    from ..students.market_only import prep
    end = int(utc(fold["train"][1]).timestamp()) * NS
    rows = np.arange(WARM_ROW, X.shape[0])
    rows = rows[avail_at[rows] <= end]
    pp = prep.fit(X[:rows[-1] + 1], rows)
    Z = prep.apply(X, pp)
    info = {"fold": fold["id"], "scaler_rows": [int(rows[0]), int(rows[-1]), int(rows.size)], "scaler_sha": prep.sha(pp),
            "table_sha256": hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest()[:16]}
    return Z, info


def fold_fragments(fold: dict) -> list[str]:
    end = utc(fold["train"][1])
    return [f["name"] for f in fragment_plan() if utc(f["end"]) <= end]


# ------------------------------------------------------------------------------------------------- plan
def plan(write: bool = True) -> dict:
    srcs = [CFG, PIPE, NS5 / "trials" / "n155" / "proposal.json", NS5 / "inputs" / "X.json"]
    code = [Path(__file__), Path(__file__).with_name("ppo_train.py"), Path(__file__).with_name("ppo_nets.py"),
            Path(__file__).with_name("ppo_eval.py"), Path(__file__).with_name("cont_action.py"),
            Path(__file__).with_name("data.py")]
    pl_ = {"protocol": cfg()["schema"], "P": P() if list(variants()) == [""] else {v: P(v) for v in variants()},
           "env": env_cfg(), "thresholds": THR,
           "folds": [{**f, "fragments": len(fold_fragments(f)), **eval_periods(f)} for f in folds()],
           "fragments": fragment_plan(), "seeds": cfg()["user_decisions"]["seeds"],
           "sha256": {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in srcs + code}}
    old = _jo(RUN / "plan.json")
    if write:
        if old is not None and {k: v for k, v in old.items() if k not in ("written", "sha256")} != \
                {k: v for k, v in pl_.items() if k != "sha256"}:
            raise RuntimeError("plan.json differs from the current configuration: new run directory needed")
        if old is None:
            _jw({**pl_, "written": now()}, RUN / "plan.json")
    return pl_


# -------------------------------------------------------------------------------------------------- job
def run_dir(fold_id: int, seed: int, variant: str = "") -> Path:
    return (RUN / variant if variant else RUN) / f"fold{fold_id}" / f"s{seed}"


def tag(variant: str, fid: int, seed: int) -> str:
    return f"{variant + '/' if variant else ''}fold{fid}/s{seed}"


def job(fold_id: int, seed: int, smoke: bool = False, variant: str = "", P_: dict | None = None,
        dir_: Path | None = None, table_fn=None, init=None, label: str | None = None, choose=None) -> dict:
    """One training + its replays. The study (ppo_n155_study) passes its own configuration P_, directory dir_,
    feature table (table_fn(fold, X, avail_at) -> (Z, info)), weight initialisation init(trainer) applied only to a
    fresh trainer (never after a resume) and label."""
    import polars as pl
    import torch
    from hlhist.io import atomic_write_parquet
    from . import ppo_eval as EV
    from . import ppo_nets as PN
    from . import ppo_train as T
    fold = next(f for f in folds() if f["id"] == fold_id)
    Pj = P_ if P_ is not None else P(variant)
    lab = label or tag(variant, fold_id, seed)
    d = dir_ or (run_dir(fold_id, seed, variant) if not smoke else RUN / "smoke" / f"{variant}_fold{fold_id}_s{seed}")
    d.mkdir(parents=True, exist_ok=True)
    rp = d / "run.json"
    rec = _jo(rp) or {"fold": fold_id, "seed": seed, "variant": variant, "P": Pj, "checkpoints": {}, "es": {},
                      "train": []}
    if rec["P"] != Pj:
        raise RuntimeError(f"{d}: different configuration recorded")
    dev = torch.device("cuda")
    X, avail_at, _ = inputs()
    Z, info = (table_fn or table)(fold, X, avail_at)
    del X
    rec["table"] = info
    rows = Rows(avail_at)
    tab = PN.SignalTable(torch.from_numpy(Z).to(dev))
    env = env_cfg()
    frags = fold_fragments(fold)
    thr = THR if not smoke else [8 * 1024 * 60]
    per = {k: segment(v) for k, v in eval_periods(fold).items()}
    if smoke:
        per = {k: {**v, "end": (utc(v["start"]) + dt.timedelta(hours=6)).isoformat()} for k, v in per.items()}
        per = {k: segment(v) for k, v in per.items()}
    have = sorted(int(k) for k in rec["checkpoints"])
    if any(t not in have for t in thr):
        tr = T.Trainer(rec["P"], seed, d, tab, rows, env, frags, THREADS, dev, log=log, n_dev=rows.n_dev)
        if have:
            tr.load(d / rec["checkpoints"][str(have[-1])]["path"])
            rec.setdefault("resumed", []).append({"decisions": tr.decisions, "utc": now()})
        elif init is not None:
            rec["init"] = init(tr)
        for t in thr:
            if str(t) in rec["checkpoints"]:
                continue
            torch.cuda.reset_peak_memory_stats()
            t0, m0 = time.perf_counter(), len(tr.metrics)
            r = tr.train_to(t, {t: d / f"ckpt_{t}.pt"})[0]
            wall = time.perf_counter() - t0
            rec["checkpoints"][str(t)] = r
            if len(tr.metrics) > m0:
                atomic_write_parquet(pl.DataFrame(tr.metrics[m0:]), d / f"metrics_{t}.parquet")
            rec["train"].append({"to": t, "wall_s": round(wall, 1), "micro": tr.micro,
                                 "cuda_max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                                 **{k: round(v, 1) for k, v in tr.timing.items()}})
            _jw(rec, rp)
            log(json.dumps({"job": lab, "decisions": t, "wall_s": round(wall)}))
        tr._markets.clear()
        del tr
        torch.cuda.empty_cache()
    for t in thr:
        if str(t) not in rec["es"]:
            e = EV.evaluate_ckpt(d / rec["checkpoints"][str(t)]["path"], tab, [per["es"]], env, rows, dev, threads=4)
            rec["es"][str(t)] = {k: v for k, v in e.items() if k not in ("daily_returns",)}
            _jw(rec, rp)
            log(json.dumps({"job": lab, "es_at": t, "pnl_usd": round(e["pnl_usd"], 2),
                            "closes": e["closes"], "eval_s": e["eval_s"]}))
    best = choose(rec, thr) if choose is not None else max(thr, key=lambda t: (rec["es"][str(t)]["pnl_usd"], -t))
    rec["chosen"] = best
    if best is None:                       # no admissible checkpoint (study v2: none closed a trade on the ES weeks)
        rec.pop("val", None)
        log(json.dumps({"job": lab, "chosen": None, "reason": "no admissible checkpoint on the ES weeks"}))
        rec["done"] = now()
        _jw(rec, rp)
        return rec
    if "val" not in rec or rec["val"].get("checkpoint") != best:
        e = EV.evaluate_ckpt(d / rec["checkpoints"][str(best)]["path"], tab, [per["val"]], env, rows, dev, threads=4)
        rec["val"] = {"checkpoint": best, **{k: v for k, v in e.items() if k != "daily_returns"},
                      "daily_returns": e["daily_returns"]}
        _jw(rec, rp)
    log(json.dumps({"job": lab, "chosen": best, "val_pnl_usd": round(rec["val"]["pnl_usd"], 2),
                    "closes": rec["val"]["closes"], "fees": round(rec["val"]["fees_usd"], 2)}))
    rec["done"] = now()
    _jw(rec, rp)
    return rec


# ------------------------------------------------------------------------------------------- coordinator
def _keep_awake(on: bool) -> None:
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def jobs() -> list[tuple[str, int, int]]:
    return [(v, f["id"], s) for v in variants() for s in cfg()["user_decisions"]["seeds"] for f in folds()]


def done(v: str, fid: int, seed: int) -> bool:
    r = _jo(run_dir(fid, seed, v) / "run.json")
    return bool(r and r.get("done"))


def run(parallel: int = 3) -> None:
    plan()
    _keep_awake(True)
    todo = [j for j in jobs() if not done(*j)]
    log(f"{len(todo)} jobs, {parallel} at once")
    running: dict = {}
    logs = RUN / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    try:
        while todo or running:
            while todo and len(running) < parallel:
                v, f, s = todo.pop(0)
                out = open(logs / f"{v + '_' if v else ''}fold{f}_s{s}.log", "a", encoding="utf-8")
                envv = dict(os.environ, TRILEVEL_PPO_N155_CFG=str(CFG))
                p = subprocess.Popen([sys.executable, "-m", "trilevel_v1.rl.ppo_n155", "--job", str(f), str(s),
                                      "--variant", v], stdout=out, stderr=subprocess.STDOUT, env=envv)
                running[(v, f, s)] = (p, out)
                log(f"start {tag(v, f, s)} pid {p.pid}")
            time.sleep(20)
            for k, (p, out) in list(running.items()):
                if p.poll() is not None:
                    out.close()
                    del running[k]
                    log(f"end {tag(*k)} exit {p.returncode}")
                    if p.returncode != 0:
                        raise RuntimeError(f"job {tag(*k)} failed (see logs)")
    finally:
        _keep_awake(False)


def status() -> dict:
    out = {}
    for v, f, s in jobs():
        r = _jo(run_dir(f, s, v) / "run.json")
        if r is None:
            out[tag(v, f, s)] = "pending"
            continue
        ck = sorted(int(k) for k in r["checkpoints"])
        out[tag(v, f, s)] = {"decisions": ck[-1] if ck else 0, "es": {k: round(v["pnl_usd"], 2) for k, v in r["es"].items()},
                                "chosen": r.get("chosen"), "val_pnl": round(r["val"]["pnl_usd"], 2) if "val" in r else None,
                                "done": r.get("done")}
    return out


def main(argv=None) -> int:
    try:                                             # Windows EcoQoS would confine a background job to the E-cores
        from ..featgen.campaign4 import high_qos
        high_qos()
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--job", nargs=2, type=int)
    ap.add_argument("--variant", default="")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    if a.plan:
        p = plan(write=False)
        print(json.dumps({k: v for k, v in p.items() if k not in ("fragments", "sha256", "env")}, indent=1))
        print(len(p["fragments"]), "training fragments")
    if a.build:
        build()
    if a.smoke:
        job(1, 37, smoke=True, variant=a.variant or list(variants())[0])
    if a.job:
        job(*a.job, variant=a.variant)
    if a.run:
        run(a.parallel)
    if a.status:
        print(json.dumps(status(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
