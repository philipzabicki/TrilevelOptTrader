"""Second meta-learned reward pilot (configs/rl_meta_reward_v2.json, user instruction 2026-11-25).

    python -m trilevel_v1.rl.meta_reward_v2 hold-first-v1          # step 1: pilot-1 network policies vs holding the first entry
    python -m trilevel_v1.rl.meta_reward_v2 freeze                 # fragments, MIX stretch list, classes, plan.json
    python -m trilevel_v1.rl.meta_reward_v2 init                   # DeltaE initialisation on the new inner period
    python -m trilevel_v1.rl.meta_reward_v2 meta --cond jan|mix    # 49 meta rounds x 2 PPO runs
    python -m trilevel_v1.rl.meta_reward_v2 control                # DeltaE PPO on the inner set, 49 iterations
    python -m trilevel_v1.rl.meta_reward_v2 ckeval [--worker k/n]  # real actors 0..49 on the JAN and MIX start sets
    python -m trilevel_v1.rl.meta_reward_v2 freeze-nets            # frozen JAN / MIX networks (sha) before transfer
    python -m trilevel_v1.rl.meta_reward_v2 transfer [--worker k/n]
    python -m trilevel_v1.rl.meta_reward_v2 replay [--worker k/n]  # hold-first + exposure for every transfer agent, baselines
    python -m trilevel_v1.rl.meta_reward_v2 table

Study directory data/rl/runs/meta_reward_v2. Pilot 1 (meta_reward_v1), rl_s00_budget_v1 and the v2 window runs are
only read. The meta path itself (reward network, differentiable GAE, trial step, outer policy gradient) is
trilevel_v1.rl.meta_reward, unchanged from pilot 1.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD
from . import hpo_run as R
from . import hpo_v2 as V2

CFG = Path("configs/rl_meta_reward_v2.json")
CFG1 = Path("configs/rl_meta_reward_v1.json")
STUDY = rldata.RL_ROOT / "runs" / "meta_reward_v2"
REPORT = Path("reports/rl_meta_reward_v2")
P1 = rldata.RL_ROOT / "runs" / "meta_reward_v1"
S00B = rldata.RL_ROOT / "runs" / "s00_budget_v1"
SEEDS = (37, 38)
BLOCKS_CMP = ("feb", "apr")
BLOCKS_DEV = ("may", "jun")
BLOCKS = BLOCKS_CMP + BLOCKS_DEV
REWARDS = ("delta_usd", "log_return", "jan", "mix")
CONDS = ("jan", "mix")
GROUPS = ("up", "down", "side")
HOURS = 4
SZ_SCALE = 100_000.0      # engine lots per BTC (hlsim engine.rs SZ_SCALE); marks are in USD


def activate() -> None:
    R.STUDY = STUDY


def mcfg() -> dict:
    return R._j(CFG)


def rp1() -> dict:
    return R._j(CFG1)["research_parameters"]


def s00_params() -> dict:
    return R._j(V2.V2 / "runs" / "s00" / "feb_s37" / "run.json")["params"]


def _git() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def ns(s: str) -> int:
    return int(HD.utc(s).timestamp()) * HD.NS


# ------------------------------------------------------------------------------------------- configs
def meta_cfg() -> dict:
    """v2 configuration with the inner split: training fragments cut at the inner end; block 'inner' (start = inner
    end) selects them and fixes the scaler range; outer months as blocks for their evaluation segments."""
    c = copy.deepcopy(V2.cfg())
    sp = mcfg()["split"]
    if c["research_parameters"]["train_start"] != sp["internal_start"]:
        raise RuntimeError("inner start differs from the v2 training start")
    c["research_parameters"]["fragment_cuts"] = [sp["internal_end"]]
    c["blocks"]["inner"] = {"start": sp["internal_end"], "end": sp["internal_end"]}
    for b, v in sp["outer_blocks"].items():
        c["blocks"][b] = dict(v)
    return c


def transfer_cfg() -> dict:
    c = copy.deepcopy(V2.cfg())
    rp = c["research_parameters"]
    rp["fragment_cuts"] = sorted(set(rp["fragment_cuts"]) | {"2026-06-01T00:00"})
    for b, v in mcfg()["transfer"]["new_blocks"].items():
        c["blocks"][b] = dict(v)
    return c


def plan() -> dict:
    return R._j(STUDY / "plan.json")


# ------------------------------------------------------------------------------------------- marks / classes
_MARK: dict = {}


def marks():
    """(t_ns, mark) of BTC asset_ctxs over the MIX range (+ 1 day each side)."""
    if "t" not in _MARK:
        import polars as pl
        sp = mcfg()["split"]["outer"]["mix"]
        a, b = HD.utc(sp["start"]) - dt.timedelta(days=1), HD.utc(sp["end"]) + dt.timedelta(days=1)
        files, d = [], a.date()
        while d <= b.date():
            p = rldata.MARKET_ROOT / "BTC" / "oracle" / f"asset_ctxs_{d:%Y%m%d}.parquet"
            if p.exists():
                files.append(p)
            d += dt.timedelta(days=1)
        f = (pl.scan_parquet(files).select(pl.col("time").dt.epoch("ns").alias("t"), "mark_px").drop_nulls()
             .sort("t").collect())
        _MARK["t"], _MARK["px"] = f["t"].to_numpy(), f["mark_px"].to_numpy().astype(np.float64)
    return _MARK["t"], _MARK["px"]


def move(t0: np.ndarray) -> np.ndarray:
    """r = ln(mark(t0 + 4 h) / mark(t0)), mark = last snapshot at or before the time."""
    t, px = marks()
    t0 = np.asarray(t0, np.int64)
    i0 = np.searchsorted(t, t0, side="right") - 1
    i1 = np.searchsorted(t, t0 + HOURS * 3600 * HD.NS, side="right") - 1
    if (i0 < 0).any():
        raise ValueError("mark before the range")
    return np.log(px[i1] / px[i0])


def classify(r: np.ndarray, tau: float) -> np.ndarray:
    """0 up, 1 down, 2 sideways."""
    return np.where(r >= tau, 0, np.where(r <= -tau, 1, 2)).astype(np.int64)


def pool_segments(c: dict, pool: str) -> list[dict]:
    out = []
    for b in mcfg()["split"]["outer"][pool]["blocks"]:
        out += [{**s, "block": b} for s in HD.segments(c, b)]
    return out


def mix_candidates(c: dict) -> list[dict]:
    rows = []
    ep = HOURS * 3600 * HD.NS
    for k, s in enumerate(pool_segments(c, "mix")):
        a, b = ns(s["start"]), ns(s["end"])
        t0 = np.arange(a, b - ep + 1, 3600 * HD.NS, dtype=np.int64)
        rows.append({"segment": s["name"], "seg_index": k, "block": s["block"], "t0": t0})
    return rows


# ------------------------------------------------------------------------------------------- freeze
def freeze() -> dict:
    import polars as pl
    from hlhist.io import atomic_write_parquet
    c, ct = meta_cfg(), transfer_cfg()
    frags = HD.train_fragments(c)
    inner = HD.block_fragments(c, frags, "inner")
    for f in frags:
        d = rldata.RL_ROOT / "fragments" / f["name"]
        if f["name"] in inner and not (d / "meta.json").exists():
            rldata.build_fragment(HD.utc(f["start"]), HD.utc(f["end"]), f["name"], daily=True)
    fr_meta = {f["name"]: {"start": f["start"], "end": f["end"], "sha256":
                           R._j(rldata.RL_ROOT / "fragments" / f["name"] / "meta.json")["sha256"]}
               for f in frags if f["name"] in inner}
    outer = {}
    for pool in CONDS:
        segs = pool_segments(c, pool)
        for s in segs:
            HD.build_eval_fragment(s)
        outer[pool] = [{**s, "fragment_sha256": R._j(rldata.RL_ROOT / "fragments" / s["name"] / "meta.json")["sha256"]}
                       for s in segs]
    # MIX stretch list + classes
    cand = mix_candidates(c)
    allr = np.concatenate([move(x["t0"]) for x in cand])
    tau = float(np.quantile(np.abs(allr), 1.0 / 3.0))
    tab = []
    for x in cand:
        r = move(x["t0"])
        g = classify(r, tau)
        for t0, rr, gg in zip(x["t0"], r, g):
            tab.append((x["segment"], x["seg_index"], x["block"], int(t0), float(rr), GROUPS[gg]))
    df = pl.DataFrame(tab, schema=["segment", "seg_index", "block", "t0_ns", "move", "group"], orient="row")
    df = df.with_columns(pl.from_epoch("t0_ns", time_unit="ns").dt.replace_time_zone("UTC").alias("t0_utc"))
    STUDY.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(df, STUDY / "mix_windows.parquet")
    REPORT.mkdir(parents=True, exist_ok=True)
    df.select(pl.col("t0_utc").dt.strftime("%Y-%m-%dT%H:%MZ"), "block", pl.col("move").round(6), "group").write_csv(
        REPORT / "mix_windows.csv")
    counts = {b: {g: int(((df["block"] == b) & (df["group"] == g)).sum()) for g in GROUPS}
              for b in mcfg()["split"]["outer"]["mix"]["blocks"]}
    # January (JAN pool) minute starts by class, for information only
    jseg = outer["jan"][0]
    jt = np.arange(ns(jseg["start"]), ns(jseg["end"]) - HOURS * 3600 * HD.NS + 1, 60 * HD.NS, dtype=np.int64)
    jg = classify(move(jt), tau)
    jan_counts = {g: int((jg == i).sum()) for i, g in enumerate(GROUPS)}
    # transfer: new blocks' fragments and evaluation segments; Feb / Apr fragment lists unchanged
    tfr = HD.train_fragments(ct)
    v2fr = HD.train_fragments(V2.cfg())
    for f in tfr:
        d = rldata.RL_ROOT / "fragments" / f["name"]
        if not (d / "meta.json").exists() and HD.utc(f["end"]) <= HD.utc("2026-07-01T00:00"):
            rldata.build_fragment(HD.utc(f["start"]), HD.utc(f["end"]), f["name"], daily=True)
    tseg = {}
    for b in BLOCKS:
        segs = HD.segments(ct, b)
        for s in segs:
            HD.build_eval_fragment(s)
        tseg[b] = [{**s, "fragment_sha256": R._j(rldata.RL_ROOT / "fragments" / s["name"] / "meta.json")["sha256"]}
                   for s in segs]
    p2 = R._j(V2.V2 / "plan.json")
    checks = {b: HD.block_fragments(ct, tfr, b) == HD.block_fragments(V2.cfg(), v2fr, b) for b in BLOCKS_CMP}
    checks["segments_equal_v2"] = {b: [{k: v for k, v in s.items() if k != "fragment_sha256"} for s in tseg[b]] ==
                                   [{k: v for k, v in s.items() if k not in ("fragment_sha256", "counts")}
                                    for s in p2["segments"][b]] for b in BLOCKS_CMP}
    p = {"schema": "rl-meta-reward-plan-2.0", "config": str(CFG).replace("\\", "/"), "config_sha256": R._sha_file(CFG),
         "pilot1_config_sha256": R._sha_file(CFG1), "pilot1_commit": "1898923",
         "base_plan": "data/rl/runs/window_hpo_v1/v2/plan.json", "base_plan_config_sha256": p2["config_sha256"],
         "features": p2["features"], "precision": p2["precision"], "s00_params": s00_params(),
         "pilot1_research_parameters": rp1(),
         "split": {**mcfg()["split"], "internal_fragments": fr_meta,
                   "internal_excluded_days": HD.excluded_days(mcfg()["split"]["internal_start"],
                                                              mcfg()["split"]["internal_end"]),
                   "outer_segments": outer},
         "classification": {"tau": tau, "rule": mcfg()["research_parameters"]["classification"],
                            "mix_candidates": int(df.height), "mix_counts_by_month": counts,
                            "mix_counts": {g: int((df["group"] == g).sum()) for g in GROUPS},
                            "jan_minute_starts_counts": jan_counts,
                            "list": "data/rl/runs/meta_reward_v2/mix_windows.parquet (reports/rl_meta_reward_v2/mix_windows.csv)",
                            "list_sha256": R._sha_file(STUDY / "mix_windows.parquet")},
         "budget": mcfg()["budget"], "research_parameters": mcfg()["research_parameters"],
         "transfer": {**mcfg()["transfer"], "segments": tseg,
                      "block_fragments": {b: HD.block_fragments(ct, tfr, b) for b in BLOCKS},
                      "checks": checks},
         "git_head": _git(), "frozen_utc": _now()}
    if not all(checks[b] for b in BLOCKS_CMP) or not all(checks["segments_equal_v2"].values()):
        raise RuntimeError(f"transfer Feb / Apr differ from v2: {checks}")
    dst = STUDY / "plan.json"
    if dst.exists():
        old = R._j(dst)
        skip = ("frozen_utc", "git_head")
        if {k: v for k, v in old.items() if k not in skip} != {k: v for k, v in p.items() if k not in skip}:
            raise RuntimeError("plan.json exists with different content")
        return old
    R._jw(p, dst)
    R._jw(p, REPORT / "plan.json")
    return p


# ------------------------------------------------------------------------------------------- runtime
def _trainer(c, seed: int, d: Path, mode: str, fs, X, **kw):
    from . import meta_reward as M
    return M.RewardTrainer(c, s00_params(), kw.pop("block", "inner"), seed, d, fs, X, threads=R.threads(),
                           micro=R.micro_for(s00_params()), device=R.device(), log=kw.pop("log", print),
                           precision=plan()["precision"]["mode"], reward_mode=mode, **kw)


def _visit_state(tr, core, base: int) -> dict:
    from . import env as E
    st = {"base": base, "ep": np.zeros(tr.B, np.int64),
          "acc": {"equity_delta_usd": 0.0, "fees_usd": 0.0, "liquidations": 0, "episodes_done": 0}}
    o = core.reset_masked([E.splitmix(base, i, 0) for i in range(tr.B)], [True] * tr.B)
    st["ep"][:] = 1
    st["td"] = tr.obs.td(o)
    return st


def _collect(tr, visit_seed: int, iters: int, log=print):
    import hlsim
    from . import env as E
    from .hpo_train import env_base_seed, visit_sequence
    out = []
    for v, frag, _ in visit_sequence(tr.frags, visit_seed, 1, iters, "lowdisc"):
        market, _m = E.make_market(frag)
        core = hlsim.HlEnv(market, tr.env_cfg, tr.B, tr.threads)
        out.append(tr._rollout(core, _visit_state(tr, core, env_base_seed(visit_seed, v))))
        log(json.dumps({"collect": frag, "visit_seed": visit_seed, "v": v}))
        del core, market
    return out


def _new_net(F: int, n_aux: int, device):
    import torch
    from . import meta_reward as M
    torch.manual_seed(int(rp1()["reward_net_seed"]))
    return M.RewardNet(F, n_aux, int(rp1()["reward_net_hidden"])).to(device)


# -------------------------------------------------------------------------------------------- init
def init(log=print) -> dict:
    """DeltaE initialisation exactly as pilot 1 (research_parameters.init of rl_meta_reward_v1), on the new inner
    fragments; shared by JAN and MIX."""
    import torch
    out_p = STUDY / "init" / "init.json"
    if out_p.exists():
        return R._j(out_p)
    ip = rp1()["init"]
    c = meta_cfg()
    (STUDY / "init").mkdir(parents=True, exist_ok=True)
    fs, X = R.block_table(c, "inner")
    t0 = time.perf_counter()
    xs, ys = [], []
    for s in ip["collector_seeds"]:
        tr = _trainer(c, int(s), STUDY / "init", "meta", fs, X, log=log)
        for b in _collect(tr, int(s), int(ip["iterations_per_collector"]), log=log):
            f = b.reshape(-1)
            xs.append((f["feat_idx"].clone(), f["aux"].clone()))
            ys.append(f["delta_usd"].clone())
        del tr
    t_col = time.perf_counter() - t0
    idx = torch.cat([a for a, _ in xs])
    aux = torch.cat([b for _, b in xs])
    y = torch.cat(ys).float()
    n = y.numel()
    g = torch.Generator(device="cpu").manual_seed(int(ip["split_seed"]))
    perm = torch.randperm(n, generator=g).to(y.device)
    nv = int(round(n * float(ip["validation_share"])))
    va, trn = perm[:nv], perm[nv:]
    net = _new_net(X.shape[1], aux.shape[1], X.device)
    with torch.no_grad():
        net.set_stats(torch.cat([X[idx[trn]], aux[trn]], 1), float(rp1()["input_sd_floor"]))
    opt = torch.optim.Adam(net.parameters(), lr=float(ip["lr"]))
    bs = int(ip["batch"])
    gs = torch.Generator(device="cpu").manual_seed(int(ip["split_seed"]) + 1)
    hist = []
    t1 = time.perf_counter()
    for ep in range(int(ip["epochs"])):
        p = trn[torch.randperm(trn.numel(), generator=gs).to(y.device)]
        tot = 0.0
        for s in range(0, p.numel(), bs):
            j = p[s:s + bs]
            loss = ((net(X[idx[j]], aux[j]) - y[j]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * j.numel()
        with torch.no_grad():
            pv = torch.cat([net(X[idx[va[s:s + 65536]]], aux[va[s:s + 65536]]) for s in range(0, nv, 65536)])
            mse = float(((pv - y[va]) ** 2).mean())
        hist.append({"epoch": ep + 1, "train_mse": tot / trn.numel(), "val_mse": mse,
                     "val_r2": 1.0 - mse / float(y[va].var())})
        log(json.dumps(hist[-1]))
    with torch.no_grad():
        pv = torch.cat([net(X[idx[va[s:s + 65536]]], aux[va[s:s + 65536]]) for s in range(0, nv, 65536)])
    res = {"used": True, "transitions": n, "validation": nv, "collector_seeds": ip["collector_seeds"],
           "iterations_per_collector": ip["iterations_per_collector"], "history": hist,
           "delta_usd": {"mean": float(y.mean()), "std": float(y.std())},
           "val_pred_std": float(pv.std()), "val_corr": float(torch.corrcoef(torch.stack([pv, y[va]]))[0, 1]),
           "collect_s": round(t_col, 1), "fit_s": round(time.perf_counter() - t1, 1),
           "n_inputs": int(X.shape[1] + aux.shape[1]), "n_aux": int(aux.shape[1]),
           "n_weights": int(sum(p.numel() for p in net.parameters())), "scaler_sha": R._FEAT.get("scaler_sha"),
           "finished_utc": _now()}
    torch.save({"state": net.state_dict(), "F": int(X.shape[1]), "n_aux": int(aux.shape[1]),
                "hidden": int(rp1()["reward_net_hidden"]), "scaler_sha": R._FEAT.get("scaler_sha")},
               STUDY / "init" / "reward_net_init.pt")
    R._jw(res, out_p)
    return res


# -------------------------------------------------------------------------------------------- outer pools
class Pool:
    """Outer accounts of one pool: one OuterSampler (engine batch) per evaluation segment. JAN: one batch of 1024
    (pilot-1 start rule); MIX: one batch of 256 per month segment (stratified starts)."""

    def __init__(self, c: dict, name: str, fs, dev, threads: int):
        from . import env as E
        from . import meta_reward as M
        from .hpo_train import Obs
        self.name = name
        pr = plan()
        self.rpo = pr["pilot1_research_parameters"]["outer"]
        env = dict(HD.env_config(c, "central")["env"])
        env["episode_len_ms"] = float(self.rpo["account_hours"]) * 3_600_000.0
        env["data_limit_continue"] = True
        self.env = env
        self.obs = Obs(env, fs, dev)
        self.tau = float(pr["classification"]["tau"])
        self.segs = pool_segments(c, name)
        n = int(self.rpo["accounts"])
        self.samplers = []
        if name == "jan":
            if len(self.segs) != 1:
                raise RuntimeError("JAN pool must be one segment")
            s = self.segs[0]
            market, _ = E.make_market(s["name"])
            self.samplers.append(M.OuterSampler(market, env, [(ns(s["start"]), ns(s["end"]))], n, threads, self.obs, dev))
        else:
            import polars as pl
            w = pl.read_parquet(STUDY / "mix_windows.parquet")
            if R._sha_file(STUDY / "mix_windows.parquet") != pr["classification"]["list_sha256"]:
                raise RuntimeError("MIX list changed")
            self.per = n // len(self.segs)
            if self.per * len(self.segs) != n:
                raise RuntimeError("accounts not divisible by the MIX segments")
            self.cand = []
            for k, s in enumerate(self.segs):
                market, _ = E.make_market(s["name"])
                self.samplers.append(M.OuterSampler(market, env, [(ns(s["start"]), ns(s["end"]))], self.per, threads,
                                                    self.obs, dev))
                ws = w.filter(pl.col("seg_index") == k)
                self.cand.append({g: ws.filter(pl.col("group") == g)["t0_ns"].to_numpy() for g in GROUPS})

    def starts(self, k: int, seed: int, run_index: int) -> list[np.ndarray]:
        st = int(self.rpo["start_seed"])
        if self.name == "jan":
            return [self.samplers[0].sample_starts(np.random.default_rng([st, k, seed]))]
        rng = np.random.default_rng([st, k, seed, 2])
        out = []
        base = self.per // 3
        extra = (k + run_index) % 3
        for cd in self.cand:
            parts = []
            for gi, g in enumerate(GROUPS):
                m = base + (1 if gi == extra else 0) + (self.per - 3 * base - 1 if gi == extra else 0)
                parts.append(cd[g][rng.integers(0, cd[g].size, m)])
            out.append(np.concatenate(parts))
        return out

    def run(self, anet, theta, dims, t0s: list[np.ndarray], ac) -> dict:
        import torch
        floor, e0 = float(self.env["min_equity_terminate_usd"]), float(self.env["equity0_usd"])
        parts = [s.run(anet, theta, dims, t, ac, floor, e0) for s, t in zip(self.samplers, t0s)]
        t0 = np.concatenate(t0s)
        out = {"store": {k: torch.cat([p["store"][k] for p in parts], 0) for k in parts[0]["store"]}}
        for k in ("alive", "dlog", "result", "exhausted", "fees", "turnover", "equity_end"):
            out[k] = np.concatenate([p[k] for p in parts], 0)
        out["t0"] = t0
        out["group"] = classify(move(t0), self.tau)
        return out


def group_stats(roll: dict, prefix: str = "") -> dict:
    out = {}
    e0 = 100.0
    for gi, g in enumerate(GROUPS + ("all",)):
        m = roll["group"] == gi if g != "all" else np.ones(roll["result"].size, bool)
        if not m.any():
            out[f"{prefix}{g}"] = {"n": 0}
            continue
        out[f"{prefix}{g}"] = {"n": int(m.sum()), "result_mean": float(roll["result"][m].mean()),
                               "pnl_mean_usd": float((roll["equity_end"][m] - e0).mean()),
                               "fees_mean_usd": float(roll["fees"][m].mean()),
                               "turnover_mean_usd": float(roll["turnover"][m].mean()),
                               "exhausted_share": float(roll["exhausted"][m].mean())}
    return out


# -------------------------------------------------------------------------------------------- meta
class Meta:
    def __init__(self, cond: str, log=print):
        import torch
        from . import meta_reward as M
        if cond not in CONDS:
            raise ValueError(cond)
        self.cond, self.M, self.log, self.torch = cond, M, log, torch
        self.dir = STUDY / f"meta_{cond}"
        self.c = meta_cfg()
        self.fs, self.X = R.block_table(self.c, "inner")
        self.dev = self.X.device
        self.rpm = plan()["pilot1_research_parameters"]
        self.trs = []
        for s in self.rpm["meta_seeds"]:
            d = self.dir / f"run_s{s}"
            d.mkdir(parents=True, exist_ok=True)
            self.trs.append(_trainer(self.c, int(s), d, "meta", self.fs, self.X, log=log))
        self.dims = self.trs[0].dims
        ck = torch.load(STUDY / "init" / "reward_net_init.pt", map_location="cpu", weights_only=False)
        if ck["scaler_sha"] != R._FEAT.get("scaler_sha"):
            raise RuntimeError("reward network scaler differs from the inner table")
        self.net = _new_net(ck["F"], ck["n_aux"], self.dev)
        self.net.load_state_dict(ck["state"])
        self.phi = list(self.net.parameters())
        self.opt = torch.optim.Adam(self.phi, lr=float(self.rpm["meta_lr"]))
        self.round = 0
        self.pool = Pool(self.c, cond, self.fs, self.dev, R.threads())
        self.state_p = self.dir / "state.pt"
        self.alpha = None
        cal = self.dir / "calibration.json"
        if cal.exists():
            self.alpha = float(R._j(cal)["alpha"])
        if self.state_p.exists():
            self._load()

    def _save(self):
        torch = self.torch
        st = {"round": self.round, "net": self.net.state_dict(), "opt": self.opt.state_dict(),
              "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
              "trainers": [{"actor": t.actor.state_dict(), "critic": t.critic.state_dict(), "opt": t.opt.state_dict(),
                            "it": t.it, "decisions": t.decisions, "visit": t.visit, "micro": t.micro}
                           for t in self.trs]}
        tmp = self.state_p.with_suffix(".tmp")
        torch.save(st, tmp)
        tmp.replace(self.state_p)
        torch.save(self.net.state_dict(), self.dir / "phi" / f"phi_{self.round:03d}.pt")

    def _load(self):
        torch = self.torch
        st = torch.load(self.state_p, map_location="cpu", weights_only=False)
        self.round = st["round"]
        self.net.load_state_dict(st["net"])
        self.opt.load_state_dict(st["opt"])
        torch.set_rng_state(st["rng_cpu"])
        torch.cuda.set_rng_state(st["rng_cuda"])
        for t, s in zip(self.trs, st["trainers"]):
            t.actor.load_state_dict(s["actor"])
            t.critic.load_state_dict(s["critic"])
            t.opt.load_state_dict(s["opt"])
            t.it, t.decisions, t.visit, t.micro = s["it"], s["decisions"], s["visit"], s["micro"]
        self.log(json.dumps({"resumed_meta_round": self.round}))

    def _save_actor(self, tr, k: int):
        self.torch.save(tr.actor.state_dict(), self.dir / "actors" / f"s{tr.seed}_it{k:03d}.pt")

    def _inner(self, tr, k: int):
        import hlsim
        from . import env as E
        from .hpo_train import env_base_seed, visit_sequence
        seq = visit_sequence(tr.frags, tr.seed, 1, int(plan()["budget"]["meta_updates_per_run"]), "lowdisc")
        v, frag, _ = seq[k]
        market, _m = E.make_market(frag)
        core = hlsim.HlEnv(market, tr.env_cfg, tr.B, tr.threads)
        b = tr._rollout(core, _visit_state(tr, core, env_base_seed(tr.seed, v)))
        del core, market
        return b, v, frag

    def _rewards(self, b, grad: bool):
        torch = self.torch
        f = b.reshape(-1)
        with torch.set_grad_enabled(grad):
            r = torch.cat([self.net(self.X[f["feat_idx"][s:s + 65536]], f["aux"][s:s + 65536])
                           for s in range(0, f.shape[0], 65536)])
        return r.reshape(b.shape)

    def _adv_std(self, b, r):
        from torchrl.objectives.ppo import _standardize
        tr = self.trs[0]
        adv, _ = self.M.gae(r, b["state_value"].squeeze(-1).float(), b["next", "state_value"].squeeze(-1).float(),
                            b["done"].squeeze(-1), b["terminated"].squeeze(-1), float(tr.p["gamma"]),
                            float(tr.ppo["lmbda"]))
        return _standardize(adv.reshape(-1))

    def _calibrate(self, batches) -> float:
        """Pilot-1 alpha rule on the round-0 inner batch with the initialised network (real state restored)."""
        torch, M = self.torch, self.M
        rec = []
        for tr, b in zip(self.trs, batches):
            snap = (copy.deepcopy(tr.actor.state_dict()), copy.deepcopy(tr.critic.state_dict()),
                    copy.deepcopy(tr.opt.state_dict()), torch.get_rng_state(), torch.cuda.get_rng_state(), tr.micro)
            bb = b.clone()
            with torch.no_grad():
                tr.set_rewards(bb, self._rewards(bb, False))
            tr.advantages(bb)
            before = {k: p.detach().clone() for k, p in M.actor_net(tr.actor).named_parameters()}
            tr._update(bb.reshape(-1))
            disp = float(torch.sqrt(sum(((p.detach() - before[k]) ** 2).sum()
                                        for k, p in M.actor_net(tr.actor).named_parameters())))
            tr.actor.load_state_dict(snap[0])
            tr.critic.load_state_dict(snap[1])
            tr.opt.load_state_dict(snap[2])
            torch.set_rng_state(snap[3])
            torch.cuda.set_rng_state(snap[4])
            tr.micro = snap[5]
            with torch.no_grad():
                r = self._rewards(b, False)
            _, info = M.trial_step(M.actor_net(tr.actor), b.reshape(-1), self._adv_std(b, r), 1.0,
                                   float(tr.p["entropy_coeff"]), self.dims, create_graph=False)
            rec.append({"seed": tr.seed, "ppo_iteration_actor_displacement": disp,
                        "trial_grad_norm": info["trial_grad_norm"], "ratio": disp / info["trial_grad_norm"]})
        alpha = float(np.mean([x["ratio"] for x in rec]))
        R._jw({"alpha": alpha, "per_run": rec, "rule": self.rpm["trial_step"]["alpha_rule"], "fixed_utc": _now()},
              self.dir / "calibration.json")
        self.log(json.dumps({"alpha": alpha, "per_run": rec}))
        return alpha

    def run(self):
        torch, M = self.torch, self.M
        n_rounds = int(plan()["budget"]["meta_updates_per_run"])
        for sub in ("phi", "actors"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        if self.round == 0 and not (self.dir / "phi" / "phi_000.pt").exists():
            torch.save(self.net.state_dict(), self.dir / "phi" / "phi_000.pt")
        while self.round < n_rounds:
            k = self.round
            t_round = time.perf_counter()
            batches, info = [], []
            for tr in self.trs:
                self._save_actor(tr, k)
                t0 = time.perf_counter()
                b, v, frag = self._inner(tr, k)
                batches.append(b)
                info.append({"seed": tr.seed, "visit": v, "fragment": frag, "inner_s": time.perf_counter() - t0})
            if self.alpha is None:
                self.alpha = self._calibrate(batches)
            grads = []
            for ri, (tr, b, inf) in enumerate(zip(self.trs, batches, info)):
                t0 = time.perf_counter()
                t0s = self.pool.starts(k, tr.seed, ri)
                anet = M.actor_net(tr.actor)
                tm = {}

                def outer_fn(theta, anet=anet, t0s=t0s, tr=tr):
                    tm["t1"] = time.perf_counter()
                    ro = self.pool.run(anet, theta, self.dims, t0s, tr._ac)
                    tm["t2"] = time.perf_counter()
                    tm["roll"] = ro
                    return ro

                f = b.reshape(-1)
                mg, r, roll, ti = M.meta_gradient(
                    self.net, self.X[f["feat_idx"]], f["aux"], b.shape, b["state_value"].squeeze(-1).float(),
                    b["next", "state_value"].squeeze(-1).float(), b["done"].squeeze(-1), b["terminated"].squeeze(-1),
                    float(tr.p["gamma"]), float(tr.ppo["lmbda"]), anet, f, self.alpha, float(tr.p["entropy_coeff"]),
                    self.dims, outer_fn, int(self.rpm["outer"]["logprob_chunk"]))
                t3 = time.perf_counter()
                grads.append(mg)
                rd = r.reshape(-1)
                de = b["delta_usd"].reshape(-1)
                res = roll["result"]
                inf.update({
                    "outer_result_mean": float(res.mean()), "outer_result_std": float(res.std()),
                    "outer_exhausted_share": float(roll["exhausted"].mean()),
                    "outer_fees_mean_usd": float(roll["fees"].mean()),
                    "outer_turnover_mean_usd": float(roll["turnover"].mean()),
                    "outer_accounts": int(res.size), "outer_decisions": int(roll["alive"].sum()),
                    "outer_by_group": group_stats(roll),
                    "reward_mean": float(rd.mean()), "reward_std": float(rd.std()), "reward_abs_mean": float(rd.abs().mean()),
                    "reward_p01": float(rd.quantile(0.01)), "reward_p99": float(rd.quantile(0.99)),
                    "reward_corr_delta_usd": float(torch.corrcoef(torch.stack([rd, de]))[0, 1]),
                    "inner_delta_usd_mean": float(de.mean()),
                    "meta_grad_norm_run": float(torch.sqrt(sum((x ** 2).sum() for x in mg))),
                    **ti, "trial_s": tm["t1"] - t0, "outer_s": tm["t2"] - tm["t1"], "meta_backward_s": t3 - tm["t2"]})
                del roll, r, f
            mean_g = [torch.stack([gg[i] for gg in grads]).mean(0) for i in range(len(self.phi))]
            gnorm = float(torch.sqrt(sum((x ** 2).sum() for x in mean_g)))
            self.opt.zero_grad(set_to_none=True)
            for p, x in zip(self.phi, mean_g):
                p.grad = -x
            phi_before = [p.detach().clone() for p in self.phi]
            self.opt.step()
            dphi = float(torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in zip(self.phi, phi_before))))
            for tr, b, inf in zip(self.trs, batches, info):
                t0 = time.perf_counter()
                with torch.no_grad():
                    tr.set_rewards(b, self._rewards(b, False))
                tr.advantages(b)
                flat = b.reshape(-1)
                from .train import explained_variance
                ev = explained_variance(flat["value_target"], flat["state_value"])
                upd = tr._update(flat)
                tr.it += 1
                tr.decisions += flat.shape[0]
                tr.visit = inf["visit"] + 1
                inf.update({"ppo_s": time.perf_counter() - t0, "explained_variance_pre": ev,
                            **{f"ppo_{a}": float(v) for a, v in upd.items()}, "iteration": tr.it,
                            "decisions": tr.decisions})
            row = {"round": k, "cond": self.cond, "alpha": self.alpha, "meta_grad_norm": gnorm, "phi_step_norm": dphi,
                   "phi_norm": float(torch.sqrt(sum((p.detach() ** 2).sum() for p in self.phi))),
                   "reconstruction_loss_terms": 0, "runs": info, "round_s": time.perf_counter() - t_round,
                   "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30, "utc": _now()}
            self.round += 1
            self._save()
            with open(self.dir / "rounds.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            self.log(json.dumps({"cond": self.cond, "round": k, "meta_grad_norm": round(gnorm, 6),
                                 "outer": [round(x["outer_result_mean"], 5) for x in info],
                                 "reward_corr_dE": [round(x["reward_corr_delta_usd"], 3) for x in info],
                                 "round_s": round(row["round_s"], 1)}))
        for tr in self.trs:
            self._save_actor(tr, n_rounds)
            tr.save(tr.out / f"ckpt_{tr.it:04d}.pt", resumable=False)


def meta(cond: str, log=print):
    if not (STUDY / "init" / "init.json").exists():
        raise RuntimeError("run init first")
    if (STUDY / "reward_nets_frozen.json").exists():
        raise RuntimeError("networks already frozen")
    Meta(cond, log=log).run()


# -------------------------------------------------------------------------------------------- DeltaE control
def control(log=print) -> dict:
    import torch
    c = meta_cfg()
    fs, X = R.block_table(c, "inner")
    n = int(plan()["budget"]["delta_e_control_iterations"])
    out = {}
    for s in plan()["pilot1_research_parameters"]["meta_seeds"]:
        d = STUDY / "control_delta_usd" / f"run_s{s}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "actors").mkdir(exist_ok=True)
        rp_ = d / "run.json"
        if rp_.exists() and R._j(rp_).get("done"):
            out[str(s)] = R._j(rp_)
            continue
        tr = _trainer(c, int(s), d, "delta_usd", fs, X, log=log)
        torch.save(tr.actor.state_dict(), d / "actors" / f"s{s}_it000.pt")
        t0 = time.perf_counter()
        recs = tr.train(n, list(range(1, n + 1)), ckpt_name=lambda it: f"ckpt_{it:04d}.pt")
        for r in recs:
            st = torch.load(d / r["path"], map_location="cpu", weights_only=False)
            torch.save(st["actor"], d / "actors" / f"s{s}_it{r['iteration']:03d}.pt")
            if r["iteration"] != n:
                (d / r["path"]).unlink()
        import polars as pl
        from hlhist.io import atomic_write_parquet
        atomic_write_parquet(pl.DataFrame(tr.metrics), d / f"metrics_{tr.it:04d}.parquet")
        rec = {"seed": s, "iterations": tr.it, "decisions": tr.decisions, "wall_s": round(time.perf_counter() - t0, 1),
               "scaler_sha": R._FEAT.get("scaler_sha"), "fragments": [m["fragment"] for m in tr.metrics], "done": True}
        R._jw(rec, rp_)
        out[str(s)] = rec
        del tr
    return out


# -------------------------------------------------------------------------------------------- checkpoint eval
def actor_dir(cond: str, seed: int) -> Path:
    return (STUDY / "control_delta_usd" / f"run_s{seed}" / "actors") if cond == "delta_usd" else \
        (STUDY / f"meta_{cond}" / "actors")


def ckeval(worker=None, log=print):
    """Real actors of JAN, MIX and the DeltaE control at iterations 0..49 on the round-k start sets of both pools."""
    import polars as pl
    import torch
    from hlhist.io import atomic_write_parquet
    from . import meta_reward as M
    c = meta_cfg()
    fs, X = R.block_table(c, "inner")
    dev = X.device
    pools = {p: Pool(c, p, fs, dev, R.threads()) for p in CONDS}
    seeds = plan()["pilot1_research_parameters"]["meta_seeds"]
    n = int(plan()["budget"]["meta_updates_per_run"])
    tasks = [(cond, s) for cond in ("jan", "mix", "delta_usd") for s in seeds]
    k_, w_ = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, (cond, s) in enumerate(tasks):
        if i % w_ != k_:
            continue
        dst = STUDY / "ckeval" / f"{cond}_s{s}.parquet"
        if dst.exists():
            continue
        tr = _trainer(c, int(s), STUDY / "ckeval", "delta_usd", fs, X, log=log)
        ri = seeds.index(s)
        rows = []
        for it in range(n + 1):
            p = actor_dir(cond, s) / f"s{s}_it{it:03d}.pt"
            tr.actor.load_state_dict(torch.load(p, map_location="cpu", weights_only=False))
            anet = M.actor_net(tr.actor)
            theta = {k: v.detach() for k, v in anet.named_parameters()}
            for pi, (pn, pool) in enumerate(pools.items()):
                torch.manual_seed(int(np.random.default_rng([7001, it, s, pi]).integers(0, 2**62)))
                ro = pool.run(anet, theta, tr.dims, pool.starts(it, s, ri), tr._ac)
                rows.append(pl.DataFrame({"cond": cond, "seed": s, "iteration": it, "pool": pn,
                                          "t0_ns": ro["t0"], "group": [GROUPS[g] for g in ro["group"]],
                                          "result": ro["result"], "pnl_usd": ro["equity_end"] - 100.0,
                                          "fees_usd": ro["fees"], "turnover_usd": ro["turnover"],
                                          "exhausted": ro["exhausted"]}))
            log(json.dumps({"ckeval": cond, "seed": s, "it": it,
                            "mean": [round(float(r["result"].mean()), 5) for r in rows[-2:]]}))
        atomic_write_parquet(pl.concat(rows), dst)
        del tr


# -------------------------------------------------------------------------------------------- freeze nets
def freeze_nets() -> dict:
    import torch
    p = STUDY / "reward_nets_frozen.json"
    if p.exists():
        return R._j(p)
    n = int(plan()["budget"]["meta_updates_per_run"])
    ck = torch.load(STUDY / "init" / "reward_net_init.pt", map_location="cpu", weights_only=False)
    rec = {"frozen_before_transfer": True, "frozen_utc": _now(), "git_head": _git(), "meta_rounds": n,
           "scaler_sha": ck["scaler_sha"], "nets": {}}
    for cond in CONDS:
        st = torch.load(STUDY / f"meta_{cond}" / "state.pt", map_location="cpu", weights_only=False)
        if st["round"] != n:
            raise RuntimeError(f"{cond}: meta at round {st['round']} / {n}")
        dst = STUDY / f"reward_net_{cond}.pt"
        torch.save({"state": st["net"], "F": ck["F"], "n_aux": ck["n_aux"], "hidden": ck["hidden"],
                    "scaler_sha": ck["scaler_sha"], "meta_rounds": n, "cond": cond}, dst)
        rec["nets"][cond] = {"path": f"data/rl/runs/meta_reward_v2/reward_net_{cond}.pt", "sha256": R._sha_file(dst)}
        REPORT.mkdir(parents=True, exist_ok=True)
        (REPORT / f"reward_net_{cond}.pt").write_bytes(dst.read_bytes())
    R._jw(rec, p)
    R._jw(rec, REPORT / "reward_nets_frozen.json")
    return rec


# -------------------------------------------------------------------------------------------- transfer
def transfer_tasks():
    out = []
    for m in REWARDS:
        for b in BLOCKS:
            if m in ("delta_usd", "log_return") and b in BLOCKS_CMP:
                continue
            for s in SEEDS:
                out.append((m, b, s))
    return out


def tdir(mode: str, block: str, seed: int) -> Path:
    if block in BLOCKS_CMP and mode == "delta_usd":
        return S00B / "runs" / "s00" / f"{block}_s{seed}"
    if block in BLOCKS_CMP and mode == "log_return":
        return P1 / "transfer" / "log_return" / f"{block}_s{seed}"
    return STUDY / "transfer" / mode / f"{block}_s{seed}"


def reward_table(fs):
    import torch
    sp = mcfg()["split"]
    pp = fs.fit_scaler(HD.utc(sp["internal_start"]), HD.utc(sp["internal_end"]))
    return pp["sha"], torch.from_numpy(fs.standardised(pp)).to(R.device())


def run_transfer(mode: str, block: str, seed: int, log=print) -> dict:
    import torch
    from . import meta_reward as M
    c = transfer_cfg()
    params = s00_params()
    its = plan()["transfer"]["checkpoints"]
    d = tdir(mode, block, seed)
    if not str(d).startswith(str(STUDY)):
        raise RuntimeError("reused run")
    d.mkdir(parents=True, exist_ok=True)
    rp_ = d / "run.json"
    rec = R._j(rp_) if rp_.exists() else {"params": params, "block": block, "seed": seed, "reward": mode,
                                           "checkpoints": {}, "evals": {}}
    missing = [i for i in its if str(i) not in rec["checkpoints"]]
    if missing:
        fs, X = R.block_table(c, block)
        kw = {}
        tm = mode
        if mode in CONDS:
            fr = R._j(STUDY / "reward_nets_frozen.json")["nets"][mode]
            pth = STUDY / f"reward_net_{mode}.pt"
            if R._sha_file(pth) != fr["sha256"]:
                raise RuntimeError("frozen reward network changed")
            ck = torch.load(pth, map_location="cpu", weights_only=False)
            sha, XR = reward_table(fs)
            if sha != ck["scaler_sha"]:
                raise RuntimeError("reward scaler mismatch")
            net = M.RewardNet(ck["F"], ck["n_aux"], ck["hidden"]).to(R.device())
            net.load_state_dict(ck["state"])
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            kw = {"reward_net": net, "reward_table": XR}
            rec["reward_net_sha256"] = fr["sha256"]
            tm = "net"
        tr = M.RewardTrainer(c, params, block, seed, d, fs, X, threads=R.threads(), micro=R.micro_for(params),
                             device=R.device(), log=log, precision=plan()["precision"]["mode"], reward_mode=tm, **kw)
        own = sorted((int(k) for k, v in rec["checkpoints"].items() if v["resumable"]), reverse=True)
        if own:
            tr.load(d / rec["checkpoints"][str(own[0])]["path"])
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        recs = tr.train(its[-1], [i for i in its if i > tr.it])
        for r in recs:
            rec["checkpoints"][str(r["iteration"])] = r
        import polars as pl
        from hlhist.io import atomic_write_parquet
        if tr.metrics:
            atomic_write_parquet(pl.DataFrame(tr.metrics), d / f"metrics_{tr.it:04d}.parquet")
        rec.setdefault("train", []).append({"to_iteration": tr.it, "decisions": tr.decisions,
                                            "wall_s": round(time.perf_counter() - t0, 1), "micro_final": tr.micro,
                                            "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
                                            "scaler_sha": R._FEAT.get("scaler_sha"),
                                            "fragments": len(tr.frags)})
        R._jw(rec, rp_)
        del tr, kw
        torch.cuda.empty_cache()
    for i in its:
        if str(i) in rec["evals"]:
            continue
        rec["evals"][str(i)] = R.evaluate_ckpt(c, block, d / rec["checkpoints"][str(i)]["path"], "central",
                                               d / f"eval_{i:04d}_central.npz")
        R._jw(rec, rp_)
        log(json.dumps({"transfer": f"{mode}/{block}_s{seed}", "ckpt": i, "score": rec["evals"][str(i)]["score"],
                        "pnl_usd": rec["evals"][str(i)]["pnl_usd"]}))
    return rec


def transfer(worker=None, log=print):
    if not (STUDY / "reward_nets_frozen.json").exists():
        raise RuntimeError("freeze the reward networks first")
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, (m, b, s) in enumerate(transfer_tasks()):
        if i % n == k:
            run_transfer(m, b, s, log=log)


# -------------------------------------------------------------------------------------------- replays
XFIELDS = ("pos_before", "mark_after", "sl_active", "tp_active", "lev_after", "act_fill_notional")


def _fields():
    from . import hpo_eval as EV
    return tuple(dict.fromkeys(EV.FIELDS + XFIELDS))


def _exposure(rec: dict, i: int, last: int) -> dict:
    pos, mk, eq = rec["pos_after"][i, :last + 1], rec["mark_after"][i, :last + 1], rec["equity_after"][i, :last + 1]
    notional = pos / SZ_SCALE * mk
    ex = notional / np.maximum(eq, 1e-9)
    return {"exposure_mean_signed": float(ex.mean()), "exposure_mean_abs": float(np.abs(ex).mean()),
            "notional_mean_signed_usd": float(notional.mean()), "share_long": float((pos > 0).mean()),
            "share_short": float((pos < 0).mean())}


def _summ(rec, env_cfg, seg) -> list[dict]:
    from . import hpo_eval as EV
    P = rec["equity_after"].shape[0]
    term = rec["terminated"].astype(bool)
    lasts = [int(term[i].argmax()) if term[i].any() else rec["equity_after"].shape[1] - 1 for i in range(P)]
    s = EV.summarise_segment({k: v.copy() for k, v in rec.items()}, env_cfg, seg)["per_policy"]
    out = []
    for i in range(P):
        x = {k: v for k, v in s[i].items() if k != "equity_curve"}
        x.update(_exposure(rec, i, lasts[i]))
        out.append(x)
    return out


def hold_first_segment(cfg: dict, seg: dict, actor, fs, threads: int, device) -> dict:
    """Slot 0 = policy; slot 1 = policy until its first fill from a flat position (SL / TP elements = keep before and
    at the entry), then noop with the leverage kept and SL / TP cancelled if active."""
    import hlsim
    import torch
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from . import env as E
    from . import hpo_eval as EV
    from .hpo_train import Obs
    env_cfg = EV.segment_env_cfg(cfg, seg, "central")
    market, _ = E.make_market(seg["name"])
    core = hlsim.HlEnv(market, env_cfg, 2, threads)
    obs = Obs(env_cfg, fs, device)
    out = core.reset_at([ns(seg["start"])] * 2)
    n_steps = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
    F = _fields()
    rec = {k: np.zeros((2, n_steps), np.float64) for k in F}
    acts_rec = np.zeros((2, n_steps, 4), np.int64)
    levs = [float(x) for x in env_cfg["leverages"]]
    entered, entry = False, None
    with torch.no_grad():
        for k in range(n_steps):
            td = obs.td(out)
            acts = np.zeros((2, 4), np.int64)
            a = np.zeros((2, 4), np.int64)
            with set_exploration_type(ExplorationType.DETERMINISTIC):     # one slot at a time, as hpo_eval
                for i in ((0, 1) if not entered else (0,)):
                    a[i] = actor(td[i:i + 1].clone(False))["action"].cpu().numpy()[0]
            acts[0] = a[0]
            if not entered:
                acts[1] = a[1]
                acts[1, 2] = acts[1, 3] = 0
            else:
                lv = float(rec["lev_after"][1, k - 1])
                li = int(np.argmin([abs(x - lv) for x in levs]))
                acts[1] = [0, li, 1 if rec["sl_active"][1, k - 1] else 0, 1 if rec["tp_active"][1, k - 1] else 0]
            acts_rec[:, k] = acts
            out = core.step(np.ascontiguousarray(acts))
            for f in F:
                rec[f][:, k] = np.asarray(out[f], np.float64)
            if not entered and rec["pos_before"][1, k] == 0 and rec["pos_after"][1, k] != 0:
                entered = True
                entry = {"step": k, "t_utc": (HD.utc(seg["start"]) + dt.timedelta(minutes=k + 1)).isoformat(),
                         "side": int(np.sign(rec["pos_after"][1, k])), "order": int(acts[1, 0]),
                         "leverage": float(rec["lev_after"][1, k]),
                         "notional_usd": float(rec["pos_after"][1, k] / SZ_SCALE * rec["mark_after"][1, k]),
                         "policy_action": [int(x) for x in a[1]],
                         "policy_sets_sl_tp_at_entry": bool(a[1, 2] > 1 or a[1, 3] > 1)}
            if (np.asarray(out["terminated"]) | np.asarray(out["truncated"])).all():
                rec = {f: v[:, :k + 1] for f, v in rec.items()}
                acts_rec = acts_rec[:, :k + 1]
                break
    s = _summ(rec, env_cfg, seg)
    same = None
    if entry is not None:
        j = entry["step"]
        same = bool(np.array_equal(rec["equity_after"][0, :j + 1], rec["equity_after"][1, :j + 1]) and
                    np.array_equal(rec["pos_after"][0, :j + 1], rec["pos_after"][1, :j + 1]))
    return {"policy": s[0], "hold_first": s[1], "entry": entry, "paired_identical_to_entry": same}


def baselines_segment(cfg: dict, seg: dict, fs, threads: int, device) -> dict:
    import hlsim
    from . import env as E
    from . import hpo_eval as EV
    env_cfg = EV.segment_env_cfg(cfg, seg, "central")
    market, _ = E.make_market(seg["name"])
    core = hlsim.HlEnv(market, env_cfg, 3, threads)
    out = core.reset_at([ns(seg["start"])] * 3)
    n_steps = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
    F = _fields()
    rec = {k: np.zeros((3, n_steps), np.float64) for k in F}
    nf = len(env_cfg["size_fracs"])
    full = env_cfg["size_fracs"].index(1.0)
    first = np.array([[0, 0, 0, 0], [2 + full, 0, 0, 0], [2 + nf + full, 0, 0, 0]], np.int64)
    for k in range(n_steps):
        out = core.step(np.ascontiguousarray(first if k == 0 else np.zeros((3, 4), np.int64)))
        for f in F:
            rec[f][:, k] = np.asarray(out[f], np.float64)
        if (np.asarray(out["terminated"]) | np.asarray(out["truncated"])).all():
            rec = {f: v[:, :k + 1] for f, v in rec.items()}
            break
    s = _summ(rec, env_cfg, seg)
    for i in (1, 2):
        s[i]["entry_notional_usd"] = float(rec["act_fill_notional"][i, 0])
        s[i]["entry_filled"] = bool(rec["pos_after"][i, 0] != 0)
    return {"flat": s[0], "long": s[1], "short": s[2]}


def _block_result(segs: list[dict], env) -> dict:
    from . import hpo_eval as EV
    sc = EV.block_score(segs, float(env["min_equity_terminate_usd"]), float(env["equity0_usd"]))
    days = sum(s["days"] for s in segs)
    w = [s["steps"] for s in segs]
    return {"score": sc, "pnl_usd": sum(s["pnl_usd"] for s in segs), "fees_usd": sum(s["fees_usd"] for s in segs),
            "turnover_usd": sum(s["turnover_usd"] for s in segs), "funding_usd": sum(s["funding_usd"] for s in segs),
            "exhausted": any(s["exhausted"] for s in segs), "liquidations": sum(s["liquidations"] for s in segs),
            "exposure_mean_signed": float(np.average([s["exposure_mean_signed"] for s in segs], weights=w)),
            "exposure_mean_abs": float(np.average([s["exposure_mean_abs"] for s in segs], weights=w)),
            "notional_mean_signed_usd": float(np.average([s["notional_mean_signed_usd"] for s in segs], weights=w)),
            "days": days, "segments": segs}


def replay_agent(cfg: dict, block: str, ckpt: Path, stored: dict | None, log=print) -> dict:
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    fs, X = R.block_table(cfg, block)
    actor, _ = load_eval_actor(ckpt, HM.FeatureWindow(X), R.device())
    env = HD.env_config(cfg, "central")["env"]
    pol, hold, entries, same = [], [], [], []
    for seg in HD.segments(cfg, block):
        r = hold_first_segment(cfg, seg, actor, fs, R.threads(), R.device())
        pol.append(r["policy"])
        hold.append(r["hold_first"])
        entries.append(r["entry"])
        same.append(r["paired_identical_to_entry"])
    out = {"policy": _block_result(pol, env), "hold_first": _block_result(hold, env), "entries": entries,
           "paired_identical_to_entry": same, "ckpt": str(ckpt).replace("\\", "/"), "ckpt_sha256": R._sha_file(ckpt)}
    if stored is not None:
        out["reproduces_stored_eval"] = bool(abs(out["policy"]["pnl_usd"] - stored["pnl_usd"]) < 1e-6 and
                                             abs(out["policy"]["score"] - stored["score"]) < 1e-9)
    out["policy_minus_hold_pnl_usd"] = out["policy"]["pnl_usd"] - out["hold_first"]["pnl_usd"]
    out["policy_minus_hold_score"] = out["policy"]["score"] - out["hold_first"]["score"]
    return out


def hold_first_v1(log=print) -> dict:
    """Step 1: pilot-1 frozen-network policies at 98 iterations (Feb / Apr x 37 / 38)."""
    dst = STUDY / "hold_first_v1.json"
    if dst.exists():
        return R._j(dst)
    c = V2.cfg()
    out = {}
    for b in BLOCKS_CMP:
        for s in SEEDS:
            d = P1 / "transfer" / "net" / f"{b}_s{s}"
            rec = R._j(d / "run.json")
            out[f"{b}_s{s}"] = replay_agent(c, b, d / rec["checkpoints"]["98"]["path"], rec["evals"]["98"], log=log)
            r = out[f"{b}_s{s}"]
            log(json.dumps({"hold_first_v1": f"{b}_s{s}", "policy_pnl": round(r["policy"]["pnl_usd"], 4),
                            "hold_pnl": round(r["hold_first"]["pnl_usd"], 4), "repro": r.get("reproduces_stored_eval")}))
    STUDY.mkdir(parents=True, exist_ok=True)
    R._jw(out, dst)
    R._jw(out, REPORT / "hold_first_v1.json")
    return out


def replay(worker=None, log=print):
    c = transfer_cfg()
    k_, n_ = (0, 1) if worker is None else map(int, worker.split("/"))
    tasks = [("baselines", b, 0) for b in BLOCKS] + [(m, b, s) for m in REWARDS for b in BLOCKS for s in SEEDS]
    for i, (m, b, s) in enumerate(tasks):
        if i % n_ != k_:
            continue
        if m == "baselines":
            dst = STUDY / "replay" / f"baselines_{b}.json"
            if dst.exists():
                continue
            fs, X = R.block_table(c, b)
            env = HD.env_config(c, "central")["env"]
            segs = [baselines_segment(c, seg, fs, R.threads(), R.device()) for seg in HD.segments(c, b)]
            R._jw({x: _block_result([sg[x] for sg in segs], env) for x in ("flat", "long", "short")}, dst)
            continue
        dst = STUDY / "replay" / m / f"{b}_s{s}.json"
        if dst.exists():
            continue
        d = tdir(m, b, s)
        rec = R._j(d / "run.json")
        r = replay_agent(c, b, d / rec["checkpoints"]["98"]["path"], rec["evals"]["98"], log=log)
        R._jw(r, dst)
        log(json.dumps({"replay": f"{m}/{b}_s{s}", "repro": r.get("reproduces_stored_eval"),
                        "policy_minus_hold": round(r["policy_minus_hold_pnl_usd"], 3)}))


# -------------------------------------------------------------------------------------------- table
def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "segments"}


def meta_summary() -> dict:
    import polars as pl
    out = {}
    for cond in CONDS:
        rows = [json.loads(x) for x in (STUDY / f"meta_{cond}" / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
        keys = ("outer_result_mean", "outer_exhausted_share", "outer_fees_mean_usd", "outer_turnover_mean_usd",
                "reward_mean", "reward_std", "reward_abs_mean", "reward_corr_delta_usd", "meta_grad_norm_run",
                "trial_step_norm", "outer_grad_norm", "explained_variance_pre", "outer_by_group")
        out[cond] = {"rounds": len(rows), "alpha": rows[0]["alpha"], "total_wall_s": float(sum(r["round_s"] for r in rows)),
                     "calibration": R._j(STUDY / f"meta_{cond}" / "calibration.json"),
                     "per_round": [{"round": r["round"], "meta_grad_norm": r["meta_grad_norm"],
                                    "phi_step_norm": r["phi_step_norm"], "round_s": r["round_s"],
                                    "reconstruction_loss_terms": r["reconstruction_loss_terms"],
                                    "runs": {str(x["seed"]): {k: x.get(k) for k in keys} for x in r["runs"]}}
                                   for r in rows]}
    ck = {}
    files = sorted((STUDY / "ckeval").glob("*.parquet"))
    if files:
        df = pl.concat([pl.read_parquet(f) for f in files])
        agg = lambda g: g.agg(pl.len().alias("n"), pl.col("result").mean().alias("result_mean"),  # noqa: E731
                              pl.col("pnl_usd").mean().alias("pnl_mean_usd"), pl.col("fees_usd").mean().alias("fees_mean_usd"),
                              pl.col("turnover_usd").mean().alias("turnover_mean_usd"),
                              pl.col("exhausted").mean().alias("exhausted_share"))
        a1 = agg(df.group_by("cond", "seed", "iteration", "pool", "group")).sort("cond", "seed", "iteration", "pool", "group")
        a2 = agg(df.group_by("cond", "seed", "iteration", "pool")).with_columns(pl.lit("all").alias("group"))
        a = pl.concat([a1, a2.select(a1.columns)])
        ck = {"rows": a.sort("cond", "seed", "iteration", "pool", "group").to_dicts()}
        last = a.filter(pl.col("iteration").is_in([0, 42, 43, 44, 45, 46, 47, 48, 49]))
        ck["final"] = (last.with_columns(pl.when(pl.col("iteration") == 0).then(pl.lit("it0"))
                                         .otherwise(pl.lit("it42_49")).alias("phase"))
                       .group_by("cond", "pool", "group", "phase")
                       .agg(pl.col("result_mean").mean(), pl.col("pnl_mean_usd").mean(), pl.col("fees_mean_usd").mean(),
                            pl.col("turnover_mean_usd").mean()).sort("phase", "pool", "group", "cond").to_dicts())
    out["checkpoint_eval"] = ck
    R._jw(out, STUDY / "meta_summary.json")
    R._jw(out, REPORT / "meta_summary.json")
    return out


def _ev(mode, block, seed):
    p = STUDY / "replay" / mode / f"{block}_s{seed}.json"
    if not p.exists():
        return None
    r = R._j(p)
    return {"policy": _strip(r["policy"]), "hold_first": _strip(r["hold_first"]), "entries": r["entries"],
            "reproduces_stored_eval": r.get("reproduces_stored_eval"),
            "paired_identical_to_entry": r["paired_identical_to_entry"],
            "policy_minus_hold_score": r["policy_minus_hold_score"],
            "policy_minus_hold_pnl_usd": r["policy_minus_hold_pnl_usd"]}


def table() -> dict:
    meta_summary()
    rows = []
    for b in BLOCKS:
        bp = STUDY / "replay" / f"baselines_{b}.json"
        base = {k: _strip(v) for k, v in R._j(bp).items()} if bp.exists() else None
        for s in SEEDS:
            r = {"block": b, "seed": s, "kind": "development" if b in BLOCKS_DEV else "comparison", "baselines": base}
            for m in REWARDS:
                r[m] = _ev(m, b, s)
            if all(r[m] is not None for m in REWARDS):
                sc = {m: r[m]["policy"]["score"] for m in REWARDS}
                r["mix_beats_both"] = sc["mix"] > max(sc["delta_usd"], sc["log_return"])
                r["jan_beats_both"] = sc["jan"] > max(sc["delta_usd"], sc["log_return"])
                r["mix_minus_jan"] = sc["mix"] - sc["jan"]
                r["mix_minus_delta_usd"] = sc["mix"] - sc["delta_usd"]
                r["mix_minus_log_return"] = sc["mix"] - sc["log_return"]
            rows.append(r)
    summ = {}
    for kind, bl in (("development", BLOCKS_DEV), ("comparison", BLOCKS_CMP)):
        sel = [r for r in rows if r["block"] in bl and "mix_beats_both" in r]
        summ[kind] = {"pairs": len(sel), "mix_beats_both": sum(r["mix_beats_both"] for r in sel),
                      "jan_beats_both": sum(r["jan_beats_both"] for r in sel),
                      "mix_above_jan": sum(r["mix_minus_jan"] > 0 for r in sel),
                      "mean_score": {m: float(np.mean([r[m]["policy"]["score"] for r in sel])) if sel else None
                                     for m in REWARDS},
                      "mean_policy_minus_hold_score": {m: float(np.mean([r[m]["policy_minus_hold_score"] for r in sel]))
                                                       if sel else None for m in REWARDS},
                      "policy_above_hold": {m: sum(r[m]["policy_minus_hold_score"] > 0 for r in sel) for m in REWARDS},
                      "above_flat": {m: sum(r[m]["policy"]["score"] > 0 for r in sel) for m in REWARDS}}
    dev = summ["development"]
    verdict = None if dev["pairs"] < 4 else bool(dev["mix_beats_both"] == dev["pairs"])
    out = {"rows": rows, "summary": summ, "rule": plan()["transfer"]["decision_rule"],
           "mix_repeatably_beats_both": verdict, "hold_first_v1": R._j(STUDY / "hold_first_v1.json")
           if (STUDY / "hold_first_v1.json").exists() else None}
    R._jw(out, STUDY / "table.json")
    R._jw(out, REPORT / "table.json")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.meta_reward_v2")
    ap.add_argument("cmd", choices=["hold-first-v1", "freeze", "init", "meta", "control", "ckeval", "freeze-nets",
                                    "transfer", "replay", "table"])
    ap.add_argument("--worker", default=None)
    ap.add_argument("--cond", default=None)
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    activate()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "hold-first-v1":
        r = hold_first_v1(log=log)
        print(json.dumps({k: {"policy_pnl": v["policy"]["pnl_usd"], "hold_pnl": v["hold_first"]["pnl_usd"]}
                          for k, v in r.items()}, indent=1))
    elif a.cmd == "freeze":
        p = freeze()
        print(json.dumps({"tau": p["classification"]["tau"], "counts": p["classification"]["mix_counts_by_month"],
                          "inner_fragments": len(p["split"]["internal_fragments"])}, indent=1))
    elif a.cmd == "init":
        print(json.dumps({k: v for k, v in init(log=log).items() if k != "history"}, indent=1))
    elif a.cmd == "meta":
        meta(a.cond, log=log)
    elif a.cmd == "control":
        control(log=log)
    elif a.cmd == "ckeval":
        ckeval(a.worker, log=log)
    elif a.cmd == "freeze-nets":
        print(json.dumps(freeze_nets(), indent=1))
    elif a.cmd == "transfer":
        transfer(a.worker, log=log)
    elif a.cmd == "replay":
        replay(a.worker, log=log)
    elif a.cmd == "table":
        t = table()
        print(json.dumps({"summary": t["summary"], "verdict": t["mix_repeatably_beats_both"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
