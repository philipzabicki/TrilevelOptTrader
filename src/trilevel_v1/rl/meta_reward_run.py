"""Stages of the meta-learned reward pilot (configs/rl_meta_reward_v1.json).

    python -m trilevel_v1.rl.meta_reward_run freeze        # fragments + plan.json (split, budget) before any training
    python -m trilevel_v1.rl.meta_reward_run init          # optional DeltaE initialisation (separate stage)
    python -m trilevel_v1.rl.meta_reward_run meta          # 49 meta rounds x 2 PPO runs, shared reward network
    python -m trilevel_v1.rl.meta_reward_run freeze-net    # frozen reward network (sha) before any transfer result
    python -m trilevel_v1.rl.meta_reward_run reuse-check   # DeltaE s00 runs of rl_s00_budget_v1: compatibility
    python -m trilevel_v1.rl.meta_reward_run transfer [--worker k/n]   # log-return and network rewards, 8 runs
    python -m trilevel_v1.rl.meta_reward_run table

Study directory data/rl/runs/meta_reward_v1 (rl_s00_budget_v1 and the v2 runs are only read).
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

CFG = Path("configs/rl_meta_reward_v1.json")
STUDY = rldata.RL_ROOT / "runs" / "meta_reward_v1"
REPORT = Path("reports/rl_meta_reward_v1")
S00B = rldata.RL_ROOT / "runs" / "s00_budget_v1"
BLOCKS = ("feb", "apr")
SEEDS = (37, 38)
MODES = ("delta_usd", "log_return", "net")


def activate() -> None:
    R.STUDY = STUDY


def mcfg() -> dict:
    return R._j(CFG)


def rp() -> dict:
    return mcfg()["research_parameters"]


def s00_params() -> dict:
    return R._j(V2.V2 / "runs" / "s00" / "feb_s37" / "run.json")["params"]


def meta_cfg() -> dict:
    """v2 configuration with the meta split: training fragments end at the internal end (block 'meta' = the outer
    month), scaler on the internal rows."""
    c = copy.deepcopy(V2.cfg())
    sp = mcfg()["split"]
    c["research_parameters"]["fragment_cuts"] = [sp["internal_end"]]
    c["blocks"]["meta"] = {"start": sp["outer_start"], "end": sp["outer_end"]}
    return c


def _git() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# ------------------------------------------------------------------------------------------- freeze
def freeze() -> dict:
    c = meta_cfg()
    frags = HD.train_fragments(c)
    internal = HD.block_fragments(c, frags, "meta")
    for f in frags:
        d = rldata.RL_ROOT / "fragments" / f["name"]
        if not (d / "meta.json").exists():
            rldata.build_fragment(HD.utc(f["start"]), HD.utc(f["end"]), f["name"], daily=True)
    segs = HD.segments(c, "meta")
    for s in segs:
        HD.build_eval_fragment(s)
    fr_meta = {f["name"]: {"start": f["start"], "end": f["end"], "sha256":
                           R._j(rldata.RL_ROOT / "fragments" / f["name"] / "meta.json")["sha256"]}
               for f in frags if f["name"] in internal}
    seg_meta = [{**s, "fragment_sha256": R._j(rldata.RL_ROOT / "fragments" / s["name"] / "meta.json")["sha256"]}
                for s in segs]
    p2 = R._j(V2.V2 / "plan.json")
    sp = mcfg()["split"]
    p = {"schema": "rl-meta-reward-plan-1.0", "config": str(CFG).replace("\\", "/"), "config_sha256": R._sha_file(CFG),
         "base_plan": "data/rl/runs/window_hpo_v1/v2/plan.json", "base_plan_config_sha256": p2["config_sha256"],
         "features": p2["features"], "precision": p2["precision"], "s00_params": s00_params(),
         "split": {**sp, "internal_fragments": fr_meta, "internal_excluded_days": HD.excluded_days(
             c["research_parameters"]["train_start"], sp["internal_end"]),
                   "outer_segments": seg_meta, "outer_excluded_days": HD.excluded_days(sp["outer_start"],
                                                                                        sp["outer_end"])},
         "budget": mcfg()["budget"], "research_parameters": rp(), "transfer": mcfg()["transfer"],
         "s00_comparison_segments": {b: p2["segments"][b] for b in BLOCKS},
         "git_head": _git(), "frozen_utc": _now()}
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


def plan() -> dict:
    return R._j(STUDY / "plan.json")


# ------------------------------------------------------------------------------------------- runtime
def _trainer(cfg, seed: int, d: Path, mode: str, fs, X, **kw):
    from . import meta_reward as M
    return M.RewardTrainer(cfg, s00_params(), kw.pop("block", "meta"), seed, d, fs, X, threads=R.threads(),
                           micro=R.micro_for(s00_params()), device=R.device(), log=kw.pop("log", print),
                           precision=plan()["precision"]["mode"], reward_mode=mode, **kw)


def _collect(tr, visit_seed: int, iters: int, log=print):
    """`iters` inner rollouts of the trainer's current policy on its block's fragments (lowdisc schedule of
    visit_seed, env seeds of visit_seed): list of batches."""
    import hlsim
    from . import env as E
    from .hpo_train import env_base_seed, visit_sequence
    seq = visit_sequence(tr.frags, visit_seed, 1, iters, "lowdisc")
    out = []
    for v, frag, _ in seq:
        market, _m = E.make_market(frag)
        core = hlsim.HlEnv(market, tr.env_cfg, tr.B, tr.threads)
        base = env_base_seed(visit_seed, v)
        st = _visit_state(tr, core, base)
        out.append(tr._rollout(core, st))
        log(json.dumps({"collect": frag, "visit_seed": visit_seed, "v": v}))
        del core, market
    return out


def _visit_state(tr, core, base: int) -> dict:
    from . import env as E
    st = {"base": base, "ep": np.zeros(tr.B, np.int64),
          "acc": {"equity_delta_usd": 0.0, "fees_usd": 0.0, "liquidations": 0, "episodes_done": 0}}
    o = core.reset_masked([E.splitmix(base, i, 0) for i in range(tr.B)], [True] * tr.B)
    st["ep"][:] = 1
    st["td"] = tr.obs.td(o)
    return st


def _new_net(F: int, n_aux: int, device):
    import torch
    from . import meta_reward as M
    torch.manual_seed(int(rp()["reward_net_seed"]))
    return M.RewardNet(F, n_aux, int(rp()["reward_net_hidden"])).to(device)


# -------------------------------------------------------------------------------------------- init
def init(log=print) -> dict:
    """DeltaE initialisation (separate stage): supervised regression on equity_after - equity_before of inner-period
    transitions collected by randomly initialised s00 policies (seeds of research_parameters.init)."""
    import torch
    out_p = STUDY / "init" / "init.json"
    if out_p.exists():
        return R._j(out_p)
    ip = rp()["init"]
    c = meta_cfg()
    (STUDY / "init").mkdir(parents=True, exist_ok=True)
    fs, X = R.block_table(c, "meta")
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
        net.set_stats(torch.cat([X[idx[trn]], aux[trn]], 1), float(rp()["input_sd_floor"]))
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
            r2 = 1.0 - mse / float(y[va].var())
        hist.append({"epoch": ep + 1, "train_mse": tot / trn.numel(), "val_mse": mse, "val_r2": r2})
        log(json.dumps(hist[-1]))
    with torch.no_grad():
        pv = torch.cat([net(X[idx[va[s:s + 65536]]], aux[va[s:s + 65536]]) for s in range(0, nv, 65536)])
    res = {"used": True, "transitions": n, "validation": nv, "collector_seeds": ip["collector_seeds"],
           "iterations_per_collector": ip["iterations_per_collector"], "history": hist,
           "delta_usd": {"mean": float(y.mean()), "std": float(y.std()), "abs_p99": float(y.abs().quantile(0.99))
                         if n <= 16_000_000 else None},
           "val_pred_std": float(pv.std()), "val_corr": float(torch.corrcoef(torch.stack([pv, y[va]]))[0, 1]),
           "collect_s": round(t_col, 1), "fit_s": round(time.perf_counter() - t1, 1),
           "n_inputs": int(X.shape[1] + aux.shape[1]), "n_aux": int(aux.shape[1]),
           "n_weights": int(sum(p.numel() for p in net.parameters())), "scaler_sha": R._FEAT.get("scaler_sha"),
           "finished_utc": _now()}
    torch.save({"state": net.state_dict(), "F": int(X.shape[1]), "n_aux": int(aux.shape[1]),
                "hidden": int(rp()["reward_net_hidden"]), "scaler_sha": R._FEAT.get("scaler_sha")},
               STUDY / "init" / "reward_net_init.pt")
    R._jw(res, out_p)
    return res


# -------------------------------------------------------------------------------------------- meta
class Meta:
    def __init__(self, log=print):
        import torch
        from . import env as E
        from . import hpo_eval as EV
        from . import meta_reward as M
        self.M, self.log, self.torch = M, log, torch
        self.c = meta_cfg()
        self.fs, self.X = R.block_table(self.c, "meta")
        self.dev = self.X.device
        self.rpm = rp()
        self.trs = []
        for s in self.rpm["meta_seeds"]:
            d = STUDY / "meta" / f"run_s{s}"
            d.mkdir(parents=True, exist_ok=True)
            self.trs.append(_trainer(self.c, int(s), d, "meta", self.fs, self.X, log=log))
        self.dims = self.trs[0].dims
        ck = torch.load(STUDY / "init" / "reward_net_init.pt", map_location="cpu", weights_only=False)
        if ck["scaler_sha"] != R._FEAT.get("scaler_sha"):
            raise RuntimeError("reward network scaler differs from the meta table")
        self.net = _new_net(ck["F"], ck["n_aux"], self.dev)
        self.net.load_state_dict(ck["state"])
        self.phi = list(self.net.parameters())
        self.opt = torch.optim.Adam(self.phi, lr=float(self.rpm["meta_lr"]))
        self.round = 0
        self.rows: list[dict] = []
        seg = HD.segments(self.c, "meta")
        env = dict(HD.env_config(self.c, "central")["env"])
        env["episode_len_ms"] = float(self.rpm["outer"]["account_hours"]) * 3_600_000.0
        env["data_limit_continue"] = True
        self.outer_env = env
        from .hpo_train import Obs
        self.outer_obs = Obs(env, self.fs, self.dev)
        market, _ = E.make_market(seg[0]["name"]) if len(seg) == 1 else (None, None)
        if market is None:
            raise RuntimeError("outer period must be one continuous segment in this pilot")
        span = [(int(HD.utc(s["start"]).timestamp()) * HD.NS, int(HD.utc(s["end"]).timestamp()) * HD.NS) for s in seg]
        self.outer = M.OuterSampler(market, env, span, int(self.rpm["outer"]["accounts"]), R.threads(),
                                    self.outer_obs, self.dev)
        self.EV = EV
        self.state_p = STUDY / "meta" / "state.pt"
        self.alpha = None
        cal = STUDY / "meta" / "calibration.json"
        if cal.exists():
            self.alpha = float(R._j(cal)["alpha"])
        if self.state_p.exists():
            self._load()

    # ---------------------------------------------------------------------------------- state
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
        torch.save(self.net.state_dict(), STUDY / "meta" / "phi" / f"phi_{self.round:03d}.pt")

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
        mp = STUDY / "meta" / "rounds.jsonl"
        self.rows = [json.loads(x) for x in mp.read_text(encoding="utf-8").splitlines()] if mp.exists() else []
        self.rows = [r for r in self.rows if r["round"] < self.round]
        self.log(json.dumps({"resumed_meta_round": self.round}))

    # ---------------------------------------------------------------------------------- pieces
    def _inner(self, tr, k: int):
        import hlsim
        from . import env as E
        from .hpo_train import env_base_seed, visit_sequence
        seq = visit_sequence(tr.frags, tr.seed, 1, int(plan()["budget"]["meta_updates_per_run"]), "lowdisc")
        v, frag, _ = seq[k]
        market, _m = E.make_market(frag)
        core = hlsim.HlEnv(market, tr.env_cfg, tr.B, tr.threads)
        st = _visit_state(tr, core, env_base_seed(tr.seed, v))
        b = tr._rollout(core, st)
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
        M = self.M
        tr = self.trs[0]
        v = b["state_value"].squeeze(-1).float()
        nv = b["next", "state_value"].squeeze(-1).float()
        adv, _ = M.gae(r, v, nv, b["done"].squeeze(-1), b["terminated"].squeeze(-1), float(tr.p["gamma"]),
                       float(tr.ppo["lmbda"]))
        from torchrl.objectives.ppo import _standardize
        return _standardize(adv.reshape(-1))

    def _calibrate(self, batches) -> float:
        """alpha = mean over runs of |actor displacement of one real PPO iteration| / |full-batch trial gradient| on
        the round-0 inner batch with the initial reward network (internal data only; real state restored)."""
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
            a = self._adv_std(b, r)
            _, info = M.trial_step(M.actor_net(tr.actor), b.reshape(-1), a, 1.0, float(tr.p["entropy_coeff"]),
                                   self.dims, create_graph=False)
            rec.append({"seed": tr.seed, "ppo_iteration_actor_displacement": disp,
                        "trial_grad_norm": info["trial_grad_norm"], "ratio": disp / info["trial_grad_norm"]})
        alpha = float(np.mean([x["ratio"] for x in rec]))
        R._jw({"alpha": alpha, "per_run": rec, "rule": self.rpm["trial_step"]["alpha_rule"], "fixed_utc": _now()},
              STUDY / "meta" / "calibration.json")
        self.log(json.dumps({"alpha": alpha, "per_run": rec}))
        return alpha

    # ---------------------------------------------------------------------------------- round
    def run(self):
        torch, M = self.torch, self.M
        n_rounds = int(plan()["budget"]["meta_updates_per_run"])
        (STUDY / "meta" / "phi").mkdir(parents=True, exist_ok=True)
        if self.round == 0 and not (STUDY / "meta" / "phi" / "phi_000.pt").exists():
            torch.save(self.net.state_dict(), STUDY / "meta" / "phi" / "phi_000.pt")
        while self.round < n_rounds:
            k = self.round
            t_round = time.perf_counter()
            batches, info = [], []
            for tr in self.trs:
                t0 = time.perf_counter()
                b, v, frag = self._inner(tr, k)
                batches.append(b)
                info.append({"seed": tr.seed, "visit": v, "fragment": frag, "inner_s": time.perf_counter() - t0})
            if self.alpha is None:
                self.alpha = self._calibrate(batches)
            grads = []
            for tr, b, inf in zip(self.trs, batches, info):
                t0 = time.perf_counter()
                rng = np.random.default_rng([int(self.rpm["outer"]["start_seed"]), k, tr.seed])
                t0s = self.outer.sample_starts(rng)
                anet = M.actor_net(tr.actor)
                tm = {}

                def outer_fn(theta, anet=anet, t0s=t0s, tr=tr):
                    tm["t1"] = time.perf_counter()
                    ro = self.outer.run(anet, theta, self.dims, t0s, tr._ac,
                                        float(self.outer_env["min_equity_terminate_usd"]),
                                        float(self.outer_env["equity0_usd"]))
                    tm["t2"] = time.perf_counter()
                    return ro

                f = b.reshape(-1)
                mg, r, roll, ti = M.meta_gradient(
                    self.net, self.X[f["feat_idx"]], f["aux"], b.shape, b["state_value"].squeeze(-1).float(),
                    b["next", "state_value"].squeeze(-1).float(), b["done"].squeeze(-1), b["terminated"].squeeze(-1),
                    float(tr.p["gamma"]), float(tr.ppo["lmbda"]), anet, f, self.alpha, float(tr.p["entropy_coeff"]),
                    self.dims, outer_fn, int(self.rpm["outer"]["logprob_chunk"]))
                t3 = time.perf_counter()
                t1, t2 = tm["t1"], tm["t2"]
                oi = {}
                grads.append(mg)
                rd = r.reshape(-1)
                de = b["delta_usd"].reshape(-1)
                res = roll["result"]
                inf.update({
                    "outer_result_mean": float(res.mean()), "outer_result_std": float(res.std()),
                    "outer_result_median": float(np.median(res)), "outer_exhausted_share": float(roll["exhausted"].mean()),
                    "outer_fees_mean_usd": float(roll["fees"].mean()), "outer_turnover_mean_usd": float(roll["turnover"].mean()),
                    "outer_accounts": int(res.size), "outer_decisions": int(roll["alive"].sum()),
                    "reward_mean": float(rd.mean()), "reward_std": float(rd.std()), "reward_abs_mean": float(rd.abs().mean()),
                    "reward_p01": float(rd.quantile(0.01)), "reward_p99": float(rd.quantile(0.99)),
                    "reward_corr_delta_usd": float(torch.corrcoef(torch.stack([rd, de]))[0, 1]),
                    "inner_delta_usd_mean": float(de.mean()),
                    "meta_grad_norm_run": float(torch.sqrt(sum((x ** 2).sum() for x in mg))),
                    **ti, **oi, "trial_s": t1 - t0, "outer_s": t2 - t1, "meta_backward_s": t3 - t2})
                del roll, r, f
            # one reward-network update from the mean meta-gradient of the runs (ascent on the outer result)
            mean_g = [torch.stack([gg[i] for gg in grads]).mean(0) for i in range(len(self.phi))]
            gnorm = float(torch.sqrt(sum((x ** 2).sum() for x in mean_g)))
            self.opt.zero_grad(set_to_none=True)
            for p, x in zip(self.phi, mean_g):
                p.grad = -x
            phi_before = [p.detach().clone() for p in self.phi]
            self.opt.step()
            dphi = float(torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in zip(self.phi, phi_before))))
            # real PPO iteration of every run on its inner batch with the updated network's rewards only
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
            row = {"round": k, "alpha": self.alpha, "meta_grad_norm": gnorm, "phi_step_norm": dphi,
                   "phi_norm": float(torch.sqrt(sum((p.detach() ** 2).sum() for p in self.phi))),
                   "reconstruction_loss_terms": 0, "runs": info, "round_s": time.perf_counter() - t_round,
                   "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30, "utc": _now()}
            self.rows.append(row)
            self.round += 1
            self._save()
            with open(STUDY / "meta" / "rounds.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            self.log(json.dumps({"round": k, "meta_grad_norm": round(gnorm, 6), "outer": [round(x["outer_result_mean"], 5)
                                 for x in info], "reward_corr_dE": [round(x["reward_corr_delta_usd"], 3) for x in info],
                                 "round_s": round(row["round_s"], 1)}))
        for tr in self.trs:
            tr.save(tr.out / f"ckpt_{tr.it:04d}.pt", resumable=False)


def meta(log=print):
    if not (STUDY / "init" / "init.json").exists():
        raise RuntimeError("run init first (plan: delta_e_init = true)")
    m = Meta(log=log)
    m.run()


# --------------------------------------------------------------------------------------- freeze-net
def freeze_net() -> dict:
    import torch
    p = STUDY / "reward_net_frozen.json"
    if p.exists():
        return R._j(p)
    n = int(plan()["budget"]["meta_updates_per_run"])
    st = torch.load(STUDY / "meta" / "state.pt", map_location="cpu", weights_only=False)
    if st["round"] != n:
        raise RuntimeError(f"meta stage at round {st['round']} / {n}")
    ck = torch.load(STUDY / "init" / "reward_net_init.pt", map_location="cpu", weights_only=False)
    dst = STUDY / "reward_net_frozen.pt"
    torch.save({"state": st["net"], "F": ck["F"], "n_aux": ck["n_aux"], "hidden": ck["hidden"],
                "scaler_sha": ck["scaler_sha"], "meta_rounds": n}, dst)
    rec = {"path": "data/rl/runs/meta_reward_v1/reward_net_frozen.pt", "sha256": R._sha_file(dst), "meta_rounds": n,
           "scaler_sha": ck["scaler_sha"], "frozen_before_transfer": True, "frozen_utc": _now(), "git_head": _git()}
    R._jw(rec, p)
    R._jw(rec, REPORT / "reward_net_frozen.json")
    return rec


# -------------------------------------------------------------------------------------- reuse check
def reuse_check() -> dict:
    """DeltaE results of rl_s00_budget_v1 (s00, seeds 37 / 38, Feb / Apr, 49 / 98) reused only if configuration,
    data, seeds and budget match what the transfer runs use."""
    sb = R._j(S00B / "plan.json")
    p2 = R._j(V2.V2 / "plan.json")
    checks = {"params_equal_s00": sb["params"] == s00_params(),
              "features_equal": sb["features"] == p2["features"] == plan()["features"],
              "segments_equal": sb["segments"] == plan()["s00_comparison_segments"],
              "precision_equal": sb["precision"] == plan()["precision"],
              "budgets_equal": sb["budgets"] == plan()["transfer"]["checkpoints"],
              "decisions_per_iteration": sb["decisions_per_iteration"] == V2.cfg()["research_parameters"]["decisions_per_iteration"],
              "base_config_sha_equal": sb["base_plan_config_sha256"] == p2["config_sha256"]}
    runs = {}
    for b in BLOCKS:
        for s in SEEDS:
            rec = R._j(S00B / "runs" / "s00" / f"{b}_s{s}" / "run.json")
            sc = rec.get("v2_train", rec.get("train", []))
            scaler = {x.get("scaler_sha") for x in rec.get("train", []) + rec.get("v2_train", []) if x.get("scaler_sha")}
            runs[f"{b}_s{s}"] = {"seed": rec["seed"] == s, "block": rec["block"] == b,
                                 "params": rec["params"] == s00_params(),
                                 "evals": sorted(rec["evals"]), "has_49_98": all(str(i) in rec["evals"] for i in (49, 98)),
                                 "scaler_sha": sorted(scaler), "resumed": rec.get("resumed", []),
                                 "train_segments": len(sc)}
    ok = all(checks.values()) and all(r["seed"] and r["block"] and r["params"] and r["has_49_98"] for r in runs.values())
    out = {"checks": checks, "runs": runs, "reusable": ok,
           "note": "seed 37: the 49 point is the v2 screening checkpoint, 98 was resumed from its full state "
                   "(actor, critic, Adam, RNG, schedule position); seed 38 trained from scratch to 98",
           "checked_utc": _now()}
    R._jw(out, STUDY / "reuse_delta_usd.json")
    R._jw(out, REPORT / "reuse_delta_usd.json")
    return out


# ---------------------------------------------------------------------------------------- transfer
def transfer_tasks():
    return [(m, b, s) for m in ("log_return", "net") for b in BLOCKS for s in SEEDS]


def tdir(mode: str, block: str, seed: int) -> Path:
    return STUDY / "transfer" / mode / f"{block}_s{seed}"


def reward_table(fs):
    import torch
    sp = plan()["split"]
    pp = fs.fit_scaler(HD.utc(V2.cfg()["research_parameters"]["train_start"]), HD.utc(sp["internal_end"]))
    return pp["sha"], torch.from_numpy(fs.standardised(pp)).to(R.device())


def run_transfer(mode: str, block: str, seed: int, log=print) -> dict:
    import torch
    from . import meta_reward as M
    c = V2.cfg()
    params = s00_params()
    its = plan()["transfer"]["checkpoints"]
    d = tdir(mode, block, seed)
    d.mkdir(parents=True, exist_ok=True)
    rp_ = d / "run.json"
    rec = R._j(rp_) if rp_.exists() else {"params": params, "block": block, "seed": seed, "reward": mode,
                                           "checkpoints": {}, "evals": {}}
    missing = [i for i in its if str(i) not in rec["checkpoints"]]
    if missing:
        fs, X = R.block_table(c, block)
        kw = {}
        if mode == "net":
            fr = R._j(STUDY / "reward_net_frozen.json")
            pth = STUDY / "reward_net_frozen.pt"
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
        tr = M.RewardTrainer(c, params, block, seed, d, fs, X, threads=R.threads(), micro=R.micro_for(params),
                             device=R.device(), log=log, precision=plan()["precision"]["mode"], reward_mode=mode, **kw)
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
                                            "scaler_sha": R._FEAT.get("scaler_sha")})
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
    if not (STUDY / "reward_net_frozen.json").exists():
        raise RuntimeError("freeze the reward network first")
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, (m, b, s) in enumerate(transfer_tasks()):
        if i % n == k:
            run_transfer(m, b, s, log=log)


# ------------------------------------------------------------------------------------------- table
def _ev(mode: str, block: str, seed: int, it: int):
    p = (S00B / "runs" / "s00" / f"{block}_s{seed}" / "run.json") if mode == "delta_usd" else tdir(mode, block, seed) / "run.json"
    if not p.exists():
        return None
    e = R._j(p)["evals"].get(str(it))
    if e is None:
        return None
    segs = e["segments"]
    return {"score": e["score"], "pnl_usd": e["pnl_usd"], "fees_usd": sum(s["fees_usd"] for s in segs),
            "turnover_usd": sum(s["turnover_usd"] for s in segs), "max_drawdown": max(s["max_drawdown"] for s in segs),
            "exhausted": any(s["exhausted"] for s in segs), "minutes_in_position": sum(s["minutes_in_position"] for s in segs)}


def meta_summary() -> dict:
    """Compact per-round record of the meta stage (outer result per run, network output scale, meta-gradient norm,
    wall time)."""
    rows = [json.loads(x) for x in (STUDY / "meta" / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    keys = ("outer_result_mean", "outer_result_std", "outer_exhausted_share", "outer_fees_mean_usd",
            "outer_turnover_mean_usd", "reward_mean", "reward_std", "reward_abs_mean", "reward_corr_delta_usd",
            "inner_delta_usd_mean", "meta_grad_norm_run", "trial_step_norm", "outer_grad_norm", "explained_variance_pre")
    out = [{"round": r["round"], "meta_grad_norm": r["meta_grad_norm"], "phi_step_norm": r["phi_step_norm"],
            "round_s": r["round_s"], "reconstruction_loss_terms": r["reconstruction_loss_terms"],
            "runs": {str(x["seed"]): {k: x.get(k) for k in keys} for x in r["runs"]}} for r in rows]
    s = {"rounds": len(out), "alpha": rows[0]["alpha"] if rows else None,
         "total_wall_s": float(sum(r["round_s"] for r in rows)),
         "outer_decisions": int(sum(x["outer_decisions"] for r in rows for x in r["runs"])),
         "inner_decisions": int(sum(61440 for r in rows for _ in r["runs"])),
         "cuda_max_alloc_gb": max(r["cuda_max_alloc_gb"] for r in rows) if rows else None, "per_round": out}
    R._jw(s, STUDY / "meta_summary.json")
    R._jw(s, REPORT / "meta_summary.json")
    return s


def table() -> dict:
    meta_summary()
    its = plan()["transfer"]["checkpoints"]
    rows = []
    for it in its:
        for s in SEEDS:
            for b in BLOCKS:
                r = {"block": b, "seed": s, "iterations": it, "decisions": it * 61440,
                     "flat": {"score": 0.0, "pnl_usd": 0.0}}
                for m in MODES:
                    r[m] = _ev(m, b, s, it)
                if all(r[m] is not None for m in MODES):
                    r["net_beats_both"] = r["net"]["score"] > max(r["delta_usd"]["score"], r["log_return"]["score"])
                    r["net_minus_delta_usd"] = r["net"]["score"] - r["delta_usd"]["score"]
                    r["net_minus_log_return"] = r["net"]["score"] - r["log_return"]["score"]
                rows.append(r)
    summ = {}
    for it in its:
        sel = [r for r in rows if r["iterations"] == it and "net_beats_both" in r]
        summ[str(it)] = {"pairs": len(sel), "net_beats_both": sum(r["net_beats_both"] for r in sel),
                         "mean_score": {m: (float(np.mean([r[m]["score"] for r in sel])) if sel else None) for m in MODES},
                         "above_flat": {m: sum(r[m]["score"] > 0 for r in sel) for m in MODES}}
    rule = plan()["transfer"]["decision_rule"]
    top = summ[str(its[-1])]
    verdict = None if top["pairs"] < len(BLOCKS) * len(SEEDS) else bool(top["net_beats_both"] == top["pairs"])
    scal = {}
    for m, b, s in transfer_tasks():
        p = tdir(m, b, s) / "run.json"
        if p.exists():
            scal[f"{m}/{b}_s{s}"] = sorted({x["scaler_sha"] for x in R._j(p).get("train", [])})
    v2s = {b: R._j(S00B / "runs" / "s00" / f"{b}_s38" / "run.json")["train"][-1]["scaler_sha"] for b in BLOCKS}
    scal_ok = all(v == [v2s[k.split("/")[1][:3]]] for k, v in scal.items())
    out = {"rows": rows, "summary": summ, "rule": rule, "net_repeatably_beats_both": verdict,
           "transfer_scalers": scal, "delta_usd_scalers": v2s, "scalers_equal_to_delta_usd_runs": scal_ok}
    R._jw(out, STUDY / "table.json")
    R._jw(out, REPORT / "table.json")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.meta_reward_run")
    ap.add_argument("cmd", choices=["freeze", "init", "meta", "freeze-net", "reuse-check", "transfer", "table"])
    ap.add_argument("--worker", default=None)
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    activate()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "freeze":
        p = freeze()
        print(json.dumps({"internal_fragments": len(p["split"]["internal_fragments"]),
                          "outer_segments": p["split"]["outer_segments"]}, indent=1))
    elif a.cmd == "init":
        print(json.dumps({k: v for k, v in init(log=log).items() if k != "history"}, indent=1))
    elif a.cmd == "meta":
        meta(log=log)
    elif a.cmd == "freeze-net":
        print(json.dumps(freeze_net(), indent=1))
    elif a.cmd == "reuse-check":
        print(json.dumps(reuse_check(), indent=1))
    elif a.cmd == "transfer":
        transfer(a.worker, log=log)
    elif a.cmd == "table":
        t = table()
        print(json.dumps({"summary": t["summary"], "verdict": t["net_repeatably_beats_both"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
