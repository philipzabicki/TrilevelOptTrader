"""Pilot of hand-made PPO rewards against the DeltaE control (configs/rl_handmade_reward_pilot_v1.json).

    python -m trilevel_v1.rl.handmade_reward freeze                  # plan.json (config sha, control reuse checks)
    python -m trilevel_v1.rl.handmade_reward smoke                   # 1 training iteration + 2 rollouts per reward
    python -m trilevel_v1.rl.handmade_reward pair-check              # same init and first rollout for every reward
    python -m trilevel_v1.rl.handmade_reward train [--worker k/n]    # 24 candidate runs (+ the DeltaE rerun check)
    python -m trilevel_v1.rl.handmade_reward eval [--worker k/n]     # condition B: FLAT, DeltaE, 3 candidates
    python -m trilevel_v1.rl.handmade_reward table

Training and evaluation protocol = the transfer of rl_meta_reward_v2 (transfer_cfg, s00 params, bf16, 98 iterations,
continuous deterministic evaluation). Only the per-step reward differs; it comes from trilevel_v1.rl.reward. The v2,
s00_budget and eval_mode artefacts are only read. Study directory data/rl/runs/handmade_reward_pilot_v1.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD
from . import hpo_run as R
from . import meta_reward_v2 as MR

CFG = Path("configs/rl_handmade_reward_pilot_v1.json")
STUDY = rldata.RL_ROOT / "runs" / "handmade_reward_pilot_v1"
REPORT = Path("reports/rl_handmade_reward_pilot_v1")
VARIANTS = ("fee_bonus", "log_growth", "drawdown")
CONTROL = "delta_usd"
BLOCKS = ("feb", "apr", "may", "jun")
MAIN = ("may", "jun")
SEEDS = (37, 38)
ITERS = 98
SZ_SCALE = MR.SZ_SCALE


def activate() -> None:
    R.STUDY = STUDY          # scalers written into this study, never into v2


def hcfg() -> dict:
    return R._j(CFG)


def _git() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def reward_spec(variant: str) -> dict:
    rf = hcfg()["research_parameters"]["reward_functions"]
    return {"module": rf["module"], **rf[variant]}


def plan() -> dict:
    return R._j(STUDY / "plan.json")


# ------------------------------------------------------------------------------------------ reward step
def step_reward(rfn, spec: dict, eb, ea, fees, funding, rstate: dict, done) -> tuple[np.ndarray, dict, dict]:
    """Reward of one engine step for a batch of slots: (reward float32 [B], components, state for the next step).
    State of slots whose episode ended in this step is dropped (their next step starts a new episode)."""
    import torch
    from . import reward as RW
    tr = {"equity_before": torch.from_numpy(np.asarray(eb, np.float64)),
          "equity_after": torch.from_numpy(np.asarray(ea, np.float64)),
          "fees": torch.from_numpy(np.asarray(fees, np.float64)),
          "funding": torch.from_numpy(np.asarray(funding, np.float64)), "reward_state": rstate}
    out = rfn(tr, spec)
    st = out.state
    d = np.asarray(done, bool)
    if st and d.any():
        st = RW.reset_state(st, torch.from_numpy(d))
    return out.reward.numpy().astype(np.float32), {k: v.numpy() for k, v in out.components.items()}, st


def _trainer_cls():
    import torch
    from tensordict import TensorDict
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from . import env as E
    from . import meta_reward as M
    from . import reward as RW

    class HandmadeTrainer(M.RewardTrainer):
        """RewardTrainer whose per-step reward is the configured function of trilevel_v1.rl.reward."""

        def __init__(self, *a, reward_spec: dict, trace: list | None = None, **k):
            super().__init__(*a, reward_mode="delta_usd", **k)
            self.spec = dict(reward_spec)
            self.rfn, self.rfn_sha = RW.resolve(self.spec)
            self.trace = trace

        def _rollout(self, core, state: dict) -> TensorDict:
            B, H = self.B, self.H
            cur = state["td"]
            rstate = state.get("rstate", {})
            steps = []
            for _ in range(H):
                with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM), self._ac():
                    a = self.actor(cur.clone(False))
                    v = self.critic(cur.select("feat_idx", "account"))["state_value"]
                act = a["action"].cpu().numpy().astype(np.int64)
                out = core.step(np.ascontiguousarray(act))
                eb = np.asarray(out["equity_before"], np.float64)
                ea = np.asarray(out["equity_after"], np.float64)
                fees = np.asarray(out["fees"], np.float64)
                fund = np.asarray(out["funding"], np.float64)
                term = np.asarray(out["terminated"], bool)
                done = term | np.asarray(out["truncated"], bool)
                peak_in = rstate.get("peak")
                rew, comp, rstate = step_reward(self.rfn, self.spec, eb, ea, fees, fund, rstate, done)
                if self.trace is not None:
                    self.trace.append({"eb": eb, "ea": ea, "fees": fees, "funding": fund, "done": done, "term": term,
                                       "reward": rew, "peak_in": None if peak_in is None else peak_in.numpy().copy()})
                nxt = self.obs.td(out)
                rec = {"feat_idx": cur["feat_idx"], "account": cur["account"], "action_mask": cur["action_mask"],
                       "lev_mask": cur["lev_mask"], "sl_mask": cur["sl_mask"], "tp_mask": cur["tp_mask"],
                       "action": a["action"], self.lp_key: a[self.lp_key], "state_value": v,
                       "next_feat_idx": nxt["feat_idx"], "next_account": nxt["account"],
                       "delta_usd": torch.from_numpy((ea - eb).astype(np.float32)).to(self.device),
                       "done": torch.from_numpy(done).to(self.device).unsqueeze(-1),
                       "terminated": torch.from_numpy(term).to(self.device).unsqueeze(-1),
                       "reward": torch.from_numpy(rew).to(self.device).unsqueeze(-1)}
                steps.append(TensorDict(rec, batch_size=[B], device=self.device))
                state["acc"]["equity_delta_usd"] += float((ea - eb).sum())
                state["acc"]["fees_usd"] += float(fees.sum())
                state["acc"]["liquidations"] += int(np.asarray(out["liquidated"]).sum())
                state["acc"]["episodes_done"] += int(done.sum())
                state["acc"].setdefault("reward_sum", 0.0)
                state["acc"]["reward_sum"] += float(rew.astype(np.float64).sum())
                if done.any():
                    seeds = [E.splitmix(state["base"], i, int(state["ep"][i])) if done[i] else 0 for i in range(B)]
                    state["ep"][done] += 1
                    out = core.reset_masked(seeds, done.tolist())
                    cur = self.obs.td(out)
                else:
                    cur = nxt
            state["td"] = cur
            state["rstate"] = rstate
            batch = torch.stack(steps, dim=1)
            nv = torch.empty_like(batch["state_value"])
            nv[:, :-1] = batch["state_value"][:, 1:]
            need = batch["done"].squeeze(-1).clone()
            need[:, -1] = True
            sel = need.nonzero(as_tuple=True)
            if sel[0].numel():
                with torch.no_grad():
                    sub = TensorDict({"feat_idx": batch["next_feat_idx"][sel], "account": batch["next_account"][sel]},
                                     batch_size=[sel[0].numel()], device=self.device)
                    nv[sel] = self._value_chunks(sub)
            batch.set(("next", "state_value"), nv)
            batch.set(("next", "reward"), batch["reward"])
            batch.set(("next", "done"), batch["done"])
            batch.set(("next", "terminated"), batch["terminated"])
            return batch

    return HandmadeTrainer


def make_trainer(variant: str, block: str, seed: int, d: Path, log=print, trace=None):
    c = MR.transfer_cfg()
    params = MR.s00_params()
    fs, X = R.block_table(c, block)
    cls = _trainer_cls()
    return cls(c, params, block, seed, d, fs, X, threads=R.threads(), micro=R.micro_for(params), device=R.device(),
               log=log, precision=MR.plan()["precision"]["mode"], reward_spec=reward_spec(variant), trace=trace)


# ------------------------------------------------------------------------------------------ control runs
def control_dir(block: str, seed: int) -> Path:
    return MR.tdir(CONTROL, block, seed)


def _ckpt_meta(p: Path) -> dict:
    import torch
    st = torch.load(p, map_location="cpu", weights_only=False)
    return {k: st[k] for k in ("it", "decisions", "params", "block", "seed", "dims", "F", "features_sha256")}


def freeze() -> dict:
    """plan.json: config sha, the training / evaluation setup copied from v2, and the reuse check of the 8 stored
    DeltaE controls (static part; the evaluation reproduction is checked in `eval`)."""
    c = MR.transfer_cfg()
    p2 = MR.plan()
    env = HD.env_config(c, "central")
    ctrl = {}
    for b in BLOCKS:
        for s in SEEDS:
            d = control_dir(b, s)
            rec = R._j(d / "run.json")
            ck = d / rec["checkpoints"]["98"]["path"]
            meta = _ckpt_meta(ck)
            scal = sorted({x.get("scaler_sha") for x in rec.get("train", []) + rec.get("v2_train", []) if x.get("scaler_sha")})
            ctrl[f"{b}_s{s}"] = {"dir": str(d).replace("\\", "/"), "ckpt_sha256": R._sha_file(ck),
                                 "params_equal": meta["params"] == MR.s00_params(), "seed_equal": meta["seed"] == s,
                                 "block_equal": meta["block"] == b, "iteration": meta["it"], "decisions": meta["decisions"],
                                 "features_sha256": meta["features_sha256"], "scaler_sha": scal,
                                 "resumed": rec.get("resumed", []), "stored_eval": {k: rec["evals"]["98"][k]
                                                                                    for k in ("score", "pnl_usd")}}
    p = {"schema": "rl-handmade-reward-plan-1.0", "config": str(CFG).replace("\\", "/"), "config_sha256": R._sha_file(CFG),
         "base_plan": "data/rl/runs/meta_reward_v2/plan.json", "base_plan_sha256": R._sha_file(MR.STUDY / "plan.json"),
         "s00_params": MR.s00_params(), "precision": p2["precision"], "features": p2["features"],
         "env_central_sha256": hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest(),
         "env_central": env, "fragments": {b: HD.block_fragments(c, HD.train_fragments(c), b) for b in BLOCKS},
         "fragments_equal_v2_transfer": {b: HD.block_fragments(c, HD.train_fragments(c), b) == p2["transfer"]["block_fragments"][b]
                                         for b in BLOCKS},
         "segments": {b: HD.segments(c, b) for b in BLOCKS}, "checkpoint": ITERS,
         "reward_specs": {v: reward_spec(v) for v in VARIANTS + (CONTROL,)},
         "reward_sources_sha256": {v: _rfn_sha(v) for v in VARIANTS + (CONTROL,)},
         "controls": ctrl, "predictions": hcfg()["user_decisions"]["predictions"],
         "prediction_readings": hcfg()["research_parameters"]["prediction_readings"],
         "git_head": _git(), "frozen_utc": _now()}
    bad = [k for k, v in ctrl.items() if not (v["params_equal"] and v["seed_equal"] and v["block_equal"]
                                              and v["iteration"] == ITERS)]
    if bad or not all(p["fragments_equal_v2_transfer"].values()):
        raise RuntimeError(f"controls / fragments differ: {bad} {p['fragments_equal_v2_transfer']}")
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


def _rfn_sha(variant: str) -> str:
    from . import reward as RW
    return RW.resolve(reward_spec(variant))[1]


def _check_plan() -> None:
    p = plan()
    if p["config_sha256"] != R._sha_file(CFG):
        raise RuntimeError("config changed after the plan was frozen")
    for v, sha in p["reward_sources_sha256"].items():
        if _rfn_sha(v) != sha:
            raise RuntimeError(f"reward function {v} changed after the plan was frozen")


# ------------------------------------------------------------------------------------------ smoke
def _expected(variant: str, spec: dict, trace: list[dict]) -> np.ndarray:
    """Independent numpy recomputation of the rewards of a trace (peak reset where the previous step ended)."""
    out = []
    peak = None
    for t in trace:
        if t["peak_in"] is None:          # first step of a visit: the runner starts with an empty reward state
            peak = None
        eb, ea, fees = t["eb"], t["ea"], t["fees"]
        de = ea - eb
        if variant == "fee_bonus":
            r = de - spec["fee_penalty"] * np.maximum(fees, 0.0)
        elif variant == "log_growth":
            r = spec["multiplier"] * (np.log(np.maximum(ea, spec["floor_usd"])) - np.log(np.maximum(eb, spec["floor_usd"])))
        elif variant == "drawdown":
            p0 = eb.copy() if peak is None else np.where(np.isnan(peak), eb, np.maximum(peak, eb))
            p1 = np.maximum(p0, ea)
            r = de - spec["penalty"] * np.maximum((p1 - ea) - (p0 - eb), 0.0)
            peak = np.where(t["done"], np.nan, p1)
        else:
            r = de
        out.append(r * spec["scale"])
    return np.stack(out)


def smoke(log=print) -> dict:
    """2 PPO iterations per reward (Feb s37 configuration) through the runner; reward recomputed from the step
    components; reward spec and function sha written to run.json."""
    import torch
    _check_plan()
    res = {}
    for v in VARIANTS + (CONTROL,):
        d = STUDY / "smoke" / v
        d.mkdir(parents=True, exist_ok=True)
        trace: list = []
        tr = make_trainer(v, "feb", 37, d, log=log, trace=trace)
        tr.train(1, [1])                       # the real training path (1 iteration, checkpoint written)
        # two more rollouts on one engine: the second starts right after the episode ends of the first, so the
        # state handed to its first step shows the per-slot reset inside a visit
        import hlsim
        from . import env as E
        from .hpo_train import env_base_seed
        market, _m = E.make_market(tr.frags[0])
        core = hlsim.HlEnv(market, tr.env_cfg, tr.B, tr.threads)
        st = MR._visit_state(tr, core, env_base_seed(9999, 0))
        st["acc"]["reward_sum"] = 0.0
        tr._rollout(core, st)
        tr._rollout(core, st)
        del core, market
        got = np.stack([t["reward"] for t in trace]).astype(np.float64)
        exp = _expected(v, tr.spec, trace)
        ends = np.stack([t["done"] for t in trace])
        first_after_end = []
        if v == "drawdown":      # peak handed to the step after an episode end must be missing (NaN) for that slot
            for k in range(1, len(trace)):
                prev = ends[k - 1]
                if prev.any() and trace[k]["peak_in"] is not None:
                    first_after_end.append(bool(np.isnan(trace[k]["peak_in"][prev]).all()))
        rec = {"variant": v, "reward_spec": tr.spec, "checkpoint": "ckpt_0001.pt",
               "checkpoint_exists": (d / "ckpt_0001.pt").exists(), "reward_fn_sha256": tr.rfn_sha, "trainer": type(tr).__name__,
               "steps": len(trace), "batch": tr.B, "iterations": tr.it, "decisions": tr.decisions,
               "max_abs_diff_vs_formula": float(np.abs(got - exp).max()),
               "episode_ends": int(ends.sum()), "terminations": int(np.stack([t["term"] for t in trace]).sum()),
               "fees_sum_usd": float(np.stack([t["fees"] for t in trace]).sum()),
               "reward_sum": float(got.sum()), "delta_e_sum_usd": float(np.stack([t["ea"] - t["eb"] for t in trace]).sum()),
               "peak_reset_checked_steps": len(first_after_end), "peak_reset_ok": all(first_after_end) if first_after_end else None,
               "mean_reward_logged": [m["mean_reward"] for m in tr.metrics]}
        R._jw(rec, d / "run.json")
        res[v] = rec
        log(json.dumps({k: rec[k] for k in ("variant", "max_abs_diff_vs_formula", "episode_ends", "fees_sum_usd",
                                            "reward_sum", "delta_e_sum_usd", "peak_reset_ok")}))
        del tr
        torch.cuda.empty_cache()
    R._jw(res, STUDY / "smoke.json")
    R._jw(res, REPORT / "smoke.json")
    return res


def pair_check(block: str = "may", seed: int = 37) -> dict:
    """Pairing check: every reward starts from the same actor weights and its first rollout (first visit of the
    seed's schedule, same env seeds) gives the same equity path as DeltaE (the reward cannot act before the first
    update)."""
    import hlsim
    import torch
    from . import env as E
    from .hpo_train import env_base_seed, visit_sequence
    res = {}
    for v in (CONTROL,) + VARIANTS:
        trace: list = []
        tr = make_trainer(v, block, seed, STUDY / "smoke" / "pair", trace=trace)
        frag = visit_sequence(tr.frags, tr.seed, tr.ipf, 1, tr.order)[0][1]
        market, _m = E.make_market(frag)
        core = hlsim.HlEnv(market, tr.env_cfg, tr.B, tr.threads)
        st = MR._visit_state(tr, core, env_base_seed(tr.seed, 0))
        st["acc"]["reward_sum"] = 0.0
        tr._rollout(core, st)
        w = torch.cat([q.detach().flatten().float().cpu() for q in tr.actor.parameters()])
        res[v] = (w, np.stack([t["eb"] for t in trace]), np.stack([t["ea"] for t in trace]), frag)
        del core, market, tr
    b = res[CONTROL]
    out = {v: {"init_weights_equal": bool(torch.equal(r[0], b[0])), "equity_before_equal": bool(np.array_equal(r[1], b[1])),
               "equity_after_equal": bool(np.array_equal(r[2], b[2])), "fragment": r[3]} for v, r in res.items()}
    R._jw(out, STUDY / "smoke_pairing.json")
    R._jw(out, REPORT / "smoke_pairing.json")
    return out


# ------------------------------------------------------------------------------------------ training
def run_dir(variant: str, block: str, seed: int) -> Path:
    return STUDY / "train" / variant / f"{block}_s{seed}"


def train_tasks() -> list[tuple[str, str, int]]:
    t = [(v, b, s) for b in MAIN + ("feb", "apr") for s in SEEDS for v in VARIANTS]
    return t + [("delta_rerun", "may", 37)]


def run_train(variant: str, block: str, seed: int, log=print) -> dict:
    import torch
    _check_plan()
    rerun = variant == "delta_rerun"
    d = (STUDY / "checks" / f"delta_rerun_{block}_s{seed}") if rerun else run_dir(variant, block, seed)
    rp = d / "run.json"
    if rp.exists() and str(ITERS) in R._j(rp).get("checkpoints", {}):
        return R._j(rp)
    d.mkdir(parents=True, exist_ok=True)
    tr = make_trainer(CONTROL if rerun else variant, block, seed, d, log=log)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    recs = tr.train(ITERS, [ITERS])
    import polars as pl
    from hlhist.io import atomic_write_parquet
    atomic_write_parquet(pl.DataFrame(tr.metrics), d / f"metrics_{tr.it:04d}.parquet")
    rec = {"variant": variant, "block": block, "seed": seed, "params": tr.p, "reward_spec": tr.spec,
           "reward_fn_sha256": tr.rfn_sha, "trainer": type(tr).__name__, "config_sha256": plan()["config_sha256"],
           "checkpoints": {str(r["iteration"]): r for r in recs},
           "train": {"to_iteration": tr.it, "decisions": tr.decisions, "wall_s": round(time.perf_counter() - t0, 1),
                     "micro_final": tr.micro, "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
                     "scaler_sha": R._FEAT.get("scaler_sha"), "fragments": len(tr.frags),
                     "fragment_list_equal_plan": [f for f in tr.frags] == plan()["fragments"][block]},
           "git_head": _git(), "finished_utc": _now()}
    R._jw(rec, rp)
    log(json.dumps({"trained": f"{variant}/{block}_s{seed}", "wall_s": rec["train"]["wall_s"]}))
    del tr
    torch.cuda.empty_cache()
    return rec


def train(worker=None, log=print):
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, t in enumerate(train_tasks()):
        if i % n == k:
            run_train(*t, log=log)


# ------------------------------------------------------------------------------------------ evaluation
def eval_segment(cfg: dict, seg: dict, actors: list, fs, threads: int, device) -> list[dict]:
    """hpo_eval.run_segment with the extra fields for exposure (pos, mark) and the active time of each account."""
    import hlsim
    import torch
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from . import env as E
    from . import hpo_eval as EV
    from .hpo_train import Obs
    env_cfg = EV.segment_env_cfg(cfg, seg, "central")
    market, _ = E.make_market(seg["name"])
    P = len(actors)
    core = hlsim.HlEnv(market, env_cfg, P, threads)
    obs = Obs(env_cfg, fs, device)
    out = core.reset_at([MR.ns(seg["start"])] * P)
    n_steps = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
    F = MR._fields()
    rec = {k: np.zeros((P, n_steps), np.float64) for k in F}
    lev0 = env_cfg["leverages"].index(env_cfg["leverages"][0])
    with torch.no_grad():
        for k in range(n_steps):
            td = obs.td(out)
            acts = np.zeros((P, 4), np.int64)
            for i, a in enumerate(actors):
                if a is None:
                    acts[i] = [0, lev0, 0, 0]
                    continue
                with set_exploration_type(ExplorationType.DETERMINISTIC):
                    acts[i] = a(td[i:i + 1].clone(False))["action"].cpu().numpy()[0]
            out = core.step(np.ascontiguousarray(acts))
            for f in F:
                rec[f][:, k] = np.asarray(out[f], np.float64)
            if (np.asarray(out["terminated"]) | np.asarray(out["truncated"])).all():
                rec = {f: v[:, :k + 1] for f, v in rec.items()}
                break
    term = rec["terminated"].astype(bool)
    lasts = [int(term[i].argmax()) if term[i].any() else rec["equity_after"].shape[1] - 1 for i in range(P)]
    summ = MR._summ(rec, env_cfg, seg)
    for i in range(P):
        summ[i]["active_minutes"] = lasts[i] + 1
        summ[i]["segment_minutes"] = n_steps
        summ[i]["exhausted_at_utc"] = ((HD.utc(seg["start"]) + dt.timedelta(minutes=lasts[i] + 1)).isoformat()
                                       if term[i].any() else None)
    return summ


def block_result(segs: list[dict], env: dict) -> dict:
    from . import hpo_eval as EV
    sc = EV.block_score(segs, float(env["min_equity_terminate_usd"]), float(env["equity0_usd"]))
    w = [s["active_minutes"] for s in segs]
    pnl, fees, fund = (sum(s[k] for s in segs) for k in ("pnl_usd", "fees_usd", "funding_usd"))
    return {"score": sc, "score_permille_day": 1000.0 * sc, "pnl_usd": pnl, "fees_usd": fees, "funding_usd": fund,
            "pnl_before_fees_usd": pnl + fees, "pnl_price_usd": pnl + fees - fund,
            "turnover_usd": sum(s["turnover_usd"] for s in segs), "exhausted": sum(bool(s["exhausted"]) for s in segs),
            "liquidations": sum(s["liquidations"] for s in segs),
            "max_drawdown": max(s["max_drawdown"] for s in segs),
            "exposure_mean_abs": float(np.average([s["exposure_mean_abs"] for s in segs], weights=w)),
            "exposure_mean_signed": float(np.average([s["exposure_mean_signed"] for s in segs], weights=w)),
            "active_minutes": sum(w), "segment_minutes": sum(s["segment_minutes"] for s in segs),
            "active_share": sum(w) / sum(s["segment_minutes"] for s in segs),
            "position_changes": sum(s["position_changes"] for s in segs), "reversals": sum(s["reversals"] for s in segs),
            "minutes_in_position": sum(s["minutes_in_position"] for s in segs),
            "days": sum(s["days"] for s in segs), "segments": segs}


def eval_pair(block: str, seed: int, log=print) -> dict:
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    _check_plan()
    dst = STUDY / "eval" / f"{block}_s{seed}.json"
    if dst.exists():
        return R._j(dst)
    c = MR.transfer_cfg()
    fs, X = R.block_table(c, block)
    fw = HM.FeatureWindow(X)
    names = ["flat", CONTROL, *VARIANTS]
    ck = {CONTROL: control_dir(block, seed) / R._j(control_dir(block, seed) / "run.json")["checkpoints"]["98"]["path"]}
    for v in VARIANTS:
        d = run_dir(v, block, seed)
        ck[v] = d / R._j(d / "run.json")["checkpoints"][str(ITERS)]["path"]
    actors = [None] + [load_eval_actor(ck[n], fw, R.device())[0] for n in names[1:]]
    env = HD.env_config(c, "central")["env"]
    per = {n: [] for n in names}
    t0 = time.perf_counter()
    for seg in HD.segments(c, block):
        s = eval_segment(c, seg, actors, fs, R.threads(), R.device())
        for n, x in zip(names, s):
            per[n].append(x)
    out = {n: block_result(per[n], env) for n in names}
    stored = R._j(control_dir(block, seed) / "run.json")["evals"]["98"]
    out["control_reproduction"] = {
        "stored_score": stored["score"], "stored_pnl_usd": stored["pnl_usd"],
        "score_equal": out[CONTROL]["score"] == stored["score"], "pnl_equal": out[CONTROL]["pnl_usd"] == stored["pnl_usd"],
        "segments_equal": all(a["pnl_usd"] == b["pnl_usd"] and a["fees_usd"] == b["fees_usd"] and
                              a["turnover_usd"] == b["turnover_usd"] for a, b in zip(per[CONTROL], stored["segments"]))}
    v2b = R._j(MR.STUDY / "replay" / f"baselines_{block}.json")["flat"]
    out["flat_check"] = {"pnl_usd": out["flat"]["pnl_usd"], "v2_flat_pnl_usd": v2b["pnl_usd"],
                         "equal": out["flat"]["pnl_usd"] == v2b["pnl_usd"]}
    out["checkpoints"] = {n: {"path": str(p).replace("\\", "/"), "sha256": R._sha_file(p)} for n, p in ck.items()}
    out["eval_s"] = round(time.perf_counter() - t0, 1)
    R._jw(out, dst)
    log(json.dumps({"eval": f"{block}_s{seed}", "repro": out["control_reproduction"],
                    "scores_permille": {n: round(out[n]["score_permille_day"], 4) for n in names}}))
    return out


def eval_rerun_check(log=print) -> dict | None:
    """DeltaE rerun (may s37) vs the stored control: actor weights and the continuous evaluation."""
    import torch
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    d = STUDY / "checks" / "delta_rerun_may_s37"
    dst = d / "comparison.json"
    if dst.exists():
        return R._j(dst)
    if not (d / "run.json").exists():
        return None
    c = MR.transfer_cfg()
    fs, X = R.block_table(c, "may")
    p_new = d / R._j(d / "run.json")["checkpoints"][str(ITERS)]["path"]
    p_old = control_dir("may", 37) / "ckpt_0098.pt"
    a, b = (torch.load(p, map_location="cpu", weights_only=False)["actor"] for p in (p_new, p_old))
    diff = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    actor = load_eval_actor(p_new, HM.FeatureWindow(X), R.device())[0]
    env = HD.env_config(c, "central")["env"]
    segs = []
    for seg in HD.segments(c, "may"):
        segs += eval_segment(c, seg, [actor], fs, R.threads(), R.device())
    r = block_result(segs, env)
    old = R._j(control_dir("may", 37) / "run.json")["evals"]["98"]
    out = {"actor_max_abs_weight_diff": diff, "bit_identical_weights": diff == 0.0,
           "rerun": {k: r[k] for k in ("score_permille_day", "pnl_usd", "fees_usd", "turnover_usd")},
           "stored": {"score_permille_day": 1000 * old["score"], "pnl_usd": old["pnl_usd"],
                      "fees_usd": sum(s["fees_usd"] for s in old["segments"]),
                      "turnover_usd": sum(s["turnover_usd"] for s in old["segments"])}}
    R._jw(out, dst)
    log(json.dumps({"delta_rerun_check": out}))
    return out


def evaluate(worker=None, log=print):
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    tasks = [(b, s) for b in MAIN + ("feb", "apr") for s in SEEDS]
    for i, (b, s) in enumerate(tasks):
        if i % n == k:
            eval_pair(b, s, log=log)
    if k == n - 1:
        eval_rerun_check(log=log)


# ------------------------------------------------------------------------------------------ table
METRICS = ("score_permille_day", "pnl_usd", "pnl_before_fees_usd", "pnl_price_usd", "fees_usd", "funding_usd",
           "turnover_usd", "exposure_mean_abs", "exposure_mean_signed", "max_drawdown", "exhausted", "active_share",
           "position_changes")


def _strip(r: dict) -> dict:
    return {k: r[k] for k in METRICS + ("active_minutes", "segment_minutes", "days")}


def turnover_change(cand: float, ctrl: float) -> dict:
    if ctrl == 0.0:
        return {"relative": None, "absolute_usd": cand - ctrl}
    return {"relative": (cand - ctrl) / ctrl, "absolute_usd": cand - ctrl}


def pair_row(block: str, seed: int) -> dict:
    e = R._j(STUDY / "eval" / f"{block}_s{seed}.json")
    row = {"block": block, "seed": seed, "main": block in MAIN, "flat": _strip(e["flat"]), CONTROL: _strip(e[CONTROL]),
           "control_reproduction": e["control_reproduction"], "flat_check": e["flat_check"]}
    c = e[CONTROL]
    for v in VARIANTS:
        x = e[v]
        row[v] = {**_strip(x),
                  "vs_delta_permille": x["score_permille_day"] - c["score_permille_day"],
                  "vs_flat_permille": x["score_permille_day"] - e["flat"]["score_permille_day"],
                  "better_net": x["score"] > c["score"],
                  "turnover_change": turnover_change(x["turnover_usd"], c["turnover_usd"]),
                  "fees_saved_usd": c["fees_usd"] - x["fees_usd"],
                  "before_fees_change_usd": x["pnl_before_fees_usd"] - c["pnl_before_fees_usd"],
                  "net_change_usd": x["pnl_usd"] - c["pnl_usd"],
                  "smaller_drawdown": x["max_drawdown"] < c["max_drawdown"],
                  "exposure_abs_change": x["exposure_mean_abs"] - c["exposure_mean_abs"]}
    row[CONTROL]["vs_flat_permille"] = c["score_permille_day"] - e["flat"]["score_permille_day"]
    return row


def _summary(rows: list[dict]) -> dict:
    out = {}
    for v in VARIANTS:
        tc = [r[v]["turnover_change"]["relative"] for r in rows if r[v]["turnover_change"]["relative"] is not None]
        out[v] = {"pairs": len(rows), "wins_vs_delta": sum(r[v]["better_net"] for r in rows),
                  "mean_score_permille": float(np.mean([r[v]["score_permille_day"] for r in rows])),
                  "mean_vs_delta_permille": float(np.mean([r[v]["vs_delta_permille"] for r in rows])),
                  "median_turnover_change": float(np.median(tc)) if tc else None,
                  "turnover_pairs_relative": len(tc),
                  "smaller_drawdown": sum(r[v]["smaller_drawdown"] for r in rows),
                  "mean_exposure_abs": float(np.mean([r[v]["exposure_mean_abs"] for r in rows])),
                  "mean_fees_saved_usd": float(np.mean([r[v]["fees_saved_usd"] for r in rows])),
                  "mean_before_fees_change_usd": float(np.mean([r[v]["before_fees_change_usd"] for r in rows])),
                  "mean_net_change_usd": float(np.mean([r[v]["net_change_usd"] for r in rows])),
                  "exhausted": sum(r[v]["exhausted"] for r in rows),
                  "mean_vs_flat_by_block": {b: float(np.mean([r[v]["vs_flat_permille"] for r in rows if r["block"] == b]))
                                            for b in sorted({r["block"] for r in rows})}}
        out[v]["improves_delta"] = bool(out[v]["wins_vs_delta"] >= 3 and out[v]["mean_vs_delta_permille"] > 0) \
            if len(rows) == 4 else None
    out[CONTROL] = {"mean_score_permille": float(np.mean([r[CONTROL]["score_permille_day"] for r in rows])),
                    "mean_exposure_abs": float(np.mean([r[CONTROL]["exposure_mean_abs"] for r in rows])),
                    "exhausted": sum(r[CONTROL]["exhausted"] for r in rows),
                    "mean_vs_flat_by_block": {b: float(np.mean([r[CONTROL]["vs_flat_permille"] for r in rows
                                                                if r["block"] == b])) for b in sorted({r["block"] for r in rows})}}
    return out


def verdicts(main: dict) -> dict:
    fb, lg, dd, de = main["fee_bonus"], main["log_growth"], main["drawdown"], main[CONTROL]
    best = max(VARIANTS, key=lambda v: main[v]["mean_vs_delta_permille"])
    t_ok = fb["median_turnover_change"] is not None and fb["median_turnover_change"] <= -0.25
    n_ok = fb["wins_vs_delta"] >= 3
    out = {"fee_bonus": {"turnover_median_le_-25pct": t_ok, "better_net_ge_3_of_4": n_ok,
                         "verdict": "confirmed" if (t_ok and n_ok) else "rejected",
                         "favourite_highest_mean_improvement": best == "fee_bonus", "highest_mean_improvement": best}}
    if fb["median_turnover_change"] is None:
        out["fee_bonus"]["verdict"] = "unresolved"
    l_dd = lg["smaller_drawdown"] >= 3
    l_w = lg["mean_vs_delta_permille"] < fb["mean_vs_delta_permille"]
    out["log_growth"] = {"smaller_drawdown_ge_3_of_4": l_dd, "mean_improvement_below_fee_bonus": l_w,
                         "verdict": "confirmed" if (l_dd and l_w) else "rejected"}
    d_dd = dd["smaller_drawdown"] >= 3
    d_ex = dd["mean_exposure_abs"] < de["mean_exposure_abs"]
    out["drawdown"] = {"smaller_drawdown_ge_3_of_4": d_dd, "lower_mean_abs_exposure": d_ex,
                       "verdict": "confirmed" if (d_dd and d_ex) else "rejected"}
    for v in VARIANTS:
        out[v]["improves_delta"] = main[v]["improves_delta"]
        out[v]["economic_signal_may_and_june"] = all(main[v]["mean_vs_flat_by_block"][b] > 0 for b in MAIN)
    return out


def table() -> dict:
    rows = [pair_row(b, s) for b in BLOCKS for s in SEEDS if (STUDY / "eval" / f"{b}_s{s}.json").exists()]
    main = [r for r in rows if r["main"]]
    diag = [r for r in rows if not r["main"]]
    sm = _summary(main) if len(main) == 4 else None
    out = {"rows": rows, "summary_main": sm, "summary_diagnostic": _summary(diag) if diag else None,
           "summary_all8": _summary(rows) if len(rows) == 8 else None,
           "verdicts": verdicts(sm) if sm else None,
           "training": {f"{v}/{b}_s{s}": R._j(run_dir(v, b, s) / "run.json")["train"]
                        for v in VARIANTS for b in BLOCKS for s in SEEDS if (run_dir(v, b, s) / "run.json").exists()},
           "delta_rerun_check": eval_rerun_check() if (STUDY / "checks").exists() else None,
           "smoke": R._j(STUDY / "smoke.json") if (STUDY / "smoke.json").exists() else None}
    R._jw(out, STUDY / "table.json")
    R._jw(out, REPORT / "table.json")
    if len(rows) == 8:
        (REPORT / "pairs.md").write_text(markdown_tables(out) + "\n", encoding="utf-8")
    return out


def _pl(x: float, d: int = 2) -> str:
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def markdown_tables(t: dict) -> str:
    """Per-pair tables (Polish number format) for the report."""
    names = {"flat": "FLAT", CONTROL: "ΔE", "fee_bonus": "premia prowizji", "log_growth": "log-wzrost",
             "drawdown": "kara obsunięcia"}
    lines = []
    for r in t["rows"]:
        lines.append(f"\n**{r['block']} s{r['seed']}** ({'główna' if r['main'] else 'diagnostyczna'})\n")
        lines.append("| polityka | ‰/dzień | −ΔE ‰ | −FLAT ‰ | PnL netto | PnL przed prow. | prowizje | funding | obrót USD | "
                     "zmiana obrotu | śr. |ekspozycja| | maks. obsunięcie | wyczerpania | aktywność |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for n in ("flat", CONTROL) + VARIANTS:
            x = r[n]
            dv = "" if n in ("flat", CONTROL) else _pl(x["vs_delta_permille"], 3)
            fl = x.get("vs_flat_permille", 0.0) if n != "flat" else 0.0
            tc = ""
            if n in VARIANTS:
                c = x["turnover_change"]
                tc = (_pl(100 * c["relative"], 1) + " %") if c["relative"] is not None else (_pl(c["absolute_usd"], 0) + " USD")
            lines.append(f"| {names[n]} | {_pl(x['score_permille_day'], 3)} | {dv} | {_pl(fl, 3)} | {_pl(x['pnl_usd'])} | "
                         f"{_pl(x['pnl_before_fees_usd'])} | {_pl(x['fees_usd'])} | {_pl(x['funding_usd'], 3)} | "
                         f"{_pl(x['turnover_usd'], 0)} | {tc} | {_pl(x['exposure_mean_abs'], 3)} | "
                         f"{_pl(100 * x['max_drawdown'], 1)} % | {x['exhausted']} | {_pl(100 * x['active_share'], 1)} % |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.handmade_reward")
    ap.add_argument("cmd", choices=["freeze", "smoke", "pair-check", "train", "eval", "table"])
    ap.add_argument("--worker", default=None)
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    activate()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "freeze":
        p = freeze()
        print(json.dumps({"config_sha256": p["config_sha256"], "controls": {k: v["stored_eval"] for k, v in p["controls"].items()}},
                         indent=1))
    elif a.cmd == "smoke":
        smoke(log=log)
    elif a.cmd == "pair-check":
        print(json.dumps(pair_check(), indent=1))
    elif a.cmd == "train":
        train(a.worker, log=log)
    elif a.cmd == "eval":
        evaluate(a.worker, log=log)
    elif a.cmd == "table":
        t = table()
        print(json.dumps({"summary_main": t["summary_main"], "verdicts": t["verdicts"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
