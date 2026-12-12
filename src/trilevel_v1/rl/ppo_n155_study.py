"""Stage-3 PPO study (configs/rl_ppo_n155_study_v1.json): n155 encoder from the stage-2 weights, fine-tuned by PPO,
log-growth reward, PPO settings searched by Optuna (20 random + TPE, 60 trials first grant).

A trial = 3 trainings (folds 1-3, seed 37) run in parallel by ppo_n155.job with the trial's configuration; value =
mean over the folds of log(equity_end / 1000) of the validation-month replay of the checkpoint chosen on the fold's
2 early-stopping weeks. Ledger trials.json + optuna.db in the run directory; restart resumes the open trial.

  python -m trilevel_v1.rl.ppo_n155_study --plan | --smoke | --run [--total N] | --job NAME FOLD | --status
"""
from __future__ import annotations

import os

os.environ.setdefault("TRILEVEL_PPO_N155_CFG", "configs/rl_ppo_n155_study_v1.json")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from . import ppo_n155 as B  # noqa: E402

SEED = 37
N155 = B.NS5 / "trials" / "n155"
MODULE = "trilevel_v1.rl.ppo_n155_study"


def scfg() -> dict:
    return B.cfg()


def run() -> Path:
    return B.RUN


def n155_dir(fold_id: int, seed: int) -> Path:
    return (N155 if seed == 37 else N155 / f"s{seed}") / f"fold{fold_id}"


def P_of(ppo: dict) -> dict:
    spec = {"family": "n155", "window": int(B.n155_arch()["window"]), "arch": B.n155_arch()}
    if rules().get("freeze_encoder"):
        spec["freeze_encoder"] = True
    pp = dict(ppo)
    pp["reward"] = scfg()["ppo"]["reward"]
    return {"actor": dict(spec), "critic": dict(spec), "ppo": pp}


def table_stage2(fold, X, avail_at):
    """Features scaled with the stage-2 scaler of the fold (the initial weights were fitted on it)."""
    from ..students.market_only import prep
    sc = B._j(n155_dir(fold["id"], SEED) / "scaler.json")
    pp = prep.from_json(sc)
    if prep.sha(pp) != sc["sha"]:
        raise RuntimeError("stage-2 scaler sha mismatch")
    Z = prep.apply(X, pp)
    import hashlib
    return Z, {"fold": fold["id"], "scaler": "stage-2 n155 fold scaler", "scaler_sha": sc["sha"],
               "table_sha256": hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest()[:16]}


def init_from_stage2(fold_id: int, seed: int):
    def init(tr) -> dict:
        import torch
        from . import ppo_nets as PN
        p = n155_dir(fold_id, seed) / "best.pt"
        st = torch.load(p, map_location="cpu", weights_only=False)
        enc = {k[4:]: v for k, v in st["model"].items() if k.startswith("enc.")}
        nets = [m for mod in (tr.actor, tr.critic) for m in mod.modules() if isinstance(m, PN.Net)]
        if len(nets) != 2:
            raise RuntimeError("expected one n155 net in the actor and one in the critic")
        for n in nets:
            n.enc.load_state_dict(enc, strict=True)
            got = n.enc.state_dict()
            if not all(torch.equal(got[k].cpu(), v) for k, v in enc.items()):
                raise RuntimeError("stage-2 encoder weights not loaded exactly")
        import hashlib
        return {"weights": str(p), "checkpoint": st.get("checkpoint"),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "loaded_into": ["actor", "critic"]}
    return init


# ------------------------------------------------------------------------------------------------ ledger
def ledger() -> dict:
    return B._jo(run() / "trials.json") or {"protocol": scfg()["schema"], "total": None, "trials": {}}


def save(L: dict) -> None:
    B._jw(L, run() / "trials.json")


def tdir(name: str, fold_id: int) -> Path:
    return run() / "trials" / name / f"fold{fold_id}"


def study():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(study_name=scfg()["schema"], storage=f"sqlite:///{(run() / 'optuna.db').as_posix()}",
                               direction="maximize", load_if_exists=True)


def sampler(number: int):
    import optuna
    s = int(np.random.SeedSequence([37, 9503, number]).generate_state(1)[0])
    return optuna.samplers.TPESampler(n_startup_trials=int(scfg()["user_decisions"]["study"]["startup_random"]),
                                      multivariate=True, group=True, seed=s)


def ask(st):
    from . import ppo_space as S
    st.sampler = sampler(len(st.trials))
    t = st.ask()
    return t, S.suggest_ppo(t)


def rules() -> dict:
    """Study-v2 rules (configs ... "rules"); empty for v1."""
    return scfg().get("rules", {})


def choose(rec: dict, thr: list[int]):
    """Checkpoint on the ES weeks: best net PnL (ties -> earlier); with the closes rule only among checkpoints with
    >= 1 close (None when there is none)."""
    ok = [t for t in thr if not rules().get("min_closes") or rec["es"][str(t)]["closes"] >= int(rules()["min_closes"])]
    return max(ok, key=lambda t: (rec["es"][str(t)]["pnl_usd"], -t)) if ok else None


def value(name: str) -> tuple[float, list[dict]]:
    out = []
    for f in B.folds():
        r = B._jo(tdir(name, f["id"]) / "run.json")
        if rules().get("min_closes") and (not r or not r.get("done")):
            out.append({"fold": f["id"], "chosen": None, "val_pnl_usd": None, "closes": None, "admissible": False,
                        "skipped": "not computed: an earlier fold of the trial is inadmissible"})
            continue
        if r is None:
            raise FileNotFoundError(tdir(name, f["id"]) / "run.json")
        if r.get("chosen") is None:
            out.append({"fold": f["id"], "chosen": None, "val_pnl_usd": None, "closes": None, "admissible": False,
                        "es_pnl": {k: v["pnl_usd"] for k, v in r["es"].items()},
                        "es_closes": {k: v["closes"] for k, v in r["es"].items()}})
            continue
        e = float(B.env_cfg()["equity0_usd"]) + float(r["val"]["pnl_usd"])     # one segment per period
        out.append({"fold": f["id"], "chosen": r["chosen"], "val_pnl_usd": r["val"]["pnl_usd"], "equity_end": e,
                    "log_growth": math.log(max(e, 1e-6) / B.env_cfg()["equity0_usd"]), "closes": r["val"]["closes"],
                    "fees_usd": r["val"]["fees_usd"], "es_pnl": {k: v["pnl_usd"] for k, v in r["es"].items()},
                    "es_closes": {k: v["closes"] for k, v in r["es"].items()},
                    "admissible": not rules().get("min_closes") or r["val"]["closes"] >= int(rules()["min_closes"])})
    if not all(x["admissible"] for x in out):
        return float(rules()["inadmissible_value"]), out
    return float(np.mean([x["log_growth"] for x in out])), out


def job(name: str, fold_id: int) -> dict:
    rec = ledger()["trials"][name]
    return B.job(fold_id, SEED, P_=P_of(rec["ppo"]), dir_=tdir(name, fold_id), table_fn=table_stage2,
                 init=init_from_stage2(fold_id, SEED), label=f"{name}/fold{fold_id}", choose=choose)


def fold_admissible(name: str, fid: int) -> bool | None:
    """None while the fold is not done; with the closes rule False when the fold has no admissible checkpoint or
    its validation month has fewer closes than required."""
    r = B._jo(tdir(name, fid) / "run.json")
    if not r or not r.get("done"):
        return None
    if not rules().get("min_closes"):
        return True
    return r.get("chosen") is not None and r["val"]["closes"] >= int(rules()["min_closes"])


def _launch(name: str, fids: list[int]) -> dict:
    logs = run() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = {}
    for fid in fids:
        out = open(logs / f"{name}_fold{fid}.log", "a", encoding="utf-8")
        p = subprocess.Popen([sys.executable, "-m", MODULE, "--job", name, str(fid)], stdout=out,
                             stderr=subprocess.STDOUT, env=dict(os.environ, TRILEVEL_PPO_N155_CFG=str(B.CFG)))
        procs[fid] = (p, out)
    return procs


def run_trial(name: str, log=B.log) -> bool:
    """With the closes rule (user 2026-12-11): fold 1 first; folds 2 and 3 only when fold 1 is admissible, run in
    parallel, the sibling stopped as soon as one of them is inadmissible (the trial value is then -1 anyway).
    Stopped folds keep their checkpoints (resumable) and are recorded as skipped."""
    ids = [f["id"] for f in B.folds()]
    stages = [ids[:1], ids[1:]] if rules().get("min_closes") else [ids]
    ok = True
    for st in stages:
        todo = [fid for fid in st if fold_admissible(name, fid) is None]
        procs = _launch(name, todo)
        stop = False
        while procs:
            for fid in list(procs):
                p, out = procs[fid]
                if p.poll() is None:
                    continue
                out.close()
                del procs[fid]
                if p.returncode != 0 and not stop:
                    ok = False
                    log(f"{name}/fold{fid} exit {p.returncode}")
                elif fold_admissible(name, fid) is False:
                    stop = True
            if stop:
                for fid, (p, out) in procs.items():
                    p.kill()
                    p.wait()
                    out.close()
                    log(f"{name}/fold{fid} stopped: another fold of the trial is inadmissible")
                procs = {}
            time.sleep(5)
        if not ok:
            return False
        if any(fold_admissible(name, fid) is False for fid in st):
            log(f"{name}: inadmissible after folds {st}; remaining folds skipped")
            return True
    return ok


def run_study(total: int | None) -> None:
    B._keep_awake(True)
    try:
        L = ledger()
        if total is not None:
            L["total"] = int(total)
            save(L)
        if L["total"] is None:
            raise SystemExit("no budget granted: --total N")
        st = study()
        while True:
            open_ = [n for n, r in L["trials"].items() if r["state"] == "RUNNING"]
            if open_:
                name = open_[0]
            elif len(L["trials"]) < L["total"]:
                t, ppo = ask(st)
                name = f"p{t.number:03d}"
                L["trials"][name] = {"number": t.number, "state": "RUNNING", "ppo": ppo, "params": t.params,
                                     "origin": "random" if t.number < scfg()["user_decisions"]["study"]["startup_random"]
                                     else "TPE", "start": B.now()}
                save(L)
            else:
                break
            rec = L["trials"][name]
            B.log(f"{name} ({rec['origin']}) {json.dumps(rec['ppo'])}")
            ok = run_trial(name)
            try:
                v, per = value(name) if ok else (None, None)
            except Exception as e:                           # noqa: BLE001
                ok, v, per = False, None, repr(e)
            if ok and v is not None and math.isfinite(v):
                st.tell(rec["number"], v)
                rec.update(state="COMPLETE", value=v, folds=per, end=B.now())
            else:
                import optuna
                st.tell(rec["number"], state=optuna.trial.TrialState.FAIL)
                rec.update(state="FAIL", error=per, end=B.now())
            save(L)
            best = max((r for r in L["trials"].values() if r["state"] == "COMPLETE"), key=lambda r: r["value"],
                       default=None)
            B.log(f"{name}: value {rec.get('value')} | "
                  + " ".join((f"f{x['fold']} {x['val_pnl_usd']:+.1f} USDC ({x['closes']} closes)" if x["chosen"] is not None
                            else (f"f{x['fold']} skipped" if x.get("skipped") else f"f{x['fold']} no ES checkpoint with a close")) for x in (per or []) if isinstance(x, dict))
                  + (f" | leader p{best['number']:03d} {best['value']:.5f}" if best else ""))
    finally:
        B._keep_awake(False)


def status() -> dict:
    L = ledger()
    rows = sorted(((n, r) for n, r in L["trials"].items()), key=lambda x: x[0])
    done = [r for _, r in rows if r["state"] == "COMPLETE"]
    best = max(done, key=lambda r: r["value"], default=None)
    return {"total": L["total"], "complete": len(done), "failed": sum(r["state"] == "FAIL" for _, r in rows),
            "running": [n for n, r in rows if r["state"] == "RUNNING"],
            "leader": None if best is None else {"trial": f"p{best['number']:03d}", "value": best["value"],
                                                 "folds": [(x["fold"], x["val_pnl_usd"], x["closes"]) for x in best["folds"]],
                                                 "ppo": best["ppo"]},
            "admissible": sum(all(x.get("admissible", True) for x in r["folds"]) for r in done)}


def plan_write() -> dict:
    from . import ppo_space as S
    p = {"protocol": scfg()["schema"], "config_sha256": B.hashlib.sha256(B.CFG.read_bytes()).hexdigest(),
         "space": S.describe()["ppo"], "env": B.env_cfg(), "thresholds": B.THR,
         "folds": [{**f, "fragments": len(B.fold_fragments(f)), **B.eval_periods(f)} for f in B.folds()],
         "n155_weights": {str(f["id"]): str(n155_dir(f["id"], SEED) / "best.pt") for f in B.folds()}}
    old = B._jo(run() / "plan.json")
    if old is None:
        B._jw({**p, "written": B.now()}, run() / "plan.json")
    elif {k: v for k, v in old.items() if k not in ("written", "config_sha256")} != \
            {k: v for k, v in p.items() if k != "config_sha256"}:
        raise RuntimeError("plan.json differs from the current configuration")
    return p


def smoke() -> None:
    """Short training of one fold with the s00 PPO settings, stage-2 initialisation checked against n155."""
    ppo = {"num_envs": 1024, "rollout_len": 60, "ppo_epochs": 4, "minibatch": 4096, "gamma": 0.999, "gae_lambda": 0.95,
           "clip_epsilon": 0.2, "entropy_coef": 0.01, "critic_loss": "smooth_l1", "critic_coef": 1.0, "value_clip": None,
           "adv_norm": "both", "grad_clip": 1.0, "optimizer": "adam", "lr_actor": 3e-4, "lr_critic": 3e-4,
           "weight_decay": 0.0, "beta1": 0.9, "beta2": 0.999, "adam_eps": 1e-8}
    L = ledger()
    L["trials"]["smoke"] = {"number": -1, "state": "SMOKE", "ppo": ppo}
    save(L)
    d = run() / "smoke"
    ppo["reward"] = scfg()["ppo"]["reward"]
    r = B.job(1, SEED, P_=P_of(ppo), dir_=d, table_fn=table_stage2, init=init_from_stage2(1, SEED), label="smoke",
              smoke=True, choose=choose)
    if rules().get("freeze_encoder"):
        import torch
        st = torch.load(n155_dir(1, SEED) / "best.pt", map_location="cpu", weights_only=False)
        ref = {k[4:]: v for k, v in st["model"].items() if k.startswith("enc.")}
        ck = torch.load(d / r["checkpoints"][str(max(int(k) for k in r["checkpoints"]))]["path"],
                        map_location="cpu", weights_only=False)
        n = 0
        for k, v in [*ck["actor"].items(), *ck["critic"].items()]:
            if ".enc." in k:
                kk = k.split(".enc.", 1)[1]
                if kk in ref:
                    if not torch.equal(v.float().cpu(), ref[kk].float()):
                        raise RuntimeError(f"frozen encoder changed: {k}")
                    n += 1
        if n != 2 * len(ref):
            raise RuntimeError(f"frozen encoder check covered {n} of {2 * len(ref)} tensors")
        print(json.dumps({"frozen_encoder_tensors_equal": n}))
    print(json.dumps({"init": r.get("init"), "val": r.get("val", {}).get("pnl_usd"), "chosen": r["chosen"]}))
    L = ledger()
    L["trials"].pop("smoke")
    save(L)


def main(argv=None) -> int:
    try:
        from ..featgen.campaign4 import high_qos
        high_qos()
    except Exception:                                        # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--total", type=int)
    ap.add_argument("--job", nargs=2)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    if a.plan:
        p = plan_write()
        print(json.dumps({k: v for k, v in p.items() if k not in ("env", "space")}, indent=1))
    if a.smoke:
        smoke()
    if a.job:
        job(a.job[0], int(a.job[1]))
    if a.run:
        plan_write()
        run_study(a.total)
    if a.status:
        print(json.dumps(status(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
