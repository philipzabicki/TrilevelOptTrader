"""New MLP HPO with the closed-position score (configs/rl_mlp_oracle_v5.json).

    python -m trilevel_v1.rl.mlp_oracle5 counts     # rows, replay grid (no training)
    python -m trilevel_v1.rl.mlp_oracle5 study      # 3 enqueued v4 trials + 25 random + 75 TPE, 3 seeds each, resumable
    python -m trilevel_v1.rl.mlp_oracle5 report     # reports/rl_mlp_oracle_v5.md + csv

v4 pipeline and recipe (mlp_oracle4: space, network, one epoch on the whole development, replay on
[2026-08-01, 2026-11-03) from 10 000 USDC). The score of a seed is closed_score.seed_score; a trial is told the mean
of its three seeds with the constraint min_closes (>= 1 real close on every seed, closed_score.set_optuna_constraint
before tell). Trials 0-2 are the v4 trials 73, 44, 58 (enqueue_trial, outside the budget of 100), 3-27 RandomSampler,
28-102 TPESampler(n_startup_trials=0). August-November is the period of economic selection.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import polars as pl

from . import closed_score as CS
from . import data as rldata
from . import mlp_oracle as V1
from . import mlp_oracle3 as M3
from . import mlp_oracle4 as M4

CFG = Path("configs/rl_mlp_oracle_v5.json")
OUT = rldata.RL_ROOT / "runs" / "mlp_oracle_v5"
V4_RUN = Path(os.environ.get("TRILEVEL_MLP_V4_RUN", rldata.WT_ROOT.parent / "TrilevelOptTrader-mlp4" / "data" / "rl"
                             / "runs" / "mlp_oracle_v4"))
V4_RESCORE = Path(os.environ.get("TRILEVEL_MLP_V4_RESCORE", rldata.WT_ROOT.parent / "TrilevelOptTrader-mlp4r" / "data"
                                 / "rl" / "runs" / "mlp_oracle_v4_rescore" / "rescore.json"))
STUDY = "rl_mlp_oracle_v5"
SEEDS = (37, 38, 39)
SEED0 = 37
START_V4 = (73, 44, 58)
N_START, N_RANDOM, N_TPE = len(START_V4), 25, 75
TOTAL = N_START + N_RANDOM + N_TPE                          # 103 configurations, 309 trainings

_j, _jw, _pw, sha_file, now, log, ns = V1._j, V1._jw, V1._pw, V1.sha_file, V1.now, V1.log, V1.ns
suggest, canon, cfg_id, describe = M4.suggest, M4.canon, M4.cfg_id, M4.describe


def cfg() -> dict:
    return _j(CFG)


def phase_of(number: int) -> str:
    if number < N_START:
        return "v4_start"
    return "random" if number < N_START + N_RANDOM else "tpe"


def make_sampler(number: int):
    """Sampler of trial `number` (a new one per trial, seed 37 + number)."""
    import optuna
    if phase_of(number) == "tpe":
        return optuna.samplers.TPESampler(n_startup_trials=0, seed=SEED0 + number)
    return optuna.samplers.RandomSampler(seed=SEED0 + number)


def start_params() -> list:
    """Flat Optuna parameters of v4 trials 73, 44, 58 (config, checked equal to the v4 ledger when it is present)."""
    st = cfg()["start_trials"]
    if [s["v4_trial"] for s in st] != list(START_V4):
        raise RuntimeError("config start_trials are not v4 trials 73, 44, 58 in this order")
    led = _j(V4_RUN / "ledger.json")
    if led is not None:
        by = {t["number"]: t for t in led["trials"]}
        for s in st:
            if by[s["v4_trial"]]["optuna_params"] != s["optuna_params"] or by[s["v4_trial"]]["cfg_id"] != s["v4_cfg_id"]:
                raise RuntimeError(f"start trial {s['v4_trial']} differs from the v4 ledger")
    return [dict(s["optuna_params"]) for s in st]


# ================================================================================================ context
class Context(M4.Context):
    """M4.Context with the v5 output (scaler) and the v5 replay bounds; identical rows / scaler / targets / grid."""

    def __init__(self, device: str = "cuda"):
        torch = V1.setup_torch()
        from trilevel_v1 import oracle_budget as ob
        from trilevel_v1.market import horizon
        from trilevel_v1.students import common as SC
        from trilevel_v1.students.market_only import prep
        self.torch, self.dev = torch, device
        self.data = M3.Data(with_holdout=True)
        d = self.data
        m = SC.load_eval_market(V1.EVAL_MARKET_RUN / "eval_market.npz")
        self.hz = horizon(m)
        self.g = ob.prepare(self.hz, terminal="mtm_v2")
        self.h0 = d.grid.n
        a, b = cfg()["technical"]["replay_utc"]
        if int(m.t_ns[0]) != ns(a) or int(m.t_ns[-1]) + V1.NS_MIN != ns(b) or self.g.equity0 != 10000.0:
            raise RuntimeError("replay grid bounds / equity")
        if not np.array_equal(d.minute[self.h0:self.h0 + self.g.n], m.t_ns):
            raise RuntimeError("replay feature minutes != replay market minutes")
        self.t_ns = m.t_ns
        self.rows = d.final_rows
        if int(self.rows[-1]) + 1 >= self.h0 or ns("2026-08-01T00:00:00Z") != int(d.minute[self.h0]):
            raise RuntimeError("training rows reach beyond the development")
        self.pp = prep.fit(d.X, self.rows)
        self.pp["sha"] = prep.sha(self.pp)
        self.scaler_file = OUT / "scalers" / "development.json"
        _jw(prep.to_json(self.pp, d.names), self.scaler_file)
        self.scaler_sha256 = sha_file(self.scaler_file)
        self.Z = torch.from_numpy(prep.apply(d.X[:self.h0 + self.g.n], self.pp)).to(device)
        self.bufs = M4._Q(torch.from_numpy(d.q).to(device))
        self.rc = M4.recipe()
        self.dec = np.arange(self.g.L, dtype=np.int64)


# ================================================================================================ one seed
def closed(ctx, ex: dict, rp: dict, label: str) -> dict:
    """Closed-position score of an executed seed (the same trades booked once more by replay.py, mtm_v2)."""
    from trilevel_v1.replay import replay
    rep = replay(ctx.hz, ex["trades"], ctx.g.equity0, run_id=label, terminal="mtm_v2")
    sc = CS.seed_score(rep.trades, rep.summary, ctx.g.equity0)
    # PnL / counts identical; fees / funding of the score are sums of the trade rows, reconciled with the ledger
    # totals within closed_score.TOL_USDC (as in seed_score itself)
    eq = {"pnl": sc["pnl_mtm_usdc"] == rp["pnl_usdc"], "fees": abs(sc["fees"] - rp["fees"]) <= CS.TOL_USDC,
          "funding": abs(sc["funding"] - rp["funding"]) <= CS.TOL_USDC, "openings": sc["openings"] == rp["openings"],
          "closes": sc["closes"] == rp["closes_real"]}
    if not all(eq.values()):
        raise RuntimeError(f"{label}: closed-score booking differs from the economics {eq}")
    return sc


def run_seed(ctx, p: dict, seed: int, root: Path) -> dict:
    """One seed: train from scratch, write weights and raw predictions (sha before execution), replay the period of
    economic selection, closed-position score. A complete result.json is reused (never retrained)."""
    torch = ctx.torch
    cid = cfg_id(p)
    d = root / cid / f"s{seed}"
    res = _j(d / "result.json")
    if res and res.get("complete"):
        if canon(res["params"]) != canon(p) or res["seed"] != seed or res["cfg_id"] != cid:
            raise RuntimeError(f"{d}: stored result of different inputs")
        return res
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    run = M4.Run(ctx, p, seed)
    if not run.train_epoch():
        raise RuntimeError(f"{cid} s{seed}: non-finite loss / gradient {run.aborted} -- no rule in the plan for this "
                           f"case; the series stops")
    t1 = time.perf_counter()
    lg = run.logits(ctx.dec + ctx.h0)
    eval_s = time.perf_counter() - t1
    wsha = run.save(d / "ckpt.pt", {"scaler_sha": ctx.pp["sha"], "scaler_file_sha256": ctx.scaler_sha256})
    pf = M3.pred_frame(ctx.dec + ctx.h0, lg).with_columns(pl.Series("holdout_row", ctx.dec),
                                                          pl.Series("minute_ns", ctx.t_ns[ctx.dec]))
    _pw(pf, d / "prediction.parquet")
    psha = sha_file(d / "prediction.parquet")
    t2 = time.perf_counter()
    sides = pf["side"].to_numpy()
    label = f"mlp5_{cid}_s{seed}"
    rp, ex, ec = M4.replay(ctx, sides, label)
    if sha_file(d / "prediction.parquet") != psha:
        raise RuntimeError("prediction changed during execution")
    sc = closed(ctx, ex, rp, label)
    _pw(pl.DataFrame({"entry_idx": ex["trades"]["entry"].astype(np.int64),
                      "exit_idx": ex["trades"]["exit"].astype(np.int64),
                      "side": ex["trades"]["side"].astype(np.int8), "terminal": ex["trades"]["terminal"]}),
        d / "trades.parquet")
    _pw(pl.DataFrame(ec["equity_hourly"]), d / "equity_hourly.parquet")
    norms = np.asarray(run.norms, np.float64)
    _pw(pl.DataFrame({"step": np.arange(len(norms), dtype=np.int32), "grad_norm": norms,
                      "clipped": np.asarray(run.clipped, bool)}), d / "grad_norms.parquet")
    res = {"cfg_id": cid, "params": canon(p), "seed": seed, "recipe": ctx.rc, "training_rows": run.N,
           "training_rows_range": [int(ctx.rows[0]), int(ctx.rows[-1])], "steps": run.step,
           "steps_per_epoch": run.spe, "warmup_steps": run.warm, "n_params": run.n_params,
           "train_loss_mean": run.loss_sum / max(1, run.N), "grad_norm": M3.norm_stats(norms),
           "clipped_steps": int(np.sum(run.clipped)), "clipped_share": float(np.mean(run.clipped)),
           "scaler": str(ctx.scaler_file), "scaler_sha256": ctx.scaler_sha256, "scaler_sha": ctx.pp["sha"],
           "weights": str(d / "ckpt.pt"), "weights_sha256": wsha, "prediction": str(d / "prediction.parquet"),
           "prediction_sha256": psha, "replay_utc": cfg()["technical"]["replay_utc"], "replay": rp,
           "closed_score": sc, "executor_refused_rows": int(ex["refused_rows"]),
           "train_s": run.train_s, "eval_s": eval_s, "replay_s": time.perf_counter() - t2,
           "wall_s": time.perf_counter() - t0, "peak_vram_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
           "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9, "t": now(), "complete": True}
    _jw(res, d / "result.json")
    del run
    torch.cuda.empty_cache()
    return res


def seed_record(r: dict) -> dict:
    rp, sc = r["replay"], r["closed_score"]
    return {"score_usdc": sc["score_usdc"], "closes": sc["closes"], "openings": sc["openings"],
            "realized_price_closed": sc["realized_price_closed"], "fees": sc["fees"], "fee_open": sc["fee_open"],
            "funding_closed": sc["funding_closed"], "funding_open": sc["funding_open"],
            "funding_open_counted": sc["funding_open_counted"], "funding": sc["funding"],
            "open_at_end": sc["open_at_end"], "open_side": sc["open_side"], "unrealized_open": sc["unrealized_open"],
            "pnl_mtm_usdc": sc["pnl_mtm_usdc"], "trades": rp["trades"], "reversals": rp["reversals"],
            "time_share_position": rp["time_share_position"], "side_share_prediction": rp["side_share_prediction"],
            "n_params": r["n_params"], "train_loss_mean": r["train_loss_mean"], "clipped_share": r["clipped_share"],
            "train_s": r["train_s"], "weights_sha256": r["weights_sha256"],
            "prediction_sha256": r["prediction_sha256"], "dir": str(Path(r["weights"]).parent)}


def check_seeds(per: dict, p: dict) -> None:
    """Exactly one complete result for each of seeds 37, 38, 39, of this configuration (else the trial is not told)."""
    if sorted(per) != sorted(str(s) for s in SEEDS):
        raise RuntimeError(f"trial seeds {sorted(per)} != {list(SEEDS)}: not told")
    cid = cfg_id(p)
    for s, r in per.items():
        if not (r and r.get("complete") and int(r["seed"]) == int(s) and r["cfg_id"] == cid
                and canon(r["params"]) == canon(p) and "closed_score" in r):
            raise RuntimeError(f"seed {s} of {cid} is not one complete result of this configuration: not told")


def run_config(ctx, p: dict, root: Path, log=log) -> dict:
    per = {}
    for sd in SEEDS:
        r = run_seed(ctx, p, sd, root)
        per[str(sd)] = r
        log(f"  seed {sd}: score {r['closed_score']['score_usdc']:.2f} closes {r['closed_score']['closes']} "
            f"PnL mtm {r['replay']['pnl_usdc']:.2f} fees {r['replay']['fees']:.2f} ({r['wall_s']:.0f}s)")
    return per


# ================================================================================================ plan
def plan() -> dict:
    cur = {"config_sha256": sha_file(CFG), "features_sha256": _j(V1.FEAT_DIR / "meta.json")["sha256"],
           "target_t68_content_sha256": _j(M3.V1_RUN / "targets" / M4.HEAD / "manifest.json")["files"]["content_sha256"],
           "v3_plan_sha256": sha_file(M4.V3_RUN / "plan.json"), "v4_ledger_sha256": sha_file(V4_RUN / "ledger.json"),
           "closed_score_sha256": sha_file(Path(CS.__file__))}
    pl_ = _j(OUT / "plan.json")
    if pl_ is None:
        pl_ = dict(cur, recipe=M4.recipe(), start_params=start_params(),
                   code_sha256={p: sha_file(Path(__file__).parent / p) for p in ("mlp_oracle5.py", "mlp_oracle4.py")},
                   budget={"start": N_START, "random": N_RANDOM, "tpe": N_TPE, "total": TOTAL, "seeds": list(SEEDS)},
                   t=now(), note="frozen before the FLAT replay and the first trial")
        _jw(pl_, OUT / "plan.json")
    elif {k: pl_[k] for k in cur} != cur:
        raise RuntimeError("plan inputs changed (config / features / targets / v3-v4 artefacts / closed_score)")
    return pl_


# ================================================================================================ study driver
def ledger_add(path: Path, rec: dict) -> None:
    led = _j(path) or {"schema": "rl-mlp-oracle-v5-ledger-1.0", "trials": []}
    led["trials"] = [t for t in led["trials"] if t["number"] != rec["number"]] + [rec]
    led["trials"].sort(key=lambda t: t["number"])
    _jw(led, path)


def finish_trial(s, number: int, p: dict, per: dict) -> dict:
    """Seed check -> trial_score -> constraint -> tell (the only way a trial of this study is completed)."""
    import optuna
    check_seeds(per, p)
    ts = CS.trial_score({k: per[k]["closed_score"] for k in per})
    fz = s._storage.get_trial(s._storage.get_trial_id_from_study_id_trial_number(s._study_id, number))
    key = f"constraints:{CS.CONSTRAINT_KEY}"
    if key in fz.system_attrs:                    # set before an interruption that came before tell
        if float(fz.system_attrs[key]) != float(ts["constraint"]):
            raise RuntimeError(f"trial {number}: stored constraint {fz.system_attrs[key]} != {ts['constraint']}")
    else:
        CS.set_optuna_constraint(optuna.trial.Trial(s, fz._trial_id), ts)
    s.tell(number, ts["accounting_mean"])
    return ts


def drive(st: str, runner, ledger: Path, starts: list, n_random: int = N_RANDOM, n_tpe: int = N_TPE,
          log=log) -> list:
    """The study loop used by the launcher. runner(p) -> {seed: result} for seeds 37 / 38 / 39."""
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_start = len(starts)
    total = n_start + n_random + n_tpe
    optuna.create_study(study_name=STUDY, storage=st, direction="maximize", load_if_exists=True)
    s0 = optuna.load_study(study_name=STUDY, storage=st)
    have = s0.get_trials(deepcopy=False)
    for i, p in enumerate(starts):                # enqueue the start trials once, in order (trial numbers 0..n-1)
        if i < len(have):
            if have[i].system_attrs.get("fixed_params", have[i].params) != p:
                raise RuntimeError(f"trial {i} is not start trial {i}")
        else:
            s0.enqueue_trial(p, skip_if_exists=False)
    phases = lambda k: "v4_start" if k < n_start else ("random" if k < n_start + n_random else "tpe")
    while True:
        s0 = optuna.load_study(study_name=STUDY, storage=st)
        trials = s0.get_trials(deepcopy=False)
        done = [t for t in trials if t.state == TrialState.COMPLETE]
        if len(done) >= total:
            break
        bad = [t.number for t in trials if t.state not in (TrialState.COMPLETE, TrialState.RUNNING,
                                                           TrialState.WAITING)]
        if bad:
            raise RuntimeError(f"unexpected trial state in the study: {bad}")
        run = [t for t in trials if t.state == TrialState.RUNNING]
        if len(run) > 1:
            raise RuntimeError("more than one RUNNING trial")
        if run:
            number, flat = run[0].number, dict(run[0].params)
            s = s0
            log(f"resume trial {number}")
        else:
            wait = [t for t in trials if t.state == TrialState.WAITING]
            k = min(t.number for t in wait) if wait else len(trials)
            ph = phases(k)
            if ph == "tpe" and len(done) != k:
                raise RuntimeError(f"TPE trial {k} before all {k} earlier trials are COMPLETE")
            if ph != "v4_start" and wait:
                raise RuntimeError("WAITING trial outside the start phase")
            samp = (optuna.samplers.TPESampler(n_startup_trials=0, seed=SEED0 + k) if ph == "tpe"
                    else optuna.samplers.RandomSampler(seed=SEED0 + k))
            s = optuna.load_study(study_name=STUDY, storage=st, sampler=samp)
            ot = s.ask()
            if ot.number != k:
                raise RuntimeError(f"asked trial {ot.number}, expected {k}")
            flat = suggest(ot)
            number = ot.number
            if ph == "v4_start" and flat != starts[number]:
                raise RuntimeError(f"start trial {number}: suggested parameters differ from the enqueued ones")
        ph = phases(number)
        log(f"trial {number} ({ph}) {describe(flat)}")
        t0 = time.perf_counter()
        per = runner(flat)
        ts = finish_trial(s, number, flat, per)
        rec = {"number": number, "phase": ph,
               "origin": (f"v4 trial {START_V4[number]}" if ph == "v4_start" and len(starts) == N_START
                          else ph),
               "in_budget": ph != "v4_start",
               "sampler": {"v4_start": "enqueue_trial (RandomSampler, all parameters fixed)",
                           "random": "RandomSampler", "tpe": "TPESampler(n_startup_trials=0)"}[ph],
               "sampler_seed": SEED0 + number, "training_seeds": list(SEEDS), "optuna_params": flat,
               "cfg_id": cfg_id(flat), "params": canon(flat), **ts,
               "seeds": {k: seed_record(per[k]) for k in sorted(per)},
               "wall_s": time.perf_counter() - t0, "t": now()}
        ledger_add(ledger, rec)
        v = "-" if ts["value"] is None else f"{ts['value']:.2f}"
        log(f"trial {number}: {ts['status']} value {v} (accounting {ts['accounting_mean']:.2f}, closes "
            f"{ts['closes']}) ({rec['wall_s']:.0f}s)")
    led = _j(ledger)
    if [t["number"] for t in led["trials"]] != list(range(total)):
        raise RuntimeError(f"ledger does not hold exactly trials 0-{total - 1}")
    return led["trials"]


def leader(trials: list, st: str | None = None) -> dict:
    """Best admissible trial (closed_score.ranking over every trial) and the Optuna best_trial check."""
    by = {t["number"]: t for t in trials}
    w = CS.winner(by)
    out = {"winner": w, "rule": "best admissible mean closed-position score over seeds 37 / 38 / 39 on "
           "[2026-08-01, 2026-11-03) (ties -> earlier trial); no admissible trial -> no winner"}
    bud = {n: t for n, t in by.items() if t["in_budget"]}
    out["winner_in_budget"] = CS.winner(bud) if bud else None
    if st is not None:
        import optuna
        s = optuna.load_study(study_name=STUDY, storage=st)
        try:
            b = s.best_trial
            out["optuna_best_trial"] = b.number
            out["optuna_best_value"] = b.value
        except ValueError:
            out["optuna_best_trial"] = None
        ok = (out["optuna_best_trial"] == w) or (w is not None and out["optuna_best_trial"] is not None
                                                 and by[out["optuna_best_trial"]]["value"] == by[w]["value"])
        out["optuna_agrees"] = bool(ok)
        if not ok:
            raise RuntimeError(f"Optuna best_trial {out['optuna_best_trial']} != winner {w}")
    return out


def storage() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(OUT / 'optuna.db').as_posix()}"


def flat_reference(ctx) -> dict:
    f = OUT / "flat.json"
    r = _j(f)
    if r:
        return r
    out, ex, _ = M4.replay(ctx, np.zeros(ctx.g.L, np.int8), "mlp5_flat")
    sc = closed(ctx, ex, out, "mlp5_flat")
    r = {"t": now(), "rule": "FLAT on every decision row of the replay grid", **out, "closed_score": sc,
         "status": CS.ADMISSIBLE if sc["closes"] >= CS.MIN_CLOSES else CS.INADMISSIBLE}
    _jw(r, f)
    return r


def study(log=log) -> dict:
    plan()
    ctx = Context()
    _jw({"t": now(), **ctx.counts()}, OUT / "data_counts.json")
    flat_reference(ctx)
    st = storage()
    trials = drive(st, lambda p: run_config(ctx, p, OUT / "runs", log), OUT / "ledger.json", start_params(), log=log)
    w = leader(trials, st)
    if w["winner"] is not None:
        t = [x for x in trials if x["number"] == w["winner"]][0]
        w.update({"cfg_id": t["cfg_id"], "params": t["params"], "value": t["value"],
                  "dirs": {s: t["seeds"][s]["dir"] for s in t["seeds"]}})
    w.update({"t": now(), "scaler": str(OUT / "scalers" / "development.json"), "optuna_db": str(OUT / "optuna.db"),
              "study": STUDY})
    _jw(w, OUT / "winner.json")
    log(f"winner: {w['winner']}")
    return w


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.mlp_oracle5")
    ap.add_argument("cmd", choices=["counts", "study", "report"])
    a = ap.parse_args(argv)
    if a.cmd == "counts":
        print(json.dumps(Context().counts(), indent=1))
    elif a.cmd == "study":
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
        study()
    else:
        from . import mlp_oracle5_report as R
        R.write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
