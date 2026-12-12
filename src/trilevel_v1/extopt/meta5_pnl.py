"""PnL rescoring of the meta-study v5 trials (user decisions 2026-12-11; configs/meta5_pnl_v1.json).

Stages 1 and 2 move to a PnL objective. First step: rescore the existing trials of trilevel_meta_v5 without new
Oracle paths, labels or feature selections:
  * the Student of every fold is retrained with the meta-study recipe (same seed, same dense checkpoints, same
    CE patience stop: the set of checkpoints is unchanged); the reproduction is checked against the stored run
    (early-stopping CE history and the stored validation scores of the CE-best checkpoint, bit for bit);
  * every checkpoint is scored on the fold's 2 early-stopping weeks and its validation month;
  * execution rule (probability margin): hold the current position; switch to position n only when
    p(n) - p(current) >= theta; theta from the grid of the config;
  * execution engine = hlsim as in PPO (continuous action mode, action set taker_target: BUY / SELL with size
    fraction 1 at leverage 1 = target of the largest 1x position, CLOSE = flat), 1000 USDC, all costs, mark valuation;
  * (checkpoint, theta) chosen on the 2 early-stopping weeks by net PnL among the pairs with >= 1 close (ties ->
    earlier checkpoint, then smaller theta); that pair is replayed on the validation month;
  * value = mean over the 3 folds of log(equity_end / 1000); -1 when a fold has no pair with a close or its
    validation month has no close; trials whose labels were refused keep -1.

    python -m trilevel_v1.extopt.meta5_pnl --trial t77 | --all [--parallel N] | --status
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TRILEVEL_PPO_N155_CFG", "configs/rl_ppo_n155_study_v2.json")

from . import common as C  # noqa: E402

CFG = C.ROOT / os.environ.get("TRILEVEL_META5_PNL_CFG", "configs/meta5_pnl_v1.json")
MODULE = "trilevel_v1.extopt.meta5_pnl"


def pcfg() -> dict:
    return C.jread(CFG)


def out_dir() -> Path:
    return C.ROOT / pcfg()["run_dir"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ Student
def retrain_fold(cfg, grid, data, X, names, q, fold, stored: dict, device) -> dict:
    """meta5.train_fold without writing, keeping the scores of every checkpoint on [es start, valid end)."""
    import torch
    from ..students.market_only import prep
    from ..students.market_only.es import Stepper, make_optimizer, run_pass, run_validation, _sync
    from ..students.market_only.predict import predict_scores
    from ..students.market_only.train import SOFT, TrainData, build
    from . import meta5 as M, student as ST
    from .next_student import training_rows
    rule = M.checkpoint_rule(cfg)
    recipe, tcfg = ST.recipe_of(cfg), C.expanding_config(cfg)["training"]
    L, Lw, seed, B = int(q.shape[0]), int(recipe["L"]), int(tcfg["seed"]), int(tcfg["batch"])
    e0, v0, v1 = grid.row(M.ns(fold["es_utc"][0])), grid.row(M.ns(fold["valid_utc"][0])), \
        grid.row(M.ns(fold["valid_utc"][1]))
    rows = training_rows(grid, data, e0, Lw)
    pp = prep.fit(X[:e0], rows)
    if prep.to_json(pp, names)["sha"] != stored["scaler_sha"]:
        raise RuntimeError("scaler differs from the stored Student run")
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    d = TrainData(prep.apply(X[:v1], pp), rows, q[rows], device, target_kind=SOFT)
    es_rows = M._score_rows(grid, data, e0, v0, L)
    all_rows = np.arange(e0, min(v1, L), dtype=np.int64)
    spe = math.ceil(d.n / B)
    total = rule["max_epochs"] * spe
    warm = math.ceil(float(tcfg.get("warmup_share", 0.05)) * total)
    model = build(recipe, d.n_feat, seed, device)
    mode = tcfg["step_mode"] if (cuda or tcfg["step_mode"] != "device_fused") else "sync_foreach"
    st = Stepper(model, d, Lw, tcfg, mode, total, warm, int(tcfg.get("microbatch_start", B)),
                 opt=make_optimizer(model, tcfg["optimizer"], mode, cuda), log=lambda *a, **k: None)
    model.train(True)
    hist, ckpts, best, bad, step, perm_t = [], [], None, 0, 0, None
    for e, at, label in M.checkpoint_steps(rule, spe):
        while step < at:
            ep = step // spe + 1
            if perm_t is None or perm_t[0] != ep:
                perm_t = (ep, torch.as_tensor(np.random.default_rng([seed, ep]).permutation(d.n), device=device))
            off = step - (ep - 1) * spe
            n = min(at, ep * spe) - step
            step += run_pass(st, perm_t[1][off * B:], step, ep, [], n_steps=n)["steps"]
        _sync(cuda)
        s = run_validation(model, lambda m: predict_scores(m, d.X, es_rows), cuda)
        ce = float(M._soft_ce(s, q[es_rows]).mean())
        # ES weeks and validation month scored separately: the same batch alignment as the meta-study prediction
        sc = run_validation(model, lambda m: np.concatenate([predict_scores(m, d.X, np.arange(e0 - 2, v0)),
                                                             predict_scores(m, d.X, np.arange(v0, min(v1, L)))]),
                            cuda)
        model.train(True)
        improved = best is None or ce < best
        hist.append({"checkpoint": label, "epoch": e, "step": step, "early_stopping_ce": ce, "improved": improved})
        ckpts.append({"checkpoint": label, "step": step, "scores": np.asarray(sc, np.float32)})
        if improved:
            best, bad = ce, 0
        else:
            bad += 1
            if bad >= rule["patience_checkpoints"]:
                break
    # reproduction check against the stored meta-study run
    if [(h["checkpoint"], h["early_stopping_ce"]) for h in hist] != \
            [(h["checkpoint"], h["early_stopping_ce"]) for h in stored["history"]]:
        raise RuntimeError("retrained Student does not reproduce the stored early-stopping history")
    z = np.load(C.ROOT / Path(stored["weights"]).parent / "prediction.npz")
    bi = [c["checkpoint"] for c in ckpts].index(stored["best_checkpoint"])
    pr = z["rows"]
    if not np.array_equal(ckpts[bi]["scores"][pr - (e0 - 2)], z["scores"]):
        raise RuntimeError("retrained Student does not reproduce the stored validation scores")
    # rows0 = e0 - 2: with the 200 ms observation delay the first decision (00:00) sees the minute closing at 23:59
    return {"e0": e0, "v0": v0, "v1": v1, "rows0": e0 - 2, "checkpoints": ckpts, "history": hist}


def probs(scores: np.ndarray) -> np.ndarray:
    z = scores.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------------------------------------ execution
_ROWS = None


def feature_rows():
    """Decision time -> last feature row available (available_at = minute start + 60 s on the meta-study grid)."""
    global _ROWS
    if _ROWS is None:
        from ..rl import ppo_n155 as B
        from . import market5
        g = market5.Grid()
        avail = np.asarray(g.t_ns, np.int64) + 60 * 10**9
        _, av_ns, _ = B.inputs()
        if not np.array_equal(av_ns, avail[:len(av_ns)]):
            raise RuntimeError("meta-study grid differs from the stage-2 feature grid")
        _ROWS = B.Rows(avail)
    return _ROWS
def exec_env(seg: dict) -> dict:
    from ..rl import ppo_eval as EV, ppo_n155 as B
    env = EV.seg_env(B.env_cfg(), seg)
    env["action_set"] = "taker_target"
    return env


def replay_many(seg: dict, P: list[np.ndarray], row0: int, thetas: list[float], threads: int = 6,
                want_series: bool = False):
    """One hlsim market, len(P) x len(thetas) accounts stepped together. P[i]: probabilities [rows, 3] of
    checkpoint i for feature rows row0.. . Returns summaries in order (i, theta)."""
    import hlsim
    from ..rl import cont_action as CA, env as E, hpo_data as HD, ppo_eval as EV
    from ..rl import ppo_n155 as B
    env = exec_env(seg)
    sp = CA.spec(env)
    acc = [(i, th) for i in range(len(P)) for th in thetas]
    n = len(acc)
    core = hlsim.HlEnv(E.make_market(seg["name"])[0], env, n, threads)
    t0 = int(HD.utc(seg["start"]).timestamp()) * HD.NS
    out = core.reset_at([t0] * n)
    rows = feature_rows()
    delay = int(round(env["obs_delay_ms"] * 1e6))
    steps = int(round(env["episode_len_ms"] / env["decision_interval_ms"]))
    Pa = np.stack(P)                                       # [C, R, 3]
    ci = np.array([a[0] for a in acc])
    th = np.array([a[1] for a in acc])
    rec = {f: np.zeros((steps, n), np.float64) for f in EV.FIELDS}
    done = np.zeros(n, bool)
    last = np.full(n, steps)
    side = np.zeros(n, np.int64)                           # class index of the held position (0 FLAT, 1 LONG, 2 SHORT)
    act = np.zeros((n, 7), np.float32)
    act[:, 4:] = 0.5
    act[:, 4] = 1.0                                        # size u = 1 -> fraction 1 (largest 1x target)
    for k in range(steps):
        r = rows.rows(np.asarray(out["t"], np.int64) - delay) - row0
        if (r < 0).any() or (r >= Pa.shape[1]).any():
            raise ValueError("decision time outside the scored rows")
        p = Pa[ci, r]                                       # [n, 3]
        j = p.argmax(1)
        go = (j != side) & (p[np.arange(n), j] - p[np.arange(n), side] >= th) & ~done
        kind = np.zeros(n, np.int64)
        kind[go & (j == 0)] = 1                             # CLOSE
        kind[go & (j == 1)] = 2                             # BUY  -> long target
        kind[go & (j == 2)] = 3                             # SELL -> short target
        # CLOSE is offered only with a position
        kind[(kind == 1) & (np.asarray(out["mask"])[:, 1] == 0)] = 0
        act[:, 0] = kind
        out = CA.step(core, act, sp)
        for f in EV.FIELDS:
            rec[f][k] = np.asarray(out[f], np.float64)
        pa = np.asarray(out["pos_after"])
        side = np.where(pa > 0, 1, np.where(pa < 0, 2, 0))
        term = np.asarray(out["terminated"], bool) | np.asarray(out["truncated"], bool)
        newly = term & ~done
        last[newly] = k + 1
        done |= term
        if done.all():
            break
    res = []
    e0 = float(env["equity0_usd"])
    H = steps // 60
    eq_h = np.full((n, H + 1), np.nan)
    tr_rows = []
    for a in range(n):
        r_ = {f: v[:last[a], a] for f, v in rec.items()}
        x = EV.summarise(r_, env, seg)
        x.pop("daily_returns", None)
        res.append(x)
        # equity at every full hour (mark valuation; after termination the last equity is carried)
        eq = np.concatenate([[e0], r_["equity_after"]])
        idx = np.minimum(np.arange(H + 1) * 60, len(eq) - 1)
        eq_h[a] = eq[idx]
        for t in trades_of(r_, e0):
            tr_rows.append((a, *t))
    tr = np.array(tr_rows, np.float64).reshape(-1, 6)    # pair, start step, end step, side, return, closed
    if want_series:
        return res, eq_h, tr
    return res


def trades_of(r: dict, e0: float) -> list[tuple]:
    """Holding periods: maximal runs of steps with the same non-zero position sign. Return of a run =
    equity_after at its last step / equity_before at its first step - 1 (mark valuation, every fee and funding of
    those steps; the step of a reversal belongs to the new run). closed = the run ends before the segment end."""
    pa = np.sign(r["pos_after"])
    n = len(pa)
    out, k = [], 0
    while k < n:
        if pa[k] == 0:
            k += 1
            continue
        j = k
        while j + 1 < n and pa[j + 1] == pa[k]:
            j += 1
        eb = r["equity_before"][k]
        ret = r["equity_after"][j] / eb - 1.0 if eb > 0 else -1.0
        out.append((k, j, float(pa[k]), ret, float(j + 1 < n)))
        k = j + 1
    return out


# ------------------------------------------------------------------------------------------------ trial
def saved_plan(cfg) -> dict:
    """The saved meta-study plan. Only the input hash of configs/pipeline_redesign_v1.json differs from the current
    files (later stages were recorded in it); every part that defines the Student must be equal to the current code,
    and the retraining is checked bit for bit against the stored runs."""
    from . import meta5 as M
    old = C.jread(M.directory(cfg) / "plan.json")
    new = M.plan(cfg, old["startup"])
    diff = [k for k in old if old[k] != new.get(k)]
    if diff != ["inputs"] or [k for k in old["inputs"] if old["inputs"][k] != new["inputs"][k]] !=             ["configs/pipeline_redesign_v1.json"]:
        raise RuntimeError(f"meta-study plan differs beyond the pipeline config: {diff}")
    return old



def trial(name: str, device="cuda", lf_config: str | None = None, seed: int | None = None) -> dict:
    """lf_config / seed: rescore a seed run of a leaderfit5 protocol (its features, labels and stored Student) instead
    of the study run; results in <run_dir>/<protocol>/<name>/s<seed>."""
    import torch
    from ..rl import ppo_n155 as B
    from . import features as F, market5, meta5 as M, run as R, teacher as T
    pc = pcfg()
    od = out_dir() / name
    LF = None
    if lf_config is not None:
        from . import leaderfit5 as LF
        LF.use(lf_config)
        od = out_dir() / LF.PROTOCOL / name / f"s{seed}"
    res_p = od / "result.json"
    old = C.jread(res_p)
    if old and old.get("complete"):
        return old
    od.mkdir(parents=True, exist_ok=True)
    cfg = M.config()
    spec = saved_plan(cfg)
    led = R.load_ledger(cfg)
    tr = next(t for t in led["trials"] if t["name"] == name)
    if LF is not None:
        LF.use_seed(seed)              # after the study plan check (the seed override changes the training config)
        cfg = LF.config(tr)
        sp = C.jread(M.directory(cfg) / "plan.json")
        if sp is None or sp != LF.spec(cfg, tr) or not (C.jread(M.directory(cfg) / "result.json") or {}).get("complete"):
            raise RuntimeError("the seed run is missing, unfinished or differs from the current protocol")
        spec = {"calendar": sp["calendar"]}
    tid = tr["teacher_id"]
    old_res = C.jread(C.trial_dir(M.config(), tid) / "result.json")
    base = {"name": name, "teacher_id": tid, "params": tr["params"], "Y_ce": tr.get("Y")}
    if old_res is None or old_res.get("labels_refused"):
        r = {**base, "value": float(pc["rules"]["inadmissible_value"]), "labels_refused": True, "complete": True}
        C.jwrite(r, res_p)
        return r
    cal = spec["calendar"]
    grid = market5.Grid()
    p = M.S.from_record(tr["params"])
    rt = M.oracle_reference(cfg, grid, p, compute=False)
    selected = F.load_selected(cfg, tid, M.SLOT)
    labels = T.load_labels(cfg, tid, M.SLOT)
    data = M.ExtDev5(cfg)
    nrow = int(selected["generation_rows"])
    t0 = time.perf_counter()
    X, names, _ = F.assemble(cfg, selected, data.base_names, data.base_x, nrow, return_sources=True, market_data=data)
    t_x = time.perf_counter() - t0
    thetas = [float(v) for v in pc["theta_grid"]]
    per = {}
    folds = []
    for f in cal["folds"]:
        k = int(f["fold"])
        stored = C.jread(M.fold_path(cfg, tid, k) / "student.json")
        t1 = time.perf_counter()
        st = retrain_fold(cfg, grid, data, X, names, labels["q"], f, stored, torch.device(device))
        t_tr = time.perf_counter() - t1
        fold_b = next(x for x in B.folds() if x["id"] == k)
        ev = {kk: B.segment(v) for kk, v in B.eval_periods(fold_b).items()}
        if ev["es"]["start"][:10] != f["es_utc"][0][:10] or ev["val"]["start"][:10] != f["valid_utc"][0][:10]:
            raise RuntimeError("PPO evaluation periods differ from the meta-study fold")
        P = [probs(c["scores"]) for c in st["checkpoints"]]
        t2 = time.perf_counter()
        es, es_eq, es_tr = replay_many(ev["es"], P, st["rows0"], thetas, want_series=True)
        t_es = time.perf_counter() - t2
        if pc.get("store_all_pairs"):
            t4 = time.perf_counter()
            va_all, va_eq, va_tr = replay_many(ev["val"], P, st["rows0"], thetas, want_series=True)
            t_va = time.perf_counter() - t4
            pairs = np.array([[i, th] for i in range(len(P)) for th in thetas], np.float64)
            from hlhist.array_cache import write_npz
            if not write_npz(od / f"fold{k}.npz", dict(
                    pairs=pairs, es_eq=es_eq, es_trades=es_tr, val_eq=va_eq, val_trades=va_tr,
                    es_closes=np.array([x["closes"] for x in es]), val_closes=np.array([x["closes"] for x in va_all]),
                    es_pnl=np.array([x["pnl_usd"] for x in es]), val_pnl=np.array([x["pnl_usd"] for x in va_all]),
                    es_fees=np.array([x["fees_usd"] for x in es]), val_fees=np.array([x["fees_usd"] for x in va_all]))):
                raise RuntimeError("disk full: the per-pair series are a result, not a cache")
            log(f"{name} fold {k}: all {len(pairs)} pairs replayed on ES ({t_es:.0f} s) and validation ({t_va:.0f} s)")
        grid_res = []
        for idx, x in enumerate(es):
            i, j = divmod(idx, len(thetas))
            grid_res.append({"checkpoint": st["checkpoints"][i]["checkpoint"], "ci": i, "theta": thetas[j],
                             "pnl_usd": x["pnl_usd"], "closes": x["closes"], "fees_usd": x["fees_usd"],
                             "funding_usd": x["funding_usd"]})
        ok = [g for g in grid_res if g["closes"] >= int(pc["rules"]["min_closes"])]
        rec = {"fold": k, "checkpoints": [c["checkpoint"] for c in st["checkpoints"]], "es_grid": grid_res,
               "train_s": round(t_tr, 1), "es_replay_s": round(t_es, 1)}
        if not ok:
            rec.update(chosen=None, admissible=False)
            folds.append(rec)
            log(f"{name} fold {k}: no (checkpoint, theta) with a close on the ES weeks")
            if True:  # no measure can choose a pair in this fold
                break
            continue
        ch = max(ok, key=lambda g: (g["pnl_usd"], -g["ci"], -g["theta"]))
        t3 = time.perf_counter()
        va = replay_many(ev["val"], [P[ch["ci"]]], st["rows0"], [ch["theta"]])[0]
        rec.update(chosen={"checkpoint": ch["checkpoint"], "theta": ch["theta"], "es_pnl_usd": ch["pnl_usd"],
                           "es_closes": ch["closes"]}, val=va, val_replay_s=round(time.perf_counter() - t3, 1),
                   log_growth=math.log(max(va["equity_end"], 1e-6) / float(B.env_cfg()["equity0_usd"])),
                   admissible=va["closes"] >= int(pc["rules"]["min_closes"]))
        folds.append(rec)
        log(f"{name} fold {k}: chosen {ch['checkpoint']} theta {ch['theta']} (ES {ch['pnl_usd']:+.1f} USDC, "
            f"{ch['closes']} closes) -> val {va['pnl_usd']:+.1f} USDC, {va['closes']} closes, fees "
            f"{va['fees_usd']:.1f} | train {t_tr:.0f} s, ES {t_es:.0f} s")
        if not rec["admissible"] and pc["rules"].get("stop_after_inadmissible_fold"):
            break
    adm = len(folds) == len(cal["folds"]) and all(x["admissible"] for x in folds)
    value = float(np.mean([x["log_growth"] for x in folds])) if adm else float(pc["rules"]["inadmissible_value"])
    r = {**base, "value": value, "admissible": adm, "folds": folds, "assemble_s": round(t_x, 1),
         "complete": True, "t": C.now()}
    C.jwrite(r, res_p)
    log(f"{name}: value {value:.5f} (CE objective was {tr.get('Y')})")
    return r


def names_all() -> list[str]:
    from . import meta5 as M, run as R
    led = R.load_ledger(M.config())
    return [t["name"] for t in led["trials"] if t["state"] == "COMPLETE"]


def run_all(parallel: int) -> None:
    todo = [n for n in names_all() if not (C.jread(out_dir() / n / "result.json") or {}).get("complete")]
    logs = out_dir() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    while todo or procs:
        while todo and len(procs) < parallel:
            n = todo.pop(0)
            fh = open(logs / f"{n}.log", "a", encoding="utf-8")
            procs.append((n, subprocess.Popen([sys.executable, "-m", MODULE, "--trial", n], stdout=fh,
                                              stderr=subprocess.STDOUT, env=dict(os.environ)), fh))
        for x in list(procs):
            n, p, fh = x
            if p.poll() is not None:
                fh.close()
                procs.remove(x)
                r = C.jread(out_dir() / n / "result.json")
                log(f"{n}: exit {p.returncode}" + (f", value {r['value']:.5f}" if r else ""))
        time.sleep(5)


def status() -> dict:
    rs = [C.jread(p) for p in sorted(out_dir().glob("t*/result.json"))]
    rs = [r for r in rs if r and r.get("complete")]
    rs.sort(key=lambda r: -r["value"])
    return {"done": len(rs), "admissible": sum(bool(r.get("admissible")) for r in rs),
            "top": [{"name": r["name"], "value": r["value"], "Y_ce": r.get("Y_ce")} for r in rs[:10]]}


def main(argv=None) -> int:
    try:
        from ..featgen.campaign4 import high_qos
        high_qos()
    except Exception:                                        # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--lf-config")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    if a.trial:
        trial(a.trial, lf_config=a.lf_config, seed=a.seed)
        sys.stdout.flush()
        os._exit(0)          # skip the interpreter teardown (CUDA / engine threads crash it after the result is saved)
    if a.all:
        run_all(a.parallel)
    if a.status:
        print(json.dumps(status(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
