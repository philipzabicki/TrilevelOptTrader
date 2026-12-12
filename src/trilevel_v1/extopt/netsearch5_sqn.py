"""Stage 2 with the SQN objective (configs/netsearch5_sqn_v1.json, user decisions 2026-12-11).

Same network search as netsearch5_v1 (space, sampler, training, checkpoints, first grant 200), on the richer feature
fit of the SQN seed-average leader (meta5_leader_fit_sqn_v1). Objective = SQN as in stage 1: per fold every checkpoint
of the network x theta 0..0.8 is replayed in hlsim on the 2 ES weeks (probability-margin rule, as meta5_pnl); the pair
with the highest SQN among pairs with >= 1 close and >= 2 trades is replayed on the validation month; Y = SQN of the
trades of the 3 validation months together. A fold without such a pair, or a validation month without a close, makes
the trial inadmissible: FAIL to Optuna, remaining folds not computed.

netsearch5 is reused unchanged (its module globals are pointed at this protocol in this process only); the fold
training additionally keeps the scores of every checkpoint (meta5_pnl rule), which are deleted after scoring.

Everything runs in .venv-rl (torch + hlsim + optuna).
    python -m trilevel_v1.extopt.netsearch5_sqn --plan | --status | --prepare | --parity | --run [--total-evaluations N]
                                               | --worker NAME FOLD
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TRILEVEL_META5_PNL_CFG", "configs/meta5_pnl_v2.json")

from . import common as C              # noqa: E402
from . import netsearch5 as N          # noqa: E402

CONFIG = C.ROOT / os.environ.get("TRILEVEL_NETSEARCH5_SQN_CFG", "configs/netsearch5_sqn_v1.json")
PROTOCOL = C.jread(CONFIG)["protocol_version"]
MODULE = "trilevel_v1.extopt.netsearch5_sqn"
N.PROTOCOL, N.CONFIG, N.MODULE = PROTOCOL, CONFIG, MODULE


def spec() -> dict:
    from . import leaderfit5 as LF, meta5 as M
    o = N.own()
    if o["source"]["trial"] is None:
        raise RuntimeError("source trial not set (the SQN seed-average leader)")
    scfg, trial = N.source()
    src = C.jread(C.ROOT / "data" / "results" / "trilevel" / LF.PROTOCOL / trial["name"] / "result.json")
    return {"protocol_version": PROTOCOL, "config_sha": C.sha_file(CONFIG),
            "source": {"leader_config": o["source"]["leader_config"], "trial": trial["name"],
                       "teacher_id": trial["teacher_id"], "params": trial["params"],
                       "source_result_plan": src["plan"] if src else None, "source_Y": src["Y"] if src else None},
            "calendar": M.calendar(scfg), "checkpoints": M.checkpoint_rule(scfg),
            "training_base": C.expanding_config(scfg)["training"], "sampler": o["sampler"], "space": o["space"],
            "pnl": C.jread(C.ROOT / "configs" / "meta5_pnl_v2.json")["theta_grid"],
            "code": {"driver": C.sha_file(Path(__file__)), "base": C.sha_file(Path(N.__file__)),
                     "nets": C.sha_file(Path(N.__file__).with_name("netsearch_nets.py")),
                     "pnl": C.sha_file(Path(N.__file__).with_name("meta5_pnl.py")),
                     "measures": C.sha_file(Path(N.__file__).with_name("meta5_pnl_measures.py"))}}


N.spec = spec


# ------------------------------------------------------------------------------------------------ fold training
_base_train_fold = N.train_fold


def train_fold(scfg, grid, data, X, names, q, fold, arch, tr, signature, out: Path, device="cuda", seed=None):
    """netsearch5.train_fold, plus the scores of every checkpoint on rows [es start - 2, valid end) in
    <out>/checkpoint_scores.npz (the ES part and the validation part predicted separately, as meta5_pnl)."""
    import torch
    from ..students.market_only import predict as PR
    from ..students.market_only import es as ES
    from . import meta5 as M
    if (out / "student.json").exists():
        return _base_train_fold(scfg, grid, data, X, names, q, fold, arch, tr, signature, out, device, seed)
    e0, v0, v1 = (grid.row(M.ns(fold["es_utc"][0])), grid.row(M.ns(fold["valid_utc"][0])),
                  grid.row(M.ns(fold["valid_utc"][1])))
    L = int(q.shape[0])
    keep = {"labels": [], "scores": []}
    orig_val = ES.run_validation

    def run_validation(model, validate, cuda):
        m = orig_val(model, validate, cuda)
        # every ES-CE validation of a checkpoint is followed by the extra scoring (same eval mode / RNG restore)
        dX = run_validation.dX
        sc = orig_val(model, lambda mm: np.concatenate([PR.predict_scores(mm, dX, np.arange(e0 - 2, v0)),
                                                        PR.predict_scores(mm, dX, np.arange(v0, min(v1, L)))]), cuda)
        keep["scores"].append(np.asarray(sc, np.float32))
        return m
    import trilevel_v1.students.market_only.train as TR
    orig_td = TR.TrainData

    class TD(orig_td):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            run_validation.dX = self.X
    ES.run_validation, TR.TrainData = run_validation, TD
    try:
        res = _base_train_fold(scfg, grid, data, X, names, q, fold, arch, tr, signature, out, device, seed)
    finally:
        ES.run_validation, TR.TrainData = orig_val, orig_td
    labels = [h["checkpoint"] for h in res["history"]]
    if len(labels) != len(keep["scores"]):
        raise RuntimeError("checkpoint scores and history differ in length")
    from hlhist.array_cache import write_npz
    if not write_npz(out / "checkpoint_scores.npz", {"scores": np.stack(keep["scores"]),
                                                     "rows0": np.array(e0 - 2), "labels": np.array(labels)}):
        raise RuntimeError("disk full: checkpoint scores")
    # the stored validation scores of the CE-best checkpoint must equal the kept ones
    with np.load(out / "prediction.npz") as zz:
        z = {kk: zz[kk] for kk in zz.files}
    bi = labels.index(res["best_checkpoint"])
    if not np.array_equal(keep["scores"][bi][z["rows"] - (e0 - 2)], z["scores"]):
        raise RuntimeError("kept checkpoint scores differ from the stored prediction")
    return res


N.train_fold = train_fold


# ------------------------------------------------------------------------------------------------ SQN scoring
def score_fold(trial_dir: Path, fold: dict, B=None) -> dict:
    """All (checkpoint, theta) pairs on the ES weeks, SQN choice, validation replay of the chosen pair."""
    from ..rl import ppo_n155 as BB
    from . import meta5_pnl as MP, meta5_pnl_measures as MS
    k = int(fold["fold"])
    out = trial_dir / f"fold{k}"
    with np.load(out / "checkpoint_scores.npz") as zz:
        z = {kk: zz[kk] for kk in zz.files}
    P = [MP.probs(s) for s in z["scores"]]
    labels = [str(x) for x in z["labels"]]
    thetas = [float(v) for v in C.jread(C.ROOT / "configs" / "meta5_pnl_v2.json")["theta_grid"]]
    fb = next(x for x in BB.folds() if x["id"] == k)
    ev = {kk: BB.segment(v) for kk, v in BB.eval_periods(fb).items()}
    if ev["es"]["start"][:10] != fold["es_utc"][0][:10] or ev["val"]["start"][:10] != fold["valid_utc"][0][:10]:
        raise RuntimeError("PPO evaluation periods differ from the fold")
    es, es_eq, es_tr = MP.replay_many(ev["es"], P, int(z["rows0"]), thetas, want_series=True)
    grid_res, best, bkey = [], None, None
    for idx, x in enumerate(es):
        i, j = divmod(idx, len(thetas))
        t = MS.trades_of_pair(es_tr, idx)
        sqn = MS.m_trade_t(t)
        grid_res.append({"checkpoint": labels[i], "ci": i, "theta": thetas[j], "pnl_usd": x["pnl_usd"],
                         "closes": x["closes"], "trades": int(len(t)), "fees_usd": x["fees_usd"],
                         "sqn": sqn if np.isfinite(sqn) else None})
        if x["closes"] >= 1 and np.isfinite(sqn):
            key = (sqn, -i, -thetas[j])
            if bkey is None or key > bkey:
                best, bkey = idx, key
    rec = {"fold": k, "es_grid": grid_res}
    if best is None:
        rec.update(admissible=False, reason="no pair with >= 1 close and >= 2 trades on the ES weeks")
        return rec
    ch = grid_res[best]
    va, va_eq, va_tr = MP.replay_many(ev["val"], [P[ch["ci"]]], int(z["rows0"]), [ch["theta"]], want_series=True)
    va = va[0]
    tr = va_tr[:, 4] if len(va_tr) else np.zeros(0)
    rec.update(chosen=ch, val={kk: va[kk] for kk in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end")},
               val_trade_returns=tr.tolist(), val_trades=int(len(tr)),
               admissible=va["closes"] >= 1,
               reason=None if va["closes"] >= 1 else "no close in the validation month")
    return rec


def score_trial_fold(name: str, k: int) -> dict:
    sp = C.jread(N.run_dir() / "plan.json")
    fold = next(f for f in sp["calendar"]["folds"] if int(f["fold"]) == k)
    d = N.trial_path(name)
    rec = score_fold(d, fold)
    C.jwrite(rec, d / f"fold{k}" / "sqn.json")
    (d / f"fold{k}" / "checkpoint_scores.npz").unlink(missing_ok=True)
    return rec


# ------------------------------------------------------------------------------------------------ coordinator
def run(total: int | None):
    import optuna
    from . import meta5_pnl_measures as MS
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rd = N.run_dir()
    with C.file_lock(rd / "coordinator.lock"):
        sp = spec()
        old = C.jread(rd / "plan.json")
        if old is not None and old != sp:
            raise RuntimeError("the saved plan differs from the current code / config (new protocol version needed)")
        C.jwrite(sp, rd / "plan.json")
        key = N.plan_key(sp)
        if not (C.jread(rd / "parity" / "parity.json") or {}).get("identical"):
            raise RuntimeError("parity check missing or failed: run --parity first")
        led = N.load_ledger() or {"protocol_version": PROTOCOL, "plan_key": key, "total_evaluations": None,
                                  "trials": []}
        if led["plan_key"] != key:
            raise RuntimeError("ledger belongs to another plan")
        if total is not None:
            led["total_evaluations"] = int(total)
        if led["total_evaluations"] is None:
            led["total_evaluations"] = int(N.own()["first_grant"])
        C.jwrite(led, N.ledger_path())
        storage = f"sqlite:///{(rd / 'optuna.db').as_posix()}"
        cal = sp["calendar"]
        space = N.own()["space"]
        exe = Path(sys.executable)
        while True:
            pending = [t for t in led["trials"] if t["state"] == "RUNNING"]
            if pending:
                rec = pending[0]
                study = optuna.load_study(study_name=PROTOCOL, storage=storage, sampler=N.sampler(rec["number"]))
            else:
                if len(led["trials"]) >= led["total_evaluations"]:
                    C.log(f"budget reached: {len(led['trials'])} / {led['total_evaluations']} trials")
                    break
                number = len(led["trials"])
                study = optuna.create_study(study_name=PROTOCOL, storage=storage, direction="maximize",
                                            sampler=N.sampler(number), load_if_exists=True)
                if len(study.trials) != number:
                    raise RuntimeError("Optuna storage and ledger disagree")
                t = study.ask()
                p = N.suggest(t, space)
                a, tr = N.arch_of(p)
                rec = {"name": f"n{number:03d}", "number": number, "optuna_number": t.number, "state": "RUNNING",
                       "params": p, "arch": a, "training": tr,
                       "origin": "random" if number < int(N.own()["sampler"]["n_startup_trials"]) else "TPE",
                       "t_start": C.now()}
                led["trials"].append(rec)
                C.jwrite(rec, N.trial_path(rec["name"]) / "proposal.json")
                C.jwrite(led, N.ledger_path())
            C.log(f"{rec['name']} ({rec['origin']}): {rec['arch']} | {rec['training']}")
            t0 = time.perf_counter()
            d = N.trial_path(rec["name"])
            folds, fail = [], None
            for f in cal["folds"]:
                k = int(f["fold"])
                sq = C.jread(d / f"fold{k}" / "sqn.json")
                if sq is None:
                    (d / "failure.json").unlink(missing_ok=True)
                    env = dict(os.environ, PYTHONPATH="src", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
                    r = subprocess.run([str(exe), "-m", MODULE, "--worker", rec["name"], str(k)], env=env, cwd=C.ROOT)
                    fr = C.jread(d / "failure.json")
                    if r.returncode != 0 and not (C.jread(d / f"fold{k}" / "student.json")):
                        if fr and fr.get("kind") == "nonfinite":
                            fail = ("FAILED_NONFINITE", fr["error"])
                            break
                        raise RuntimeError(f"{rec['name']}: worker failed (exit {r.returncode})")
                    sq = score_trial_fold(rec["name"], k)
                folds.append(sq)
                st = C.jread(d / f"fold{k}" / "student.json")
                if sq["admissible"]:
                    C.log(f"  fold {k}: chosen {sq['chosen']['checkpoint']} theta {sq['chosen']['theta']} "
                          f"(ES SQN {sq['chosen']['sqn']:+.2f}, {sq['chosen']['trades']} trades) -> val "
                          f"{sq['val']['pnl_usd']:+.1f} USDC, {sq['val_trades']} trades | CE drop "
                          f"{st['relative_ce_drop']:.4f}")
                else:
                    C.log(f"  fold {k}: inadmissible ({sq['reason']})")
                    fail = ("INADMISSIBLE", sq["reason"])
                    break
            if fail is not None:
                study.tell(rec["optuna_number"], state=optuna.trial.TrialState.FAIL)
                rec.update(state=fail[0], Y=None, error=fail[1], folds=[{k: v for k, v in x.items() if k != "es_grid"}
                                                                       for x in folds],
                           seconds=time.perf_counter() - t0, t_end=C.now())
                C.jwrite({"plan": key, **rec}, d / "result.json")
                C.jwrite(led, N.ledger_path())
                C.log(f"{rec['name']}: {fail[0]} ({fail[1]}) -> FAIL told to Optuna")
                continue
            trades = np.concatenate([np.asarray(x["val_trade_returns"]) for x in folds])
            y = MS.m_trade_t(trades)
            if not np.isfinite(y):
                study.tell(rec["optuna_number"], state=optuna.trial.TrialState.FAIL)
                rec.update(state="INADMISSIBLE", Y=None, error="SQN of the validation trades not finite",
                           seconds=time.perf_counter() - t0, t_end=C.now())
                C.jwrite({"plan": key, **rec}, d / "result.json")
                C.jwrite(led, N.ledger_path())
                continue
            sts = [C.jread(d / f"fold{int(f['fold'])}" / "student.json") for f in cal["folds"]]
            months = [{"fold": x["fold"], "checkpoint": x["chosen"]["checkpoint"], "theta": x["chosen"]["theta"],
                       "es_sqn": x["chosen"]["sqn"], "val_pnl_usd": x["val"]["pnl_usd"], "val_trades": x["val_trades"],
                       "val_closes": x["val"]["closes"], "val_fees_usd": x["val"]["fees_usd"],
                       "relative_ce_drop": s["relative_ce_drop"]} for x, s in zip(folds, sts)]
            study.tell(rec["optuna_number"], float(y))
            rec.update(state="COMPLETE", Y=float(y), months=months, n_params=sts[0]["params"],
                       seconds=time.perf_counter() - t0, t_end=C.now())
            C.jwrite({"plan": key, "objective": N.own()["objective"], **rec}, d / "result.json")
            C.jwrite(led, N.ledger_path())
            best = N.ranked(led)[0]
            C.log(f"{rec['name']}: SQN {y:+.3f} | " + " | ".join(f"{m['val_pnl_usd']:+.0f}$ {m['val_trades']}tr"
                                                                for m in months)
                  + f" | {rec['seconds']:.0f} s | leader {best['name']} {best['Y']:+.3f}")


def worker(name: str, k: int):
    rec = C.jread(N.trial_path(name) / "proposal.json")
    from . import market5
    import torch
    scfg, trial, X, names, q, data, meta = N.load_inputs()
    sp = C.jread(N.run_dir() / "plan.json")
    grid = market5.Grid()
    sig = {"plan": N.plan_key(sp), "trial": name, "teacher_id": trial["teacher_id"],
           "inputs_sha256": meta["sha256"], "feature_set": meta["feature_set"], "labels_key": meta["labels_key"]}
    f = next(x for x in sp["calendar"]["folds"] if int(x["fold"]) == k)
    try:
        torch.cuda.reset_peak_memory_stats()
        train_fold(scfg, grid, data, X, names, q, f, rec["arch"], rec["training"], sig,
                   N.trial_path(name) / f"fold{k}")
    except FloatingPointError as e:
        C.jwrite({"kind": "nonfinite", "error": str(e), "t": C.now()}, N.trial_path(name) / "failure.json")
        C.log(f"{name}: {e}")
        sys.stdout.flush()
        os._exit(3)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------------------------------------ seed check
SEEDS_CONFIG = C.ROOT / "configs" / "netsearch5_sqn_seeds_v1.json"


def seed_worker(name: str, seed: int, k: int):
    """One fold of a seed run: the trial's architecture and training, the network training seed replaced."""
    rec = C.jread(N.trial_path(name) / "proposal.json")
    from . import market5
    import torch
    scfg, trial, X, names, q, data, meta = N.load_inputs()
    sp = C.jread(N.run_dir() / "plan.json")
    grid = market5.Grid()
    sig = {"plan": N.plan_key(sp), "trial": name, "teacher_id": trial["teacher_id"],
           "inputs_sha256": meta["sha256"], "feature_set": meta["feature_set"], "labels_key": meta["labels_key"],
           "seed": int(seed)}
    f = next(x for x in sp["calendar"]["folds"] if int(x["fold"]) == k)
    out = N.trial_path(name) / f"s{seed}"
    try:
        torch.cuda.reset_peak_memory_stats()
        train_fold(scfg, grid, data, X, names, q, f, rec["arch"], rec["training"], sig, out / f"fold{k}",
                   seed=int(seed))
    except FloatingPointError as e:
        C.jwrite({"kind": "nonfinite", "error": str(e), "t": C.now()}, out / "failure.json")
        sys.stdout.flush()
        os._exit(3)
    sys.stdout.flush()
    os._exit(0)


def seed_value(d: Path, cal: dict) -> tuple[float | None, list]:
    """SQN of one run directory (search run or seed run); None when a fold / month is inadmissible."""
    from . import meta5_pnl_measures as MS
    folds = [C.jread(d / f"fold{int(f['fold'])}" / "sqn.json") for f in cal["folds"]]
    if any(x is None or not x["admissible"] for x in folds):
        return None, folds
    y = MS.m_trade_t(np.concatenate([np.asarray(x["val_trade_returns"]) for x in folds]))
    return (float(y) if np.isfinite(y) else None), folds


def seed_check():
    sc = C.jread(SEEDS_CONFIG)
    sp = C.jread(N.run_dir() / "plan.json")
    cal = sp["calendar"]
    out_p = N.run_dir() / "seed_check" / "summary.json"
    exe = Path(sys.executable)
    env = dict(os.environ, PYTHONPATH="src", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

    def summary():
        rows = []
        for name in sc["names"]:
            by = {}
            y37, _ = seed_value(N.trial_path(name), cal)
            by[37] = y37
            for s in sc["seeds"]:
                d = N.trial_path(name) / f"s{s}"
                if (d / "done.json").exists():
                    by[s] = seed_value(d, cal)[0]
            excl = any(v is None for v in by.values())
            vals = [v for v in by.values() if v is not None]
            rows.append({"name": name, "by_seed": {str(k): v for k, v in by.items()}, "excluded": excl,
                         "complete": len(by) == 1 + len(sc["seeds"]),
                         "mean": float(np.mean(vals)) if vals and not excl else None})
        ok = [r for r in rows if not r["excluded"] and r["complete"]]
        res = {"protocol_version": sc["protocol_version"], "config_sha": C.sha_file(SEEDS_CONFIG), "rows": rows,
               "leader": max(ok, key=lambda r: (r["mean"], -sc["names"].index(r["name"])))["name"] if ok else None,
               "t": C.now()}
        C.jwrite(res, out_p)
        return res
    for s in sc["seeds"]:
        for name in sc["names"]:
            if next(r for r in summary()["rows"] if r["name"] == name)["excluded"]:
                C.log(f"{name} s{s}: skipped (trial excluded)")
                continue
            d = N.trial_path(name) / f"s{s}"
            if (d / "done.json").exists():
                continue
            ok = True
            for f in cal["folds"]:
                k = int(f["fold"])
                if C.jread(d / f"fold{k}" / "sqn.json") is None:
                    r = subprocess.run([str(exe), "-m", MODULE, "--seed-worker", name, str(s), str(k)], env=env,
                                       cwd=C.ROOT)
                    if not C.jread(d / f"fold{k}" / "student.json"):
                        fr = C.jread(d / "failure.json")
                        raise RuntimeError(f"{name} s{s} fold {k}: worker failed (exit {r.returncode}) {fr}")
                    rec = score_fold(d, f)
                    C.jwrite(rec, d / f"fold{k}" / "sqn.json")
                    (d / f"fold{k}" / "checkpoint_scores.npz").unlink(missing_ok=True)
                rec = C.jread(d / f"fold{k}" / "sqn.json")
                if not rec["admissible"]:
                    C.log(f"{name} s{s} fold {k}: inadmissible ({rec['reason']})")
                    ok = False
                    break
                C.log(f"{name} s{s} fold {k}: chosen {rec['chosen']['checkpoint']} theta {rec['chosen']['theta']} "
                      f"-> val {rec['val']['pnl_usd']:+.1f} USDC, {rec['val_trades']} trades")
            C.jwrite({"t": C.now(), "admissible": ok}, d / "done.json")
            row = next(r for r in summary()["rows"] if r["name"] == name)
            C.log(f"SEED {name} s{s}: SQN {row['by_seed'].get(str(s))} | by seed {row['by_seed']}"
                  + (" EXCLUDED" if row["excluded"] else ""))
    res = summary()
    for r in sorted(res["rows"], key=lambda r: -(r["mean"] if r["mean"] is not None else -1e9)):
        C.log(f"{r['name']}: mean SQN {r['mean']} | {r['by_seed']}" + (" EXCLUDED" if r["excluded"] else ""))
    C.log(f"SEED CHECK DONE, leader {res['leader']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("plan", "status", "prepare", "parity", "run", "seed-check"):
        g.add_argument(f"--{f}", action="store_true")
    g.add_argument("--worker", nargs=2)
    g.add_argument("--seed-worker", nargs=3)
    ap.add_argument("--total-evaluations", type=int)
    a = ap.parse_args(argv)
    if a.plan:
        print(json.dumps(spec(), indent=1))
    elif a.status:
        print(json.dumps(N.status(), indent=1))
    elif a.prepare:
        N.prepare()
    elif a.parity:
        N.parity()
    elif a.worker:
        worker(a.worker[0], int(a.worker[1]))
    elif a.seed_worker:
        seed_worker(a.seed_worker[0], int(a.seed_worker[1]), int(a.seed_worker[2]))
    elif a.seed_check:
        C.high_qos()
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        seed_check()
    else:
        C.high_qos()
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        run(a.total_evaluations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
