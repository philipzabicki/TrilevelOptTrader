"""Stage-2 evaluation of one genome with E seeds at once, on the inputs, folds, checkpoint rule, training recipe and
SQN scoring of netsearch5_sqn_v1 (read only; its study is not touched).

Per fold: the rows rule, scaler, LR schedule and checkpoints of netsearch5.train_fold; the E members train together
(nets2.train.train_fold); every member's checkpoint scores on [es start - 2, valid end) are scored exactly as
netsearch5_sqn.score_fold (all checkpoint x theta pairs on the ES weeks, SQN choice among pairs with >= 1 close, the
chosen pair replayed on the validation month). Per member Y = SQN of the trades of the validation months together
(None when a fold / month is inadmissible, as the study's rule); the genome's value is reported per member, the
aggregation over members is the caller's (a planning decision of the search).

    python -m trilevel_v1.nets2.stage2 --genome FILE.json --seeds 37,38,39,40 [--folds 1,2,3] [--no-compile]
Output: <worktree>/data/rl/runs/nets2_stage2/<name>/ (own folder, never the junctioned results)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..extopt import common as C
from ..extopt import netsearch5_sqn as S          # points netsearch5's globals at the SQN protocol
from . import train as TR

N = S.N
OUT = C.ROOT / "data" / "rl" / "runs" / "nets2_stage2"


def recipe(training: dict) -> dict:
    """Training base of the stage-2 recipe with the genome's searched lr / batch / weight decay."""
    base = C.expanding_config(N.source()[0])["training"]
    oc = base["optimizer"]
    return {"lr": float(training["lr"]), "lr_min": float(N.own()["training"]["lr_min_ratio"]) * float(training["lr"]),
            "weight_decay": float(training["weight_decay"]), "betas": tuple(oc["betas"]), "eps": float(oc["eps"]),
            "clip": float(base["clip_grad_norm"]), "batch": int(training["batch"]),
            "warmup_share": float(base.get("warmup_share", 0.05)), "amp": base.get("amp")}


def score_scores(scores: np.ndarray, labels: list, rows0: int, fold: dict) -> dict:
    """netsearch5_sqn.score_fold on in-memory scores (checkpoints, rows, 3) of one member."""
    from ..extopt import meta5_pnl as MP, meta5_pnl_measures as MS
    from ..rl import ppo_n155 as BB
    k = int(fold["fold"])
    P = [MP.probs(s) for s in scores]
    thetas = [float(v) for v in C.jread(C.ROOT / "configs" / "meta5_pnl_v2.json")["theta_grid"]]
    fb = next(x for x in BB.folds() if x["id"] == k)
    ev = {kk: BB.segment(v) for kk, v in BB.eval_periods(fb).items()}
    if ev["es"]["start"][:10] != fold["es_utc"][0][:10] or ev["val"]["start"][:10] != fold["valid_utc"][0][:10]:
        raise RuntimeError("PPO evaluation periods differ from the fold")
    es, es_eq, es_tr = MP.replay_many(ev["es"], P, int(rows0), thetas, want_series=True)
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
    va, _, va_tr = MP.replay_many(ev["val"], [P[ch["ci"]]], int(rows0), [ch["theta"]], want_series=True)
    va = va[0]
    tr = va_tr[:, 4] if len(va_tr) else np.zeros(0)
    rec.update(chosen=ch, val={kk: va[kk] for kk in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end")},
               val_trade_returns=tr.tolist(), val_trades=int(len(tr)), admissible=va["closes"] >= 1,
               reason=None if va["closes"] >= 1 else "no close in the validation month")
    return rec


def evaluate(genome: dict, training: dict, seeds, folds=None, compile_=True, device="cuda", loaded=None,
             log=C.log) -> dict:
    from ..extopt import market5, meta5 as M
    from ..extopt.next_student import training_rows
    from ..students.market_only import prep
    from ..extopt import meta5_pnl_measures as MS
    scfg, trial, X, names, q, data, meta = loaded or N.load_inputs()
    sp = C.jread(N.run_dir() / "plan.json")
    rule = M.checkpoint_rule(scfg)
    grid = market5.Grid()
    tc = recipe(training)
    L, Lw = int(q.shape[0]), int(genome["window"])
    E = len(seeds)
    per_fold = []
    for f in sp["calendar"]["folds"]:
        if folds and int(f["fold"]) not in folds:
            continue
        t0 = time.perf_counter()
        e0, v0, v1 = (grid.row(M.ns(f["es_utc"][0])), grid.row(M.ns(f["valid_utc"][0])),
                      grid.row(M.ns(f["valid_utc"][1])))
        rows = training_rows(grid, data, e0, Lw)
        pp = prep.fit(X[:e0], rows)
        Xn = prep.apply(X[:v1], pp)
        es_rows = M._score_rows(grid, data, e0, v0, L)
        keep = np.arange(e0 - 2, min(v1, L), dtype=np.int64)
        spe = -(-len(rows) // tc["batch"])
        res = TR.train_fold(genome, seeds, Xn, rows, q, es_rows, keep, rule, M.checkpoint_steps(rule, spe), tc,
                            device, compile_, log=log)
        t1 = time.perf_counter()
        recs = [score_scores(res["scores"][e], res["labels"], e0 - 2, f) for e in range(E)]
        t2 = time.perf_counter()
        log(f"fold {f['fold']}: train {t1 - t0:.0f} s, scoring {t2 - t1:.0f} s; chosen "
            + ", ".join(f"{r['chosen']['checkpoint']}/{r['chosen']['theta']}" if r.get("chosen") else "-"
                        for r in recs))
        per_fold.append({"fold": int(f["fold"]), "train_s": t1 - t0, "score_s": t2 - t1, "history": res["history"],
                         "best_checkpoint": res["best_checkpoint"], "best_ce": res["best_ce"], "members": recs,
                         "n_params": res["n_params"], "peak_vram_gb": res["peak_vram_gb"]})
    ys = []
    for e in range(E):
        if all(fr["members"][e].get("admissible") for fr in per_fold):
            tr = np.concatenate([np.asarray(fr["members"][e]["val_trade_returns"]) for fr in per_fold])
            v = MS.m_trade_t(tr)
            ys.append(float(v) if np.isfinite(v) else None)
        else:
            ys.append(None)
    return {"genome": genome, "training": training, "seeds": [int(s) for s in seeds], "Y_by_seed": ys,
            "folds": per_fold}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--folds", default="")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    g = json.loads(Path(a.genome).read_text(encoding="utf-8-sig"))
    seeds = [int(s) for s in a.seeds.split(",")]
    folds = [int(s) for s in a.folds.split(",")] if a.folds else None
    res = evaluate(g["genome"], g["training"], seeds, folds, not a.no_compile)
    out = OUT / (a.name or Path(a.genome).stem)
    out.mkdir(parents=True, exist_ok=True)
    C.jwrite(res, out / "result.json")
    C.log(f"Y by seed: {res['Y_by_seed']} -> {C.rel(out / 'result.json')}")


if __name__ == "__main__":
    main()
