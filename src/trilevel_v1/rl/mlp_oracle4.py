"""MLP HPO with independent per-layer parameters on the t68 targets (configs/rl_mlp_oracle_v4.json).

    python -m trilevel_v1.rl.mlp_oracle4 counts      # rows, groups, replay grid (no training)
    python -m trilevel_v1.rl.mlp_oracle4 reference   # v3 trial 82 on seeds 37 / 38 / 39 (outside the budget);
                                                     # seed 37 must reproduce the stored v3 final model / replay
    python -m trilevel_v1.rl.mlp_oracle4 study       # 25 random + 75 TPE trials, 3 seeds each, resumable per seed

Every model is trained from scratch for one epoch on the whole development before 2026-08-01 (v3 final rows, v3
recipe) and replayed on [2026-08-01, 2026-11-03) from 10 000 USDC (argmax of the raw prediction, execution at the
open of t + 1, mtm_v2). Optuna maximises the mean net PnL of the three seeds. That period is the period of economic
selection: every trial is scored on it and steers the following TPE proposals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import polars as pl

from . import data as rldata
from . import mlp_oracle as V1
from . import mlp_oracle3 as M3

CFG = Path("configs/rl_mlp_oracle_v4.json")
OUT = rldata.RL_ROOT / "runs" / "mlp_oracle_v4"
V3_RUN = Path(os.environ.get("TRILEVEL_MLP_V3_RUN", rldata.WT_ROOT.parent / "TrilevelOptTrader-mlp3" / "data" / "rl"
                             / "runs" / "mlp_oracle_v3"))
HEAD = M3.HEAD
SEEDS = (37, 38, 39)
SEED0 = 37
N_RANDOM, N_TPE = 25, 75
REF_TRIAL = 82
STUDY = "rl_mlp_oracle_v4"
ACTS = ("relu", "gelu", "silu")
N_LAYERS = (1, 7)
WIDTH = (16, 1024)
P_MAX = 0.30
HISTORY = (1, 120)
LR = (1e-4, 3e-3)
WD = (1e-6, 1e-2)
EVAL_BATCH = M3.EVAL_BATCH          # 4096, as the v3 holdout replay
CLASS_SIDE = V1.CLASS_SIDE

_j, _jw, _pw, sha_file, now, log, ns = V1._j, V1._jw, V1._pw, V1.sha_file, V1.now, V1.log, V1.ns
pred_frame, norm_stats = M3.pred_frame, M3.norm_stats


def cfg() -> dict:
    return _j(CFG)


# ================================================================================================ parameters
def suggest(t) -> dict:
    """Optuna proposal in the fixed order (n_layers; per layer width, act, dropout state, p if on; history, lr, wd)."""
    n = t.suggest_int("n_layers", *N_LAYERS)
    p = {"n_layers": n}
    for i in range(n):
        p[f"width_{i}"] = t.suggest_int(f"width_{i}", *WIDTH)
        p[f"act_{i}"] = t.suggest_categorical(f"act_{i}", list(ACTS))
        p[f"dropout_{i}"] = t.suggest_categorical(f"dropout_{i}", ["off", "on"])
        if p[f"dropout_{i}"] == "on":
            p[f"dropout_p_{i}"] = t.suggest_float(f"dropout_p_{i}", 0.0, P_MAX)
    p["history"] = t.suggest_int("history", *HISTORY)
    p["lr"] = t.suggest_float("lr", *LR, log=True)
    p["weight_decay"] = t.suggest_float("weight_decay", *WD, log=True)
    return p


def canon(p: dict) -> dict:
    """Canonical configuration: one record per hidden layer (width, act, dropout on/off, p; off -> p = 0 exactly).
    Accepts the flat Optuna form, the canonical form, or the v3 form (shared width / dropout)."""
    if "layers" in p:
        layers = [{"width": int(x["width"]), "act": str(x["act"]), "dropout": bool(x["dropout"]),
                   "p": float(x["p"]) if x["dropout"] else 0.0} for x in p["layers"]]
    else:
        n = int(p["n_layers"])
        layers = []
        for i in range(n):
            if f"width_{i}" in p:
                on = p[f"dropout_{i}"] == "on"
                layers.append({"width": int(p[f"width_{i}"]), "act": str(p[f"act_{i}"]), "dropout": on,
                               "p": float(p[f"dropout_p_{i}"]) if on else 0.0})
            else:                                                      # v3 form: shared width and p
                layers.append({"width": int(p["width"]), "act": str(p[f"act_{i}"]), "dropout": True,
                               "p": float(p["dropout"])})
    for x in layers:
        if not (WIDTH[0] <= x["width"] <= WIDTH[1] and x["act"] in ACTS and 0.0 <= x["p"] <= P_MAX):
            raise ValueError(f"layer outside the space: {x}")
    out = {"n_layers": len(layers), "layers": layers, "history": int(p["history"]), "lr": float(p["lr"]),
           "weight_decay": float(p["weight_decay"])}
    if not (N_LAYERS[0] <= out["n_layers"] <= N_LAYERS[1] and HISTORY[0] <= out["history"] <= HISTORY[1]):
        raise ValueError(f"configuration outside the space: {out}")
    return out


def cfg_id(p: dict) -> str:
    return hashlib.sha256(json.dumps(canon(p), sort_keys=True).encode()).hexdigest()[:16]


def describe(p: dict) -> str:
    c = canon(p)
    ls = " | ".join(f"{x['width']} {x['act']} " + (f"do {x['p']:.3f}" if x["dropout"] else "no-do") for x in c["layers"])
    return f"[{ls}] H {c['history']} lr {c['lr']:.3g} wd {c['weight_decay']:.3g}"


def build_model(F: int, p: dict):
    """Linear -> activation -> optional Dropout per hidden layer (also the last), one linear head (3 logits).
    Module layout = v2 / v3 (body Sequential + heads ModuleDict), so a configuration with dropout in every layer has
    the same parameter creation order and state_dict keys as the v3 model."""
    import torch.nn as nn
    c = canon(p)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            layers, d = [], F * c["history"]
            for x in c["layers"]:
                act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[x["act"]]
                layers += [nn.Linear(d, x["width"]), act()]
                if x["dropout"]:
                    layers.append(nn.Dropout(x["p"]))
                d = x["width"]
            self.body = nn.Sequential(*layers)
            self.heads = nn.ModuleDict({HEAD: nn.Linear(d, 3)})
            self.head_names = (HEAD,)

        def forward(self, x):
            h = self.body(x)
            return [self.heads[k](h) for k in self.head_names]

    return MLP()


def recipe() -> dict:
    """v3 recipe with the full-precision clipping threshold of the v3 plan (equal to the v2 selection)."""
    v3p = _j(V3_RUN / "plan.json")
    r = dict(v3p["recipe"])
    sel = _j(Path(r["source"]))
    if not (r["batch"] == 256 and r["schedule"] == "warmup" and r["warm_share"] == 0.05 and r["epochs"] == 1
            and r["clip"] == float(sel["recipe"]["clip"])):
        raise RuntimeError(f"v3 recipe is not the agreed one: {r}")
    r["v3_plan"] = str(V3_RUN / "plan.json")
    r["v3_plan_sha256"] = sha_file(V3_RUN / "plan.json")
    return r


# ================================================================================================ context
class _Q:
    def __init__(self, q):
        self.q = q


class Context:
    """Development + replay-period feature rows, the development scaler, the t68 targets and the replay grid."""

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
        self.bufs = _Q(torch.from_numpy(d.q).to(device))
        self.rc = recipe()
        self.dec = np.arange(self.g.L, dtype=np.int64)               # decision rows of the replay grid

    def counts(self) -> dict:
        d = self.data
        nr = d.near[self.rows]
        w = d.weights(self.rows)
        return {"dev_rows": int(d.grid.n), "training_rows": int(len(self.rows)),
                "training_rows_range": [int(self.rows[0]), int(self.rows[-1])],
                "near": int(nr.sum()), "far": int((~nr).sum()),
                "row_weight": {"near": float(w[nr][0]), "far": float(w[~nr][0])},
                "synthetic_minutes_in_training_rows": int(d.synthetic[self.rows].sum()),
                "nonfinite_feature_cells_training": int((~np.isfinite(d.X[self.rows])).sum()),
                "replay_minutes": int(self.g.n), "replay_decision_rows": int(self.g.L),
                "replay_utc": cfg()["technical"]["replay_utc"], "scaler": str(self.scaler_file),
                "scaler_sha256": self.scaler_sha256, "scaler_n_rows": self.pp["n_rows"],
                "feature_meta": d.feature_meta}


class Run(M3.Run):
    """v3 training (one epoch, v3 recipe) of the per-layer model."""

    def __init__(self, ctx: Context, p: dict, seed: int):
        torch = V1.setup_torch()
        self.torch, self.p, self.seed, self.Z, self.rc = torch, canon(p), int(seed), ctx.Z, ctx.rc
        self.dev = "cuda"
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.model = build_model(ctx.Z.shape[1], self.p).to(self.dev)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"],
                                     betas=(0.9, 0.999), eps=1e-8)
        rows = ctx.rows
        self.rows_np = np.asarray(rows)
        self.rows = torch.from_numpy(self.rows_np.astype(np.int64)).to(self.dev)
        self.N = len(self.rows_np)
        self.B = int(self.rc["batch"])
        self.spe = math.ceil(self.N / self.B)
        self.warm = math.ceil(self.rc["warm_share"] * self.spe)
        self.w = torch.from_numpy(ctx.data.weights(self.rows_np)).to(self.dev)
        self.q = ctx.bufs.q
        self.off = torch.arange(-int(self.p["history"]) + 1, 1, device=self.dev, dtype=torch.int64)
        self.step = 0
        self.norms, self.clipped = [], []
        self.n_params = int(sum(x.numel() for x in self.model.parameters()))
        self.train_s = 0.0
        self.aborted = None
        self.loss_sum = 0.0

    def save(self, path: Path, extra: dict) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        self.torch.save({"params": self.p, "head": HEAD, "classes": ["FLAT", "LONG", "SHORT"], "recipe": self.rc,
                         "seed": self.seed, "step": self.step, "spe": self.spe, "N": self.N, **extra,
                         "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()}}, tmp)
        os.replace(tmp, path)
        return sha_file(path)


# ================================================================================================ replay
def replay(ctx: Context, sides: np.ndarray, label: str) -> tuple[dict, dict, dict]:
    from trilevel_v1.students.market_only import evaluate as EV
    g = ctx.g
    pred = EV.full_targets(g.n, ctx.dec, sides)
    ex = EV.execute(g, pred, 0)
    ec = EV.economics(ctx.hz, g, ex, 0, label)
    if not ec["checks"]["ok"]:
        raise RuntimeError(f"replay checks failed: {label}")
    e = ec["economics"]
    side = np.asarray(ec["side"])[:g.L + 1]
    out = {k: e[k] for k in ("pnl_usdc", "pnl_pct", "equity_final", "fees", "funding", "turnover_usdc", "openings",
                             "closes_real", "reversals", "trades", "exposure_share_minutes", "max_drawdown_close",
                             "open_side_at_end")}
    out["time_share_position"] = {s: float((side == v).mean()) for s, v in (("FLAT", 0), ("LONG", 1), ("SHORT", -1))}
    out["side_share_prediction"] = {s: float((sides == v).mean()) for s, v in (("FLAT", 0), ("LONG", 1),
                                                                              ("SHORT", -1))}
    out["checks"] = ec["checks"]
    return out, ex, ec


def flat_reference(ctx: Context) -> dict:
    f = OUT / "flat.json"
    r = _j(f)
    if r:
        return r
    out, _, _ = replay(ctx, np.zeros(ctx.g.L, np.int8), "mlp4_flat")
    r = {"t": now(), "rule": "FLAT on every decision row of the replay grid", **out}
    _jw(r, f)
    return r


def run_seed(ctx: Context, p: dict, seed: int, root: Path) -> dict:
    """One seed: train from scratch on the development, write weights and raw predictions (sha before execution),
    replay the period of economic selection."""
    torch = ctx.torch
    cid = cfg_id(p)
    d = root / cid / f"s{seed}"
    res = _j(d / "result.json")
    if res and res.get("complete"):
        if canon(res["params"]) != canon(p) or res["seed"] != seed:
            raise RuntimeError(f"{d}: stored result of different inputs")
        return res
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    run = Run(ctx, p, seed)
    if not run.train_epoch():
        raise RuntimeError(f"{cid} s{seed}: non-finite loss / gradient {run.aborted} -- no rule in the plan for this "
                           f"case; the series stops")
    t1 = time.perf_counter()
    lg = run.logits(ctx.dec + ctx.h0)
    eval_s = time.perf_counter() - t1
    wsha = run.save(d / "ckpt.pt", {"scaler_sha": ctx.pp["sha"], "scaler_file_sha256": ctx.scaler_sha256})
    pf = pred_frame(ctx.dec + ctx.h0, lg).with_columns(pl.Series("holdout_row", ctx.dec),
                                                       pl.Series("minute_ns", ctx.t_ns[ctx.dec]))
    _pw(pf, d / "prediction.parquet")
    psha = sha_file(d / "prediction.parquet")
    t2 = time.perf_counter()
    sides = pf["side"].to_numpy()
    rp, ex, ec = replay(ctx, sides, f"mlp4_{cid}_s{seed}")
    if sha_file(d / "prediction.parquet") != psha:
        raise RuntimeError("prediction changed during execution")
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
           "train_loss_mean": run.loss_sum / max(1, run.N), "grad_norm": norm_stats(norms),
           "clipped_steps": int(np.sum(run.clipped)), "clipped_share": float(np.mean(run.clipped)),
           "scaler": str(ctx.scaler_file), "scaler_sha256": ctx.scaler_sha256, "scaler_sha": ctx.pp["sha"],
           "weights": str(d / "ckpt.pt"), "weights_sha256": wsha, "prediction": str(d / "prediction.parquet"),
           "prediction_sha256": psha, "replay_utc": cfg()["technical"]["replay_utc"], "replay": rp,
           "train_s": run.train_s, "eval_s": eval_s, "replay_s": time.perf_counter() - t2,
           "wall_s": time.perf_counter() - t0, "peak_vram_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
           "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9, "t": now(), "complete": True}
    _jw(res, d / "result.json")
    del run
    torch.cuda.empty_cache()
    return res


def summarize(per: dict) -> dict:
    pnl = [per[s]["replay"]["pnl_usdc"] for s in per]
    return {"value": float(np.mean(pnl)), "worst": float(np.min(pnl)),
            "fees_mean": float(np.mean([per[s]["replay"]["fees"] for s in per])),
            "trades_mean": float(np.mean([per[s]["replay"]["trades"] for s in per])),
            "reversals_mean": float(np.mean([per[s]["replay"]["reversals"] for s in per]))}


def seed_record(r: dict) -> dict:
    rp = r["replay"]
    return {"pnl_usdc": rp["pnl_usdc"], "fees": rp["fees"], "funding": rp["funding"], "trades": rp["trades"],
            "openings": rp["openings"], "reversals": rp["reversals"], "time_share_position": rp["time_share_position"],
            "side_share_prediction": rp["side_share_prediction"], "n_params": r["n_params"],
            "train_loss_mean": r["train_loss_mean"], "clipped_share": r["clipped_share"], "train_s": r["train_s"],
            "weights_sha256": r["weights_sha256"], "prediction_sha256": r["prediction_sha256"],
            "dir": str(Path(r["weights"]).parent)}


def run_config(ctx: Context, p: dict, root: Path, log=log) -> dict:
    per = {}
    for sd in SEEDS:
        r = run_seed(ctx, p, sd, root)
        per[str(sd)] = r
        log(f"  seed {sd}: PnL {r['replay']['pnl_usdc']:.2f} fees {r['replay']['fees']:.2f} trades "
            f"{r['replay']['trades']} ({r['wall_s']:.0f}s)")
    return {"cfg_id": cfg_id(p), "params": canon(p), **summarize(per),
            "seeds": {s: seed_record(r) for s, r in per.items()}}


# ================================================================================================ plan
def plan() -> dict:
    cur = {"config_sha256": sha_file(CFG), "features_sha256": _j(V1.FEAT_DIR / "meta.json")["sha256"],
           "target_t68_content_sha256": _j(M3.V1_RUN / "targets" / HEAD / "manifest.json")["files"]["content_sha256"],
           "v3_plan_sha256": sha_file(V3_RUN / "plan.json"), "v3_ledger_sha256": sha_file(V3_RUN / "ledger.json"),
           "v3_final_manifest_sha256": sha_file(V3_RUN / "final" / "manifest.json")}
    pl_ = _j(OUT / "plan.json")
    if pl_ is None:
        pl_ = dict(cur, recipe=recipe(), code_sha256=sha_file(Path(__file__)), t=now(),
                   note="frozen before the trial-82 reference and the first trial")
        _jw(pl_, OUT / "plan.json")
    elif {k: pl_[k] for k in cur} != cur:
        raise RuntimeError("plan inputs changed (config / features / targets / v3 artefacts)")
    return pl_


def v3_trial82() -> dict:
    led = _j(V3_RUN / "ledger.json")
    t = [x for x in led["trials"] if x["number"] == REF_TRIAL]
    if len(t) != 1:
        raise RuntimeError("trial 82 missing in the v3 ledger")
    return t[0]


# ================================================================================================ reference
def reference(log=log) -> dict:
    """v3 trial 82 (exact ledger parameters: shared width and p) by the three-seed protocol, outside the budget.
    Seed 37 trains the same model as the v3 final model: weights, scaler, prediction and replay must be equal."""
    torch = V1.setup_torch()
    plan()
    t82 = v3_trial82()
    fin = _j(V3_RUN / "final" / "config.json")
    if fin["params"] != t82["params"] or fin["trial"] != REF_TRIAL or fin["seed"] != SEED0:
        raise RuntimeError("v3 final model is not trial 82 / seed 37")
    p = canon(t82["params"])
    ctx = Context()
    flat_reference(ctx)
    log(f"reference trial 82: {describe(p)}")
    r = run_config(ctx, p, OUT / "reference_t82")
    s37 = _j(Path(r["seeds"]["37"]["dir"]) / "result.json")
    v3h = _j(V3_RUN / "final" / "holdout.json")
    v3m = _j(V3_RUN / "final" / "manifest.json")
    a = torch.load(s37["weights"], map_location="cpu", weights_only=False)["model"]
    b = torch.load(v3m["weights"], map_location="cpu", weights_only=True)
    chk = {"weights_equal": a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
           "scaler_file_equal": ctx.scaler_sha256 == v3m["scaler_sha256"],
           "steps_equal": s37["steps"] == v3m["steps"] and s37["warmup_steps"] == v3m["warmup_steps"],
           "train_loss_equal": s37["train_loss_mean"] == v3m["train_loss_mean"],
           "prediction_sha_equal": s37["prediction_sha256"] == v3h["prediction_sha256"],
           "pnl_equal": s37["replay"]["pnl_usdc"] == v3h["pnl_usdc"],
           "fees_equal": s37["replay"]["fees"] == v3h["fees"],
           "trades_equal": s37["replay"]["trades"] == v3h["trades"],
           "reversals_equal": s37["replay"]["reversals"] == v3h["reversals"]}
    chk["ok"] = bool(all(chk.values()))
    out = {"t": now(), "trial_v3": REF_TRIAL, "params_v3": t82["params"], "params": p, "cfg_id": r["cfg_id"], **r,
           "v3_seed37": {"pnl_usdc": v3h["pnl_usdc"], "fees": v3h["fees"], "trades": v3h["trades"],
                         "reversals": v3h["reversals"], "prediction_sha256": v3h["prediction_sha256"],
                         "weights_sha256": v3m["weights_sha256"], "scaler_sha256": v3m["scaler_sha256"]},
           "check": chk, "budget": "outside the 100-trial budget, not in optuna.db / ledger"}
    _jw(out, OUT / "reference_t82.json")
    log(f"reference seed-37 check vs v3: {chk}")
    if not chk["ok"]:
        raise RuntimeError("seed 37 of trial 82 does not reproduce the stored v3 result: study not started")
    return out


# ================================================================================================ study
def storage() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(OUT / 'optuna.db').as_posix()}"


def ledger_add(rec: dict) -> None:
    led = _j(OUT / "ledger.json") or {"schema": "rl-mlp-oracle-v4-ledger-1.0", "trials": []}
    led["trials"] = [t for t in led["trials"] if t["number"] != rec["number"]] + [rec]
    led["trials"].sort(key=lambda t: t["number"])
    _jw(led, OUT / "ledger.json")


def study(log=log) -> dict:
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    plan()
    ref = _j(OUT / "reference_t82.json")
    if not (ref and ref["check"]["ok"]):
        raise RuntimeError("run `reference` first (seed 37 of trial 82 must reproduce v3)")
    ctx = Context()
    _jw({"t": now(), **ctx.counts()}, OUT / "data_counts.json")
    flat_reference(ctx)
    st = storage()
    optuna.create_study(study_name=STUDY, storage=st, direction="maximize", load_if_exists=True)
    total = N_RANDOM + N_TPE
    while True:
        s0 = optuna.load_study(study_name=STUDY, storage=st)
        trials = s0.get_trials(deepcopy=False)
        done = [t for t in trials if t.state == TrialState.COMPLETE]
        if len(done) >= total:
            break
        if any(t.state not in (TrialState.COMPLETE, TrialState.RUNNING) for t in trials):
            raise RuntimeError("unexpected trial state in the study")
        run = [t for t in trials if t.state == TrialState.RUNNING]
        if run:
            number, flat = run[0].number, dict(run[0].params)
            s = s0
            log(f"resume trial {number}")
        else:
            k = len(trials)
            s = optuna.load_study(study_name=STUDY, storage=st,
                                  sampler=optuna.samplers.TPESampler(n_startup_trials=N_RANDOM, seed=SEED0 + k))
            ot = s.ask()
            flat = suggest(ot)
            number = ot.number
        phase = "random" if number < N_RANDOM else "tpe"
        log(f"trial {number} ({phase}) {describe(flat)}")
        t0 = time.perf_counter()
        r = run_config(ctx, flat, OUT / "runs")
        s.tell(number, r["value"])
        ledger_add({"number": number, "phase": phase, "sampler_seed": SEED0 + number, "optuna_params": flat, **r,
                    "wall_s": time.perf_counter() - t0, "t": now()})
        log(f"trial {number}: mean PnL {r['value']:.2f} worst {r['worst']:.2f} ({time.perf_counter() - t0:.0f}s)")
    led = _j(OUT / "ledger.json")
    if len(led["trials"]) != total or [t["number"] for t in led["trials"]] != list(range(total)):
        raise RuntimeError("ledger does not hold exactly the 100 trials")
    win = sorted(led["trials"], key=lambda t: (-t["value"], t["number"]))[0]
    out = {"t": now(), "winner": win["number"], "cfg_id": win["cfg_id"], "params": win["params"],
           "value": win["value"], "rule": "highest mean net PnL over seeds 37 / 38 / 39 on [2026-08-01, 2026-11-03) "
           "(ties -> earlier trial)", "dirs": {s: win["seeds"][s]["dir"] for s in win["seeds"]},
           "scaler": str(OUT / "scalers" / "development.json"), "optuna_db": str(OUT / "optuna.db"), "study": STUDY}
    _jw(out, OUT / "winner.json")
    log(f"winner: trial {win['number']} mean PnL {win['value']:.2f}")
    return led


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.mlp_oracle4")
    ap.add_argument("cmd", choices=["counts", "reference", "study", "all"])
    a = ap.parse_args(argv)
    if a.cmd != "counts":
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
    if a.cmd == "counts":
        print(json.dumps(Context().counts(), indent=1))
    elif a.cmd == "reference":
        reference()
    elif a.cmd == "study":
        study()
    else:
        reference()
        study()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
