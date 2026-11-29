"""MLP HPO v6: early stopping on July, adaptive clipping in the space, three monthly replays with a zero-close
rejection rule (configs/rl_mlp_oracle_v6.json).

    python -m trilevel_v1.rl.mlp_oracle6 counts     # rows, split, month grids (no training)
    python -m trilevel_v1.rl.mlp_oracle6 check      # launcher-path checks in checks/ (own Optuna databases)
    python -m trilevel_v1.rl.mlp_oracle6 study      # 3 enqueued v5 trials + 25 random + 75 TPE, resumable
    python -m trilevel_v1.rl.mlp_oracle6 report     # reports/rl_mlp_oracle_v6.md + csv

v5 space (+ clip_mode / clip_tail), 354 features, full q of t68, label = position after the open of t + 1. Training
targets before 2026-07-01, July = CE validation for early stopping (<= 15 epochs, patience 3, strict improvement,
ties -> earlier). Per seed (37, 38, 39 in order) the best checkpoint is replayed on August, September and October
2026 separately from 10 000 USDC; the first seed x month without a real close prunes the trial (constraint
zero_close_month = +1, PRUNED, no value). Complete trials are told 0.5 mean(9 scores) + 0.5 mean(3 lowest).
August-October is the period of economic selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import polars as pl

from . import closed_score as CS
from . import data as rldata
from . import mlp_oracle as V1
from . import mlp_oracle2 as V2
from . import mlp_oracle3 as M3
from . import mlp_oracle4 as M4

CFG = Path("configs/rl_mlp_oracle_v6.json")
OUT = rldata.RL_ROOT / "runs" / "mlp_oracle_v6"
V5_RUN = Path(os.environ.get("TRILEVEL_MLP_V5_RUN", rldata.WT_ROOT.parent / "TrilevelOptTrader-mlp5" / "data" / "rl"
                             / "runs" / "mlp_oracle_v5"))
STUDY = "rl_mlp_oracle_v6"
SEEDS = (37, 38, 39)
SEED0 = 37
START_V5 = (0, 80, 96)
N_START, N_RANDOM, N_TPE = len(START_V5), 25, 75
TOTAL = N_START + N_RANDOM + N_TPE                          # 103 trials
VALID_UTC = ("2026-07-01T00:00:00Z", "2026-08-01T00:00:00Z")
MONTHS = (("2026-08", "2026-08-01T00:00:00Z", "2026-09-01T00:00:00Z"),
          ("2026-09", "2026-09-01T00:00:00Z", "2026-10-01T00:00:00Z"),
          ("2026-10", "2026-10-01T00:00:00Z", "2026-11-01T00:00:00Z"))
MAX_EPOCHS, PATIENCE = 15, 3
BATCH, WARM_SHARE = 256, 0.05
CLIP_MODES = ("off", "adaptive")
CLIP_TAIL = (0.005, 0.05)
CLIP_WARM, CLIP_WINDOW = 256, 1024
CONSTRAINT_KEY = "zero_close_month"
EVAL_BATCH = M3.EVAL_BATCH
COMPLETE, REJECTED, NUMERICAL = "complete", "rejected", "numerical_error"

_j, _jw, _pw, sha_file, now, log, ns = V1._j, V1._jw, V1._pw, V1.sha_file, V1.now, V1.log, V1.ns


class DeadlineReached(RuntimeError):
    """The time limit of a study extension was reached at a safe boundary (nothing partial is told to Optuna)."""


DEADLINE = None                                                # unix seconds; set only by the extension driver


def check_deadline(where: str) -> None:
    if DEADLINE is not None and time.time() >= DEADLINE:
        raise DeadlineReached(where)


def cfg() -> dict:
    return _j(CFG)


def objective_weights() -> tuple[float, float, int]:
    o = cfg()["objective"]
    if o["cells"] != len(SEEDS) * len(MONTHS):
        raise RuntimeError("objective cells != seeds x months")
    return float(o["weight_mean_all"]), float(o["weight_mean_lowest"]), int(o["n_lowest"])


def phase_of(number: int, n_start: int = N_START, n_random: int = N_RANDOM) -> str:
    if number < n_start:
        return "v5_start"
    return "random" if number < n_start + n_random else "tpe"


def make_sampler(number: int, n_start: int = N_START, n_random: int = N_RANDOM):
    import optuna
    if phase_of(number, n_start, n_random) == "tpe":
        return optuna.samplers.TPESampler(n_startup_trials=0, seed=SEED0 + number)
    return optuna.samplers.RandomSampler(seed=SEED0 + number)


# ================================================================================================ parameters
def suggest(t) -> dict:
    """v5 proposal order, then clip_mode, then clip_tail (only for adaptive)."""
    p = M4.suggest(t)
    p["clip_mode"] = t.suggest_categorical("clip_mode", list(CLIP_MODES))
    if p["clip_mode"] == "adaptive":
        p["clip_tail"] = t.suggest_float("clip_tail", *CLIP_TAIL, log=True)
    return p


def canon(p: dict) -> dict:
    """v5 canonical configuration + clip {mode, tail} (tail None for off)."""
    c = M4.canon(p)
    if "clip" in p:
        mode, tail = p["clip"]["mode"], p["clip"]["tail"]
    else:
        mode, tail = p["clip_mode"], p.get("clip_tail")
    if mode not in CLIP_MODES:
        raise ValueError(f"clip_mode {mode}")
    if mode == "adaptive":
        tail = float(tail)
        if not CLIP_TAIL[0] <= tail <= CLIP_TAIL[1]:
            raise ValueError(f"clip_tail {tail} outside {CLIP_TAIL}")
    else:
        if tail is not None:
            raise ValueError("clip_tail given with clip_mode off")
    c["clip"] = {"mode": mode, "tail": tail}
    return c


def cfg_id(p: dict) -> str:
    return hashlib.sha256(json.dumps(canon(p), sort_keys=True).encode()).hexdigest()[:16]


def describe(p: dict) -> str:
    c = canon(p)
    cl = "clip off" if c["clip"]["mode"] == "off" else f"clip q{1 - c['clip']['tail']:.4f}"
    return f"{M4.describe(p)} {cl}"


def start_params() -> list:
    """v5 trials 0, 80, 96 (v5 ledger, checked against the config and the v5 ranking) + clip adaptive 0.01."""
    st = cfg()["start_trials"]
    if [s["v5_trial"] for s in st] != list(START_V5):
        raise RuntimeError("config start_trials are not v5 trials 0, 80, 96 in this order")
    led = _j(V5_RUN / "ledger.json")
    if led is None:
        raise RuntimeError(f"v5 ledger missing: {V5_RUN / 'ledger.json'}")
    by = {t["number"]: t for t in led["trials"]}
    rank = {n: pl_ for n, pl_ in CS.ranking({n: t for n, t in by.items()}) if pl_ is not None}
    out = []
    for s in st:
        t = by[s["v5_trial"]]
        if not t["admissible"] or rank.get(s["v5_trial"]) != s["v5_rank"] or t["cfg_id"] != s["v5_cfg_id"]:
            raise RuntimeError(f"v5 trial {s['v5_trial']}: not admissible / rank / cfg_id differ from the config")
        if M4.cfg_id(t["optuna_params"]) != t["cfg_id"] or M4.canon(t["optuna_params"]) != t["params"]:
            raise RuntimeError(f"v5 trial {s['v5_trial']}: ledger parameters inconsistent")
        p = dict(t["optuna_params"])
        if set(s["add"]) != {"clip_mode", "clip_tail"} or s["add"]["clip_mode"] != "adaptive":
            raise RuntimeError("start trial clip additions")
        p.update(s["add"])
        canon(p)
        out.append(p)
    return out


def recipe() -> dict:
    return {"batch": BATCH, "schedule": "warmup_first_epoch_then_constant", "warm_share": WARM_SHARE,
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "early_stopping": "July soft CE 50/50, strict",
            "optimizer": "AdamW(betas=(0.9, 0.999), eps=1e-8)", "dtype": "float32", "amp": False, "tf32": False,
            "clip_warm_updates": CLIP_WARM, "clip_window": CLIP_WINDOW, "clip_quantile_method": "linear"}


def trial_objective(cells: list[float]) -> dict:
    """0.5 mean(all 9) + 0.5 mean(3 lowest) (weights from the configuration)."""
    wm, wl, k = objective_weights()
    a = np.asarray(cells, np.float64)
    if len(a) != len(SEEDS) * len(MONTHS) or not np.all(np.isfinite(a)):
        raise ValueError(f"objective needs {len(SEEDS) * len(MONTHS)} finite cells")
    mean_all = float(a.mean())
    mean_low = float(np.sort(a)[:k].mean())
    return {"mean_all": mean_all, "mean_lowest": mean_low, "value": wm * mean_all + wl * mean_low,
            "weights": [wm, wl], "n_lowest": k}


# ================================================================================================ context
class Context:
    """Development + replay feature rows, the training-part scaler, the t68 targets, July rows, month grids."""

    def __init__(self, device: str = "cuda", root: Path = OUT):
        torch = V1.setup_torch()
        from trilevel_v1 import oracle_budget as ob
        from trilevel_v1.market import horizon
        from trilevel_v1.students import common as SC
        from trilevel_v1.students.market_only import prep
        self.torch, self.dev = torch, device
        self.data = M3.Data(with_holdout=True)
        d = self.data
        n = d.grid.n
        self.h0 = n
        rows = np.arange(n)
        ms = d.grid.row(ns(VALID_UTC[0]))
        if d.grid.holdout_ns != ns(VALID_UTC[1]):
            raise RuntimeError("development end != validation end")
        self.rows = np.flatnonzero(d.elig & (rows + 1 < ms))                     # training (target t + 1 < July)
        self.valid = np.flatnonzero(d.elig & (rows + 1 >= ms) & (rows + 1 < n))  # July targets
        if int(self.valid[-1]) + 1 != n - 1 or int(self.rows[-1]) + 1 != ms - 1 or int(self.valid[0]) + 1 != ms:
            raise RuntimeError("split rows")
        self.near_valid = d.near[self.valid]
        if not (self.near_valid.any() and (~self.near_valid).any()):
            raise RuntimeError("a change group is missing in July")
        self.q_valid = d.q[self.valid].astype(np.float64)
        m = SC.load_eval_market(V1.EVAL_MARKET_RUN / "eval_market.npz")
        if int(m.t_ns[0]) != ns(MONTHS[0][1]) or not np.array_equal(d.minute[n:n + len(m.t_ns)], m.t_ns):
            raise RuntimeError("replay market minutes != feature minutes")
        self.months = {}
        for name, a, b in MONTHS:
            i0, i1 = m.index_of(ns(a)), m.index_of(ns(b))
            if int(m.t_ns[i0]) != ns(a) or int(m.t_ns[i1 - 1]) + V1.NS_MIN != ns(b) or i1 - i0 != (ns(b) - ns(a)) // V1.NS_MIN:
                raise RuntimeError(f"month {name}: grid not complete")
            hz = horizon(m.slice(i0, i1))
            g = ob.prepare(hz, terminal="mtm_v2")
            if g.equity0 != 10000.0:
                raise RuntimeError("replay equity0")
            self.months[name] = {"utc": [a, b], "i0": int(i0), "i1": int(i1), "hz": hz, "g": g,
                                 "dec": np.arange(g.L, dtype=np.int64), "t_ns": m.t_ns[i0:i1]}
        self.end = n + max(v["i1"] for v in self.months.values())
        self.pp = prep.fit(d.X, self.rows)
        self.pp["sha"] = prep.sha(self.pp)
        self.scaler_file = root / "scalers" / "train_before_july.json"
        _jw(prep.to_json(self.pp, d.names), self.scaler_file)
        self.scaler_sha256 = sha_file(self.scaler_file)
        self.Z = torch.from_numpy(prep.apply(d.X[:self.end], self.pp)).to(device)
        self.bufs = M4._Q(torch.from_numpy(d.q).to(device))
        self.rc = recipe()

    def counts(self) -> dict:
        d = self.data
        nr = d.near[self.rows]
        w = d.weights(self.rows)
        return {"dev_rows": int(d.grid.n), "training_rows": int(len(self.rows)),
                "training_rows_range": [int(self.rows[0]), int(self.rows[-1])],
                "training_near": int(nr.sum()), "training_far": int((~nr).sum()),
                "row_weight": {"near": float(w[nr][0]), "far": float(w[~nr][0])},
                "valid_rows": int(len(self.valid)), "valid_rows_range": [int(self.valid[0]), int(self.valid[-1])],
                "valid_near": int(self.near_valid.sum()), "valid_far": int((~self.near_valid).sum()),
                "valid_utc": list(VALID_UTC), "scaler": str(self.scaler_file), "scaler_sha256": self.scaler_sha256,
                "scaler_n_rows": self.pp["n_rows"],
                "months": {k: {"utc": v["utc"], "minutes": int(v["g"].n), "decision_rows": int(v["g"].L),
                               "feature_rows": [int(self.h0 + v["i0"]), int(self.h0 + v["i0"] + v["g"].L - 1)]}
                           for k, v in self.months.items()},
                "feature_meta": d.feature_meta}


# ================================================================================================ training
class Run(M4.Run):
    """v5 network / optimiser; several epochs with early stopping on July and the trial's clipping rule."""

    _canon = staticmethod(lambda p: canon(p))

    def __init__(self, ctx: Context, p: dict, seed: int):
        super().__init__(ctx, p, seed)                       # M4.Run: seed, model, AdamW, rows, weights, offsets
        self.p6 = canon(p)
        self.ctx = ctx
        self.clip = self.p6["clip"]
        self.thresholds, self.epoch_of = [], []
        self.hist = deque(maxlen=CLIP_WINDOW)
        self.ce_hist = []
        self.best = None

    def train_epoch_e(self, e: int) -> bool:
        torch = self.torch
        params = [x for x in self.model.parameters()]
        self.model.train()
        perm = torch.from_numpy(np.random.default_rng([self.seed, 1, e]).permutation(self.N)).to(self.dev)
        adaptive = self.clip["mode"] == "adaptive"
        qtl = 1.0 - (self.clip["tail"] or 0.0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(self.spe):
            check_deadline(f"batch {k} of epoch {e + 1}")       # before the batch: no update half-applied
            pos = perm[k * self.B:(k + 1) * self.B]
            idx = self.rows[pos]
            outs = self.model(V1.gather(self.Z, idx, self.off))
            loss = (self.w[pos] * V1.soft_ce(outs[0], self.q[idx])).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x.grad) for x in params
                                                       if x.grad is not None]))
            lv, gv = float(loss.item()), float(gn.item())
            if not (math.isfinite(lv) and math.isfinite(gv)):
                self.aborted = {"epoch": e + 1, "step": self.step, "loss": lv, "grad_norm": gv}
                self.train_s += time.perf_counter() - t0
                return False
            thr = float(np.quantile(np.asarray(self.hist, np.float64), qtl)) \
                if adaptive and self.step >= CLIP_WARM else None
            self.hist.append(gv)                               # after the threshold of this update is fixed
            self.norms.append(gv)
            self.thresholds.append(np.nan if thr is None else thr)
            self.epoch_of.append(e + 1)
            self.loss_sum += lv * int(idx.shape[0])
            if thr is not None:
                torch.nn.utils.clip_grad_norm_(params, thr)
            self.clipped.append(thr is not None and gv > thr)
            for gr in self.opt.param_groups:
                gr["lr"] = self.lr(self.step)                  # warm-up steps < ceil(5 % of one epoch), then constant
            self.opt.step()
            self.step += 1
        torch.cuda.synchronize()
        self.train_s += time.perf_counter() - t0
        return True

    def valid_ce(self) -> dict:
        lg = self.logits(self.ctx.valid)
        ce = -(self.ctx.q_valid * V2.log_softmax(lg)).sum(1)
        return V2.score_5050(ce, self.ctx.near_valid)

    def fit(self) -> dict:
        """<= 15 epochs; best = strictly lowest July CE (ties -> earlier); stop after 3 epochs without improvement."""
        best_ce, bad, reason = math.inf, 0, None
        for e in range(MAX_EPOCHS):
            loss0, n0 = self.loss_sum, self.step
            if not self.train_epoch_e(e):
                return {"status": NUMERICAL, "aborted": self.aborted, "ce_history": self.ce_hist}
            check_deadline(f"July validation after epoch {e + 1}")
            sc = self.valid_ce()
            ce = sc["score"]
            rec = {"epoch": e + 1, "ce_5050": ce, "ce_near": sc["ce_near"], "ce_far": sc["ce_far"],
                   "ce_all": sc["ce_all"], "train_loss_mean": (self.loss_sum - loss0) / max(1, self.N),
                   "steps": self.step - n0, "clipped_share": float(np.mean(self.clipped[n0:]))}
            improved = ce is not None and math.isfinite(ce) and ce < best_ce
            if improved:
                best_ce, bad = ce, 0
                self.best = {"epoch": e + 1, "ce": ce, "step": self.step,
                             "state": {k: v.detach().clone() for k, v in self.model.state_dict().items()}}
            else:
                bad += 1
            rec["improved"] = bool(improved)
            self.ce_hist.append(rec)
            if bad >= PATIENCE:
                reason = "patience"
                break
        if reason is None:
            reason = "max_epochs"
        if self.best is None:
            return {"status": NUMERICAL, "aborted": {"reason": "no finite July CE in any epoch"},
                    "ce_history": self.ce_hist}
        self.model.load_state_dict(self.best["state"])
        return {"status": "ok", "best_epoch": self.best["epoch"], "best_ce": self.best["ce"],
                "epochs_run": len(self.ce_hist), "stop_reason": reason, "ce_history": self.ce_hist}

    def save(self, path: Path, extra: dict) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        self.torch.save({"params": self.p6, "head": M4.HEAD, "classes": ["FLAT", "LONG", "SHORT"], "recipe": self.rc,
                         "seed": self.seed, "best_epoch": self.best["epoch"], "best_step": self.best["step"],
                         "best_ce": self.best["ce"], "spe": self.spe, "N": self.N, **extra,
                         "model": {k: v.detach().cpu() for k, v in self.best["state"].items()}}, tmp)
        os.replace(tmp, path)
        return sha_file(path)

    def load_best(self, path: Path) -> dict:
        ck = self.torch.load(path, map_location=self.dev, weights_only=False)
        if self._canon(ck["params"]) != self.p6 or ck["seed"] != self.seed:
            raise RuntimeError(f"{path}: checkpoint of different inputs")
        self.model.load_state_dict({k: v.to(self.dev) for k, v in ck["model"].items()})
        self.best = {"epoch": ck["best_epoch"], "ce": ck["best_ce"], "step": ck["best_step"]}
        return ck


# ================================================================================================ replay
def daily_equity(ctx: Context, month: str, path_equity: np.ndarray, equity_final: float) -> np.ndarray:
    """Account value at 00:00 UTC of every day of the month (equity0 first, equity_final last)."""
    mo = ctx.months[month]
    g, L = mo["g"], int(mo["hz"].L)
    days = int(g.n) // 1440
    if days * 1440 != int(g.n):
        raise RuntimeError("month is not whole days")
    ends = np.minimum(np.arange(1, days + 1) * 1440 - 1, L)
    eq = np.r_[g.equity0, np.asarray(path_equity, np.float64)[ends]]
    if abs(eq[-1] - equity_final) > CS.TOL_USDC:
        raise RuntimeError("daily equity end != equity_final")
    eq[-1] = equity_final
    return eq


def replay_month(ctx: Context, month: str, sides: np.ndarray, label: str) -> dict:
    """v5 execution on the month sub-grid from FLAT / 10 000 USDC; closed-position score of the same trades."""
    from trilevel_v1.replay import replay
    from trilevel_v1.students.market_only import evaluate as EV
    mo = ctx.months[month]
    g, hz = mo["g"], mo["hz"]
    pred = EV.full_targets(g.n, mo["dec"], sides)
    ex = EV.execute(g, pred, 0)
    ec = EV.economics(hz, g, ex, 0, label)
    if not ec["checks"]["ok"]:
        raise RuntimeError(f"replay checks failed: {label}")
    e = ec["economics"]
    side = np.asarray(ec["side"])[:g.L + 1]
    rp = {k: e[k] for k in ("pnl_usdc", "pnl_pct", "equity_final", "fees", "funding", "turnover_usdc", "openings",
                            "closes_real", "reversals", "trades", "exposure_share_minutes", "max_drawdown_close",
                            "open_side_at_end", "open_at_end")}
    rp["time_share_position"] = {s: float((side == v).mean()) for s, v in (("FLAT", 0), ("LONG", 1), ("SHORT", -1))}
    rp["side_share_prediction"] = {s: float((sides == v).mean()) for s, v in (("FLAT", 0), ("LONG", 1),
                                                                             ("SHORT", -1))}
    rp["checks"] = ec["checks"]
    rep = replay(hz, ex["trades"], g.equity0, run_id=label, terminal="mtm_v2")
    sc = CS.seed_score(rep.trades, rep.summary, g.equity0)
    eq = {"pnl": sc["pnl_mtm_usdc"] == rp["pnl_usdc"], "fees": abs(sc["fees"] - rp["fees"]) <= CS.TOL_USDC,
          "funding": abs(sc["funding"] - rp["funding"]) <= CS.TOL_USDC, "openings": sc["openings"] == rp["openings"],
          "closes": sc["closes"] == rp["closes_real"]}
    if not all(eq.values()):
        raise RuntimeError(f"{label}: closed-score booking differs from the economics {eq}")
    tr = ex["trades"]
    first_entry = int(tr["entry"].min()) if len(tr) else None
    rp["first_entry_row"] = first_entry
    rp["equity_start"] = float(g.equity0)
    return {"replay": rp, "closed_score": sc, "ex": ex,
            "equity_daily": daily_equity(ctx, month, rep.path["equity"], float(rep.summary["equity_final"]))}


def run_month(ctx: Context, run: Run, cid: str, seed: int, month: str, d: Path, side_hook=None,
              prefix: str = "mlp6") -> dict:
    res = _j(d / "result.json")
    if res and res.get("complete"):
        return res
    mo = ctx.months[month]
    t0 = time.perf_counter()
    rows = mo["dec"] + ctx.h0 + mo["i0"]
    lg = run.logits(rows)
    pf = M3.pred_frame(rows, lg).with_columns(pl.Series("month_row", mo["dec"]),
                                              pl.Series("minute_ns", mo["t_ns"][mo["dec"]]))
    _pw(pf, d / "prediction.parquet")
    psha = sha_file(d / "prediction.parquet")
    sides = pf["side"].to_numpy()
    override = None
    if side_hook is not None:                                  # launcher checks only (never in the study)
        new = np.asarray(side_hook(seed, month, sides), np.int8)
        if not np.array_equal(new, sides):
            override = {"rows_changed": int((new != sides).sum()), "rule": getattr(side_hook, "rule", "check")}
        sides = new
    label = f"{prefix}_{cid}_s{seed}_{month}"
    r = replay_month(ctx, month, sides, label)
    if sha_file(d / "prediction.parquet") != psha:
        raise RuntimeError("prediction changed during execution")
    ex = r["ex"]
    _pw(pl.DataFrame({"entry_idx": ex["trades"]["entry"].astype(np.int64),
                      "exit_idx": ex["trades"]["exit"].astype(np.int64),
                      "side": ex["trades"]["side"].astype(np.int8), "terminal": ex["trades"]["terminal"]}),
        d / "trades.parquet")
    eqd = r["equity_daily"]
    _pw(pl.DataFrame({"day": np.arange(len(eqd), dtype=np.int32), "equity": eqd}), d / "equity_daily.parquet")
    res = {"cfg_id": cid, "seed": seed, "month": month, "utc": mo["utc"], "best_epoch": run.best["epoch"],
           "prediction": str(d / "prediction.parquet"), "prediction_sha256": psha, "side_override": override,
           "replay": r["replay"], "closed_score": r["closed_score"], "equity_daily": eqd.tolist(),
           "executor_refused_rows": int(ex["refused_rows"]), "replay_s": time.perf_counter() - t0, "t": now(),
           "complete": True}
    _jw(res, d / "result.json")
    return res


class Arch:
    """Network family used by run_seed / run_config: canonical form, id, training class, replay label prefix.
    The study uses mlp_arch() (the v6 MLP); the TCN diagnosis (mlp_oracle6_tcn) passes its own."""

    def __init__(self, name, canon_fn, cfg_id_fn, run_cls, prefix):
        self.name, self.canon, self.cfg_id, self.Run, self.prefix = name, canon_fn, cfg_id_fn, run_cls, prefix


def mlp_arch() -> Arch:
    return Arch("mlp", canon, cfg_id, Run, "mlp6")


def run_seed(ctx: Context, p: dict, seed: int, root: Path, side_hook=None, log=log, arch: Arch | None = None) -> dict:
    """Train seed (or reuse its stored best checkpoint), then replay the months in order until the first month
    without a real close. Returns {"status", "train", "months": [result...], "rejected_month"}."""
    A = arch or mlp_arch()
    canon, cfg_id, Run = A.canon, A.cfg_id, A.Run           # noqa: N806 (family of this run)
    torch = ctx.torch
    cid = cfg_id(p)
    d = root / cid / f"s{seed}"
    tj = _j(d / "train.json")
    run = None
    if tj and tj.get("complete"):
        if canon(tj["params"]) != canon(p) or tj["seed"] != seed or tj["cfg_id"] != cid:
            raise RuntimeError(f"{d}: stored training of different inputs")
        if tj["status"] == NUMERICAL:
            return {"status": NUMERICAL, "train": tj, "months": []}
    else:
        check_deadline(f"before training seed {seed}")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        run = Run(ctx, p, seed)
        fit = run.fit()
        norms = np.asarray(run.norms, np.float64)
        _pw(pl.DataFrame({"step": np.arange(len(norms), dtype=np.int32),
                          "epoch": np.asarray(run.epoch_of, np.int16), "grad_norm": norms,
                          "threshold": np.asarray(run.thresholds, np.float64),
                          "clipped": np.asarray(run.clipped, bool)}), d / "grad_norms.parquet")
        tj = {"cfg_id": cid, "params": canon(p), "seed": seed, "recipe": ctx.rc, "status": fit["status"],
              **{k: v for k, v in fit.items() if k != "status"},
              "training_rows": run.N, "training_rows_range": [int(ctx.rows[0]), int(ctx.rows[-1])],
              "valid_rows": int(len(ctx.valid)), "steps": run.step, "steps_per_epoch": run.spe,
              "warmup_steps": run.warm, "n_params": run.n_params, "clip": run.clip,
              "grad_norm": M3.norm_stats(norms), "clipped_steps": int(np.sum(run.clipped)),
              "clipped_share": float(np.mean(run.clipped)) if run.clipped else 0.0,
              "threshold": M3.norm_stats(np.asarray(run.thresholds)[np.isfinite(run.thresholds)])
              if run.thresholds else {"n": 0},
              "scaler": str(ctx.scaler_file), "scaler_sha256": ctx.scaler_sha256, "scaler_sha": ctx.pp["sha"],
              "train_s": run.train_s, "wall_s": time.perf_counter() - t0,
              "peak_vram_alloc_gb": torch.cuda.max_memory_allocated() / 1e9, "t": now()}
        if fit["status"] == "ok":
            wsha = run.save(d / "ckpt.pt", {"scaler_sha": ctx.pp["sha"], "scaler_file_sha256": ctx.scaler_sha256})
            chk = run.valid_ce()["score"]                       # loaded best weights reproduce the best July CE
            if chk != fit["best_ce"]:
                raise RuntimeError(f"{cid} s{seed}: best checkpoint CE {chk} != {fit['best_ce']}")
            tj.update({"weights": str(d / "ckpt.pt"), "weights_sha256": wsha, "best_ce_recomputed": chk})
        tj["complete"] = True
        _jw(tj, d / "train.json")
        log(f"  seed {seed}: {fit['status']} best epoch {fit.get('best_epoch')} / {len(fit['ce_history'])} "
            f"({fit.get('stop_reason')}) CE {fit.get('best_ce')} clipped {tj['clipped_share']:.4f} "
            f"({tj['wall_s']:.0f}s)")
        if fit["status"] == NUMERICAL:
            del run
            torch.cuda.empty_cache()
            return {"status": NUMERICAL, "train": tj, "months": []}
    out = []
    for name, _, _ in MONTHS:
        md = d / name
        res = _j(md / "result.json")
        if not (res and res.get("complete")):
            check_deadline(f"before replay seed {seed} {name}")
            if run is None:
                run = Run(ctx, p, seed)
                run.load_best(d / "ckpt.pt")
                if sha_file(d / "ckpt.pt") != tj["weights_sha256"]:
                    raise RuntimeError(f"{d}: checkpoint changed")
            res = run_month(ctx, run, cid, seed, name, md, side_hook, A.prefix)
        if res["cfg_id"] != cid or res["seed"] != seed or res["month"] != name:
            raise RuntimeError(f"{md}: stored replay of different inputs")
        out.append(res)
        sc = res["closed_score"]
        log(f"    {name}: score {sc['score_usdc']:.2f} closes {sc['closes']} PnL mtm {res['replay']['pnl_usdc']:.2f} "
            f"fees {res['replay']['fees']:.2f}")
        if sc["closes"] < CS.MIN_CLOSES:
            break
    if run is not None:
        del run
        torch.cuda.empty_cache()
    rej = next((r["month"] for r in out if r["closed_score"]["closes"] < CS.MIN_CLOSES), None)
    return {"status": REJECTED if rej else COMPLETE, "train": tj, "months": out, "rejected_month": rej}


def run_config(ctx: Context, p: dict, root: Path, side_hook=None, log=log, arch: Arch | None = None) -> dict:
    """Seeds 37, 38, 39 in order; stop at the first numerical error or zero-close month. Writes decision.json."""
    A = arch or mlp_arch()
    canon, cfg_id = A.canon, A.cfg_id
    cid = cfg_id(p)
    seeds = {}
    status, first = COMPLETE, None
    for sd in SEEDS:
        r = run_seed(ctx, p, sd, root, side_hook, log, A)
        seeds[str(sd)] = r
        if r["status"] == NUMERICAL:
            status, first = NUMERICAL, {"seed": sd, "aborted": r["train"].get("aborted")}
            break
        if r["status"] == REJECTED:
            status = REJECTED
            first = {"seed": sd, "month": r["rejected_month"],
                     "replays_done": [{"seed": int(sd2), "month": m["month"], "score_usdc": m["closed_score"]["score_usdc"],
                                       "closes": m["closed_score"]["closes"]}
                                      for sd2, rr in seeds.items() for m in rr["months"]]}
            break
    n_train = sum(1 for r in seeds.values())
    n_rep = sum(len(r["months"]) for r in seeds.values())
    dec = {"cfg_id": cid, "params": canon(p), "status": status, "first_stop": first, "trainings": n_train,
           "replays": n_rep, "skipped_trainings": len(SEEDS) - n_train,
           "skipped_replays": len(SEEDS) * len(MONTHS) - n_rep, "t": now()}
    old = _j(root / cid / "decision.json")
    if old and (old["status"], old["first_stop"]) != (dec["status"], dec["first_stop"]):
        raise RuntimeError(f"{cid}: decision differs from the stored one")
    if not old:
        _jw(dec, root / cid / "decision.json")
    return {"cfg_id": cid, "params": canon(p), "status": status, "first_stop": first, "seeds": seeds, "decision": dec}


# ================================================================================================ study driver
def cells_of(res: dict, p: dict) -> list[dict]:
    """Exactly 9 complete replays (3 seeds x 3 months) of this configuration, else the trial is not told."""
    cid = cfg_id(p)
    out = []
    if sorted(res["seeds"]) != sorted(str(s) for s in SEEDS):
        raise RuntimeError(f"{cid}: seeds {sorted(res['seeds'])} != {list(SEEDS)}")
    for sd in SEEDS:
        r = res["seeds"][str(sd)]
        tj = r["train"]
        if not (tj.get("complete") and tj["status"] == "ok" and tj["seed"] == sd and tj["cfg_id"] == cid
                and canon(tj["params"]) == canon(p)):
            raise RuntimeError(f"{cid} s{sd}: training is not one complete result of this configuration")
        if [m["month"] for m in r["months"]] != [m[0] for m in MONTHS]:
            raise RuntimeError(f"{cid} s{sd}: months {[m['month'] for m in r['months']]}")
        for m in r["months"]:
            if not (m.get("complete") and m["seed"] == sd and m["cfg_id"] == cid
                    and m["best_epoch"] == tj["best_epoch"] and m["closed_score"]["closes"] >= CS.MIN_CLOSES):
                raise RuntimeError(f"{cid} s{sd} {m['month']}: replay not admissible / inconsistent")
            out.append({"seed": sd, "month": m["month"], "score_usdc": m["closed_score"]["score_usdc"]})
    return out


def _set_constraint(s, number: int, value: float) -> None:
    import optuna
    fz = s._storage.get_trial(s._storage.get_trial_id_from_study_id_trial_number(s._study_id, number))
    key = f"constraints:{CONSTRAINT_KEY}"
    if key in fz.system_attrs:                                 # set before an interruption that came before tell
        if float(fz.system_attrs[key]) != float(value):
            raise RuntimeError(f"trial {number}: stored constraint {fz.system_attrs[key]} != {value}")
        return
    optuna.trial.Trial(s, fz._trial_id).set_constraint(CONSTRAINT_KEY, float(value))


def finish_trial(s, number: int, p: dict, res: dict) -> dict:
    """complete -> constraint 0, tell value; rejected -> constraint +1, PRUNED (no value, no reports);
    numerical error -> FAIL (no value, no constraint)."""
    import optuna
    from optuna.trial import TrialState
    fz = s._storage.get_trial(s._storage.get_trial_id_from_study_id_trial_number(s._study_id, number))
    if fz.intermediate_values:
        raise RuntimeError(f"trial {number}: intermediate values present")
    tr = optuna.trial.Trial(s, fz._trial_id)
    tr.set_user_attr("status", res["status"])
    tr.set_user_attr("cfg_id", res["cfg_id"])
    if res["status"] == COMPLETE:
        cells = cells_of(res, p)
        ob = trial_objective([c["score_usdc"] for c in cells])
        _set_constraint(s, number, 0.0)
        s.tell(number, ob["value"])
        return {"status": COMPLETE, "admissible": True, "constraint": 0.0, "cells": cells, **ob}
    if res["status"] == REJECTED:
        tr.set_user_attr("first_stop", json.dumps(res["first_stop"]))
        _set_constraint(s, number, 1.0)
        s.tell(number, state=TrialState.PRUNED)
        return {"status": REJECTED, "admissible": False, "constraint": 1.0, "value": None, "cells": None}
    if res["status"] == NUMERICAL:
        tr.set_user_attr("numerical_error", json.dumps(res["first_stop"]))
        s.tell(number, state=TrialState.FAIL)
        return {"status": NUMERICAL, "admissible": False, "constraint": None, "value": None, "cells": None}
    raise RuntimeError(f"unknown trial status {res['status']}")


def seed_record(r: dict) -> dict:
    tj = r["train"]
    out = {"train_status": tj["status"], "best_epoch": tj.get("best_epoch"), "epochs_run": tj.get("epochs_run"),
           "stop_reason": tj.get("stop_reason"), "best_ce": tj.get("best_ce"),
           "ce_history": [h["ce_5050"] for h in tj.get("ce_history", [])], "clipped_share": tj["clipped_share"],
           "threshold_median": tj["threshold"].get("median"), "grad_norm_median": tj["grad_norm"].get("median"),
           "n_params": tj["n_params"], "train_s": tj["train_s"], "aborted": tj.get("aborted"),
           "weights_sha256": tj.get("weights_sha256"), "months": {}}
    for m in r["months"]:
        sc, rp = m["closed_score"], m["replay"]
        out["months"][m["month"]] = {
            "score_usdc": sc["score_usdc"], "closes": sc["closes"], "openings": sc["openings"], "fees": sc["fees"],
            "funding": sc["funding"], "funding_closed": sc["funding_closed"], "funding_open": sc["funding_open"],
            "realized_price_closed": sc["realized_price_closed"], "unrealized_open": sc["unrealized_open"],
            "open_at_end": sc["open_at_end"], "open_side": sc["open_side"], "pnl_mtm_usdc": sc["pnl_mtm_usdc"],
            "max_drawdown_close": rp["max_drawdown_close"], "trades": rp["trades"], "reversals": rp["reversals"],
            "time_share_position": rp["time_share_position"], "equity_daily": m["equity_daily"],
            "prediction_sha256": m["prediction_sha256"], "side_override": m["side_override"]}
    return out


def ledger_add(path: Path, rec: dict) -> None:
    led = _j(path) or {"schema": "rl-mlp-oracle-v6-ledger-1.0", "trials": []}
    led["trials"] = [t for t in led["trials"] if t["number"] != rec["number"]] + [rec]
    led["trials"].sort(key=lambda t: t["number"])
    _jw(led, path)


def drive(st: str, runner, ledger: Path, starts: list, n_random: int = N_RANDOM, n_tpe: int = N_TPE,
          origins: tuple = START_V5, log=log) -> list:
    """The study loop used by the launcher. runner(p) -> run_config result."""
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_start = len(starts)
    total = n_start + n_random + n_tpe
    finished = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)
    optuna.create_study(study_name=STUDY, storage=st, direction="maximize", load_if_exists=True)
    s0 = optuna.load_study(study_name=STUDY, storage=st)
    have = s0.get_trials(deepcopy=False)
    for i, p in enumerate(starts):
        if i < len(have):
            if have[i].system_attrs.get("fixed_params", have[i].params) != p:
                raise RuntimeError(f"trial {i} is not start trial {i}")
        else:
            s0.enqueue_trial(p, skip_if_exists=False)
    while True:
        s0 = optuna.load_study(study_name=STUDY, storage=st)
        trials = s0.get_trials(deepcopy=False)
        done = [t for t in trials if t.state in finished]
        if len(done) >= total:
            break
        check_deadline(f"before ask / resume (finished trials {len(done)})")
        bad = [t.number for t in trials if t.state not in finished + (TrialState.RUNNING, TrialState.WAITING)]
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
            ph = phase_of(k, n_start, n_random)
            if ph == "tpe" and len(done) != k:
                raise RuntimeError(f"TPE trial {k} before all {k} earlier trials are finished")
            if ph != "v5_start" and wait:
                raise RuntimeError("WAITING trial outside the start phase")
            s = optuna.load_study(study_name=STUDY, storage=st, sampler=make_sampler(k, n_start, n_random))
            ot = s.ask()
            if ot.number != k:
                raise RuntimeError(f"asked trial {ot.number}, expected {k}")
            flat = suggest(ot)
            number = ot.number
            if ph == "v5_start" and flat != starts[number]:
                raise RuntimeError(f"start trial {number}: suggested parameters differ from the enqueued ones")
        ph = phase_of(number, n_start, n_random)
        log(f"trial {number} ({ph}) {describe(flat)}")
        t0 = time.perf_counter()
        res = runner(flat)
        ts = finish_trial(s, number, flat, res)
        rec = {"number": number, "phase": ph,
               "origin": (f"v5 trial {origins[number]}" if ph == "v5_start" and number < len(origins) else ph),
               "in_budget": ph != "v5_start", "extension": number >= TOTAL,
               "sampler": {"v5_start": "enqueue_trial (RandomSampler, all parameters fixed)",
                           "random": "RandomSampler", "tpe": "TPESampler(n_startup_trials=0)"}[ph],
               "sampler_seed": SEED0 + number, "training_seeds": list(SEEDS), "optuna_params": flat,
               "cfg_id": cfg_id(flat), "params": canon(flat), **ts, "first_stop": res["first_stop"],
               "decision": res["decision"], "seeds": {k: seed_record(v) for k, v in sorted(res["seeds"].items())},
               "wall_s": time.perf_counter() - t0, "t": now()}
        ledger_add(ledger, rec)
        v = "-" if ts["value"] is None else f"{ts['value']:.2f}"
        log(f"trial {number}: {ts['status']} value {v} first_stop {res['first_stop']} ({rec['wall_s']:.0f}s)")
    led = _j(ledger)
    if [t["number"] for t in led["trials"]] != list(range(total)):
        raise RuntimeError(f"ledger does not hold exactly trials 0-{total - 1}")
    return led["trials"]


def ranking(trials: list) -> list:
    """Admissible (COMPLETE) by value desc, ties -> earlier trial."""
    ok = [t for t in trials if t["status"] == COMPLETE]
    return sorted(ok, key=lambda t: (-t["value"], t["number"]))


def leader(trials: list, st: str | None = None) -> dict:
    r = ranking(trials)
    rb = [t for t in r if t["in_budget"]]
    out = {"winner": r[0]["number"] if r else None, "winner_in_budget": rb[0]["number"] if rb else None,
           "rule": "best objective 0.5 mean(9) + 0.5 mean(3 lowest) among COMPLETE trials (ties -> earlier); "
                   "no admissible trial -> no winner"}
    if st is not None:
        import optuna
        s = optuna.load_study(study_name=STUDY, storage=st)
        try:
            b = s.best_trial
            out["optuna_best_trial"], out["optuna_best_value"] = b.number, b.value
        except ValueError:
            out["optuna_best_trial"] = None
        by = {t["number"]: t for t in trials}
        w = out["winner"]
        ok = out["optuna_best_trial"] == w or (w is not None and out["optuna_best_trial"] is not None
                                               and by[out["optuna_best_trial"]]["value"] == by[w]["value"])
        out["optuna_agrees"] = bool(ok)
        if not ok:
            raise RuntimeError(f"Optuna best_trial {out['optuna_best_trial']} != winner {w}")
    return out


def storage(root: Path = OUT) -> str:
    root.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(root / 'optuna.db').as_posix()}"


def plan() -> dict:
    cur = {"config_sha256": sha_file(CFG), "features_sha256": _j(V1.FEAT_DIR / "meta.json")["sha256"],
           "target_t68_content_sha256": _j(M3.V1_RUN / "targets" / M4.HEAD / "manifest.json")["files"]["content_sha256"],
           "v5_ledger_sha256": sha_file(V5_RUN / "ledger.json"), "closed_score_sha256": sha_file(Path(CS.__file__))}
    pl_ = _j(OUT / "plan.json")
    if pl_ is None:
        pl_ = dict(cur, recipe=recipe(), start_params=start_params(),
                   code_sha256={p: sha_file(Path(__file__).parent / p) for p in ("mlp_oracle6.py", "mlp_oracle4.py",
                                                                                   "mlp_oracle3.py")},
                   budget={"start": N_START, "random": N_RANDOM, "tpe": N_TPE, "total": TOTAL, "seeds": list(SEEDS),
                           "months": [m[0] for m in MONTHS]},
                   objective=cfg()["objective"], t=now(), note="frozen before the first trial")
        _jw(pl_, OUT / "plan.json")
    elif {k: pl_[k] for k in cur} != cur:
        raise RuntimeError("plan inputs changed (config / features / targets / v5 ledger / closed_score)")
    return pl_


def flat_reference(ctx: Context) -> dict:
    f = OUT / "flat.json"
    r = _j(f)
    if r:
        return r
    r = {"t": now(), "rule": "FLAT on every decision row of each month", "months": {}}
    for name, _, _ in MONTHS:
        x = replay_month(ctx, name, np.zeros(ctx.months[name]["g"].L, np.int8), f"mlp6_flat_{name}")
        r["months"][name] = {"replay": x["replay"], "closed_score": x["closed_score"]}
    _jw(r, f)
    return r


def study(log=log) -> dict:
    plan()
    chk = _j(OUT / "checks" / "checks.json")
    if not (chk and chk.get("ok")):
        raise RuntimeError("run `check` first (launcher-path checks must pass)")
    ctx = Context()
    _jw({"t": now(), **ctx.counts()}, OUT / "data_counts.json")
    flat_reference(ctx)
    st = storage()
    trials = drive(st, lambda p: run_config(ctx, p, OUT / "runs", log=log), OUT / "ledger.json", start_params(),
                   log=log)
    w = leader(trials, st)
    if w["winner"] is not None:
        t = [x for x in trials if x["number"] == w["winner"]][0]
        w.update({"cfg_id": t["cfg_id"], "params": t["params"], "value": t["value"],
                  "dirs": {s: str(OUT / "runs" / t["cfg_id"] / f"s{s}") for s in t["seeds"]}})
    w.update({"t": now(), "scaler": str(ctx.scaler_file), "optuna_db": str(OUT / "optuna.db"), "study": STUDY})
    _jw(w, OUT / "winner.json")
    log(f"winner: {w['winner']}")
    return w


EXT_HOURS = 12.0
EXT_TPE = 10 ** 6                       # no trial count: the extension is limited only by its deadline


def extend(hours: float = EXT_HOURS, root: Path = OUT, log=log) -> dict:
    """Continue rl_mlp_oracle_v6 with TPE after its 103 trials (same database, ledger, space, sampler seeding
    37 + number, scoring and close rule) until a deadline fixed once in root/extension.json (start + hours).
    The deadline is checked before every ask / resume, before every training batch, before every July validation,
    before every training and every monthly replay. At the deadline the stored trainings / replays stay, the trial
    in progress stays RUNNING (resumed by the next call) and nothing partial is told to Optuna."""
    global DEADLINE
    plan()
    chk = _j(OUT / "checks" / "checks.json")
    if not (chk and chk.get("ok")):
        raise RuntimeError("launcher checks missing")
    st = storage(root)
    import optuna
    s = optuna.load_study(study_name=STUDY, storage=st)
    fin = [t for t in s.get_trials(deepcopy=False) if t.state.name in ("COMPLETE", "PRUNED", "FAIL")]
    ef = root / "extension.json"
    ext = _j(ef)
    if ext is None:
        if len(fin) < TOTAL:
            raise RuntimeError(f"the original {TOTAL} trials are not finished ({len(fin)})")
        t0 = time.time()
        ext = {"study": STUDY, "storage": st, "hours": float(hours), "start_unix": t0,
               "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
               "deadline_unix": t0 + 3600.0 * float(hours),
               "deadline_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0 + 3600.0 * float(hours))),
               "finished_before": len(fin), "first_new_trial": TOTAL, "sampler": "TPESampler(n_startup_trials=0, "
               "seed=37 + number), new per trial, all earlier trials finished", "sessions": []}
        _jw(ext, ef)
    DEADLINE = float(ext["deadline_unix"])
    sess = {"start_utc": now(), "finished_at_start": len(fin)}
    log(f"extension: deadline {ext['deadline_utc']} ({(DEADLINE - time.time()) / 3600:.2f} h left), "
        f"{len(fin)} finished trials")
    ctx = None
    stop = None
    try:
        check_deadline("session start")
        ctx = Context(root=root)
        trials = drive(st, lambda p: run_config(ctx, p, root / "runs", log=log), root / "ledger.json", start_params(),
                       n_tpe=EXT_TPE, log=log)
        stop = {"reason": "budget", "n": len(trials)}
    except DeadlineReached as e:
        stop = {"reason": "deadline", "where": str(e)}
        log(f"extension: deadline reached ({e})")
    finally:
        DEADLINE = None
    s = optuna.load_study(study_name=STUDY, storage=st)
    tr = s.get_trials(deepcopy=False)
    sess.update({"end_utc": now(), "stop": stop,
                 "states": {k: sum(t.state.name == k for t in tr) for k in ("COMPLETE", "PRUNED", "FAIL", "RUNNING")},
                 "running": [t.number for t in tr if t.state.name == "RUNNING"], "n_trials": len(tr)})
    ext = _j(ef)
    ext["sessions"].append(sess)
    _jw(ext, ef)
    log(f"extension session: {sess}")
    return ext


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.mlp_oracle6")
    ap.add_argument("cmd", choices=["counts", "check", "study", "report", "extend", "extcheck"])
    ap.add_argument("--hours", type=float, default=EXT_HOURS)
    a = ap.parse_args(argv)
    if a.cmd == "counts":
        print(json.dumps(Context().counts(), indent=1))
    elif a.cmd == "check":
        from trilevel_v1.featgen.campaign4 import high_qos
        from . import mlp_oracle6_check as K
        high_qos()
        K.run()
    elif a.cmd == "study":
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
        study()
    elif a.cmd == "extend":
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
        extend(a.hours)
    elif a.cmd == "extcheck":
        from trilevel_v1.featgen.campaign4 import high_qos
        from . import mlp_oracle6_check as K
        high_qos()
        K.extension_check()
    else:
        from . import mlp_oracle6_report as R
        R.write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
