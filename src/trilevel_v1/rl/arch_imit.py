"""Imitation stage of the architecture study (configs/rl_arch_study_v1.json).

    python -m trilevel_v1.rl.arch_imit stats                    # class frequencies / change counts / context lengths
    python -m trilevel_v1.rl.arch_imit pilot                    # timing, VRAM, masks on b_mlp + ps_h
    python -m trilevel_v1.rl.arch_imit freeze --steps N         # plan (24 specs, budget) before screening
    python -m trilevel_v1.rl.arch_imit screen [--worker k/n]    # 24 configurations on S1
    python -m trilevel_v1.rl.arch_imit check --names a,b,...    # retrain from scratch on S2
    python -m trilevel_v1.rl.arch_imit ownstate --names a,b     # own-position replay on S2 validation (diagnostic)

One model = shared encoder (arch_models) + one head per teacher: head_k(concat(e_k, s_k)) -> logits over the
post-decision side {FLAT, LONG, SHORT}; e_k = read(market(x), s_k) (= market(x) when the read ignores the state).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

from . import arch_models as AM
from . import arch_oracle as AO
from . import data as rldata

CFG = AO.CFG
STUDY = rldata.RL_ROOT / "runs" / "arch_study_v1"
IMIT = STUDY / "imitation"
REPORT = Path("reports/rl_arch_study_v1")
TEACHERS = ("t221", "t68")
DS = 2
TYPES = ("OPEN_LONG", "OPEN_SHORT", "CLOSE_LONG", "CLOSE_SHORT", "REV_LS", "REV_SL")
# (pre side class, post side class) of each change type; classes 0 FLAT, 1 LONG, 2 SHORT
TYPE_CELL = {"OPEN_LONG": (0, 1), "OPEN_SHORT": (0, 2), "CLOSE_LONG": (1, 0), "CLOSE_SHORT": (2, 0),
             "REV_LS": (1, 2), "REV_SL": (2, 1)}
GROUP_OF = {"OPEN_LONG": "entry", "OPEN_SHORT": "entry", "CLOSE_LONG": "exit", "CLOSE_SHORT": "exit",
            "REV_LS": "reversal", "REV_SL": "reversal"}
RARE_MIN = 10
TOL = 15
_J = AO._j
_JW = AO._jw


def rp() -> dict:
    return _J(CFG)["research_parameters"]


def splits() -> dict:
    return {k: v for k, v in rp()["splits"].items() if not k.startswith("_")}


def cls(side: np.ndarray) -> np.ndarray:
    s = np.asarray(side)
    return np.where(s > 0, 1, np.where(s < 0, 2, 0)).astype(np.int64)


# ------------------------------------------------------------------------------------------------- data
class Features:
    """Development rows of features2 only (holdout rows dropped on load), raw float64 + repaired flags."""

    def __init__(self):
        from . import features2 as F2
        fs = F2.FeatureSource()
        hold = AO.ns("2026-08-01T00:00:00Z")
        n = int(np.searchsorted(fs.minute, hold))
        self.n = n
        self.minute = fs.minute[:n].copy()
        self.X = fs.X[:n]
        self.synthetic = fs.synthetic[:n].astype(bool)
        self.names = fs.names
        self.F = fs.F
        self.meta = fs.meta
        del fs

    def row(self, s: str) -> int:
        r, rem = divmod(AO.ns(s) - int(self.minute[0]), AO.NS_MIN)
        if rem or not 0 <= r <= self.n:
            raise ValueError(s)
        return int(r)

    def window_ok(self, W: int) -> np.ndarray:
        """ok[t]: rows t - W + 1 .. t exist and none is a repaired minute."""
        c = np.r_[0, np.cumsum(self.synthetic)]
        t = np.arange(self.n)
        lo = t - W + 1
        ok = lo >= 0
        lo = np.maximum(lo, 0)
        return ok & (c[t + 1] - c[lo] == 0)

    def context_len(self) -> np.ndarray:
        """Minutes since the last repaired minute (inclusive of t), capped by the table start."""
        t = np.arange(self.n)
        last = np.maximum.accumulate(np.where(self.synthetic, t, -1))
        return t - last


def split_data(feat: Features, split: str, W: int) -> dict:
    """Rows and per-teacher labels / states of the fit, inner and valid parts of a split."""
    sp = splits()[split]
    dev0 = feat.row("2025-04-21T10:48:00Z")
    r_in, r_te, r_ve = feat.row(sp["inner"][0]), feat.row(sp["train"][1]), feat.row(sp["valid"][1])
    ok = feat.window_ok(W)
    out = {"split": split, "W": W, "rows_bounds": {"dev0": dev0, "inner": r_in, "train_end": r_te, "valid_end": r_ve}}
    parts = {"fit": (dev0, r_in, "train"), "inner": (r_in, r_te - 1, "train"), "valid": (r_te, r_ve - 1, "valid")}
    for pname, (a, b, src) in parts.items():
        rows = np.arange(a, b, dtype=np.int64)
        rows = rows[ok[rows]]
        rec = {"rows": rows}
        for t in TEACHERS:
            P = AO.load_part(t, split, src)
            off = rows - int(P["row"][0])
            if off.min() < 0 or off.max() >= len(P["row"]) or not np.array_equal(P["row"][off], rows):
                raise RuntimeError(f"{t} {split} {pname}: partition rows")
            pre, post = cls(P["side_before"][off]), cls(P["side_after"][off])
            ebps = np.where(P["side_before"][off] != 0, (P["entry_px_before"][off] / P["close"][off] - 1.0) * 100.0,
                            0.0)
            if not np.isfinite(ebps).all():
                raise RuntimeError("entry price missing in position")
            side = P["side_before"][off].astype(np.float32)
            rec[t] = {"pre": pre, "post": post, "state": np.stack([side, ebps.astype(np.float32)], 1)}
        out[pname] = rec
    return out


def change_counts(rec: dict, t: str) -> dict:
    pre, post = rec[t]["pre"], rec[t]["post"]
    c = {k: int(((pre == a) & (post == b)).sum()) for k, (a, b) in TYPE_CELL.items()}
    c["KEEP"] = int((pre == post).sum())
    c["pre_side_share"] = {nm: float((pre == i).mean()) for i, nm in enumerate(("FLAT", "LONG", "SHORT"))}
    return c


def class_weights(rec: dict, t: str) -> np.ndarray:
    pre, post = rec[t]["pre"], rec[t]["post"]
    w = np.ones((3, 3))
    for a in range(3):
        na = (pre == a).sum()
        for b in range(3):
            nab = ((pre == a) & (post == b)).sum()
            if nab > 0:
                w[a, b] = math.sqrt(na / (3.0 * nab))
    mean = w[pre, post].mean()
    return w / mean


# ------------------------------------------------------------------------------------------------ model
class ImitModel(nn.Module):
    def __init__(self, spec: dict, F: int):
        super().__init__()
        self.enc = AM.build(spec, F, DS)
        d = self.enc.out_dim
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(d + DS, 128), nn.Tanh(), nn.Linear(128, 3))
                                   for _ in TEACHERS)

    def forward(self, x, states):
        m = self.enc.market(x)
        out = []
        for k, s in enumerate(states):
            e = self.enc.read(m, s)
            out.append(self.heads[k](torch.cat([e, s], -1)))
        return out


class Gather:
    def __init__(self, X: torch.Tensor, W: int):
        self.X, self.W = X, W
        self.off = torch.arange(-W + 1, 1, device=X.device)

    def __call__(self, rows: torch.Tensor) -> torch.Tensor:
        return self.X[rows.view(-1, 1) + self.off]


def standardised(feat: Features, d: dict, device) -> tuple[torch.Tensor, dict]:
    from trilevel_v1.students.market_only import prep
    pp = prep.fit(feat.X, d["fit"]["rows"])
    X = torch.from_numpy(prep.apply(feat.X, pp)).to(device)
    return X, {"sha": prep.sha(pp), "n_rows": pp["n_rows"]}


def predict(model: ImitModel, g: Gather, rec: dict, device, bs: int = 2048) -> list[np.ndarray]:
    """Uncorrected logits [N, 3] per teacher on the rows of rec."""
    model.eval()
    rows = torch.from_numpy(rec["rows"]).to(device)
    st = [torch.from_numpy(rec[t]["state"]).to(device) for t in TEACHERS]
    outs = [[] for _ in TEACHERS]
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            lo = model(g(rows[i:i + bs]), [s[i:i + bs] for s in st])
            for k, l in enumerate(lo):
                outs[k].append(l.float().cpu())
    model.train()
    return [torch.cat(o).numpy().astype(np.float64) for o in outs]


def corrected_logp(logits: np.ndarray, pre: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = logits - np.log(w[pre])
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def logloss(logits, rec, t, w) -> float:
    lp = corrected_logp(logits, rec[t]["pre"], w)
    return float(-lp[np.arange(len(lp)), rec[t]["post"]].mean())


# ---------------------------------------------------------------------------------------------- metrics
def ap_score(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision as sklearn.metrics.average_precision_score: sum_n (R_n - R_{n-1}) P_n over the distinct
    score thresholds in decreasing order (tied scores form one threshold)."""
    y = np.asarray(y, bool)
    if not y.any():
        return float("nan")
    o = np.argsort(-np.asarray(s, np.float64), kind="stable")
    ss, yy = np.asarray(s, np.float64)[o], y[o]
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]       # end of each tie group
    tp = np.cumsum(yy)[last]
    fp = (last + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def match_events(rows: np.ndarray, pred_t: np.ndarray, true_t: np.ndarray) -> tuple[int, int, int]:
    """hits = true events with a prediction of the same type within +-TOL minutes; misses = the rest; false =
    predictions without a true event of the same type within +-TOL."""
    pt, tt = np.sort(rows[pred_t]), np.sort(rows[true_t])
    if len(tt) == 0:
        return 0, 0, int(len(pt))
    if len(pt) == 0:
        return 0, int(len(tt)), 0

    def near(a, b):
        i = np.searchsorted(b, a)
        d = np.full(len(a), np.inf)
        m = i < len(b)
        d[m] = np.abs(b[i[m]] - a[m])
        m = i > 0
        d[m] = np.minimum(d[m], np.abs(a[m] - b[i[m] - 1]))
        return d <= TOL
    hits = int(near(tt, pt).sum())
    false = int((~near(pt, tt)).sum())
    return hits, int(len(tt)) - hits, false


def metrics(logits: list[np.ndarray], rec: dict, weights: dict) -> dict:
    out = {}
    for k, t in enumerate(TEACHERS):
        lg, pre, post = logits[k], rec[t]["pre"], rec[t]["post"]
        w = weights[t]
        lp = corrected_logp(lg, pre, w)
        p = np.exp(lp)
        dec = lg.argmax(1)
        types = {}
        for ty, (a, b) in TYPE_CELL.items():
            el = pre == a
            y = (post[el] == b)
            n_ev = int(y.sum())
            hits, miss, false = match_events(rec["rows"][el], dec[el] == b, y)
            types[ty] = {"events": n_ev, "eligible": int(el.sum()), "base_rate": float(y.mean()) if el.any() else None,
                         "ap": ap_score(y, p[el, b]) if el.any() else None, "rare": n_ev < RARE_MIN,
                         "hits": hits, "misses": miss, "false_signals": false, "predicted": int((dec[el] == b).sum())}
        groups = {}
        for gname in ("entry", "exit", "reversal"):
            tys = [ty for ty in TYPES if GROUP_OF[ty] == gname]
            groups[gname] = {f: int(sum(types[ty][f] for ty in tys)) for f in ("events", "hits", "misses",
                                                                               "false_signals", "predicted")}
        ok = [types[ty]["ap"] for ty in TYPES if not types[ty]["rare"] and types[ty]["ap"] is not None]
        out[t] = {"logloss": float(-lp[np.arange(len(lp)), post].mean()), "mean_ap": float(np.mean(ok)) if ok else None,
                  "n_ranked_types": len(ok), "types": types, "groups": groups,
                  "keep_accuracy": float((dec[pre == post] == post[pre == post]).mean())}
    v = [out[t]["mean_ap"] for t in TEACHERS]
    out["score"] = float(np.mean(v)) if all(x is not None for x in v) else None
    out["logloss_mean"] = float(np.mean([out[t]["logloss"] for t in TEACHERS]))
    return out


# --------------------------------------------------------------------------------------------- training
def device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the imitation stage")
    return torch.device("cuda")


def setup_precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True


def train_one(spec: dict, d: dict, X: torch.Tensor, steps: int, seed: int, out: Path, log=print,
              batch: int = 512, n_evals: int = 8) -> dict:
    """Train from scratch; checkpoint chosen by the inner log loss (mean of both teachers) at every 1/n_evals of
    the budget. Saves best.pt (+ the record)."""
    dev = X.device
    setup_precision()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ImitModel(spec, X.shape[1]).to(dev)
    g = Gather(X, int(spec["window"]))
    weights = {t: class_weights(d["fit"], t) for t in TEACHERS}
    wt = [torch.tensor(weights[t], dtype=torch.float32, device=dev) for t in TEACHERS]
    fit = d["fit"]
    rows = torch.from_numpy(fit["rows"]).to(dev)
    pre = [torch.from_numpy(fit[t]["pre"]).to(dev) for t in TEACHERS]
    post = [torch.from_numpy(fit[t]["post"]).to(dev) for t in TEACHERS]
    st = [torch.from_numpy(fit[t]["state"]).to(dev) for t in TEACHERS]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    warm = max(1, int(0.02 * steps))

    def lr_at(i):
        if i < warm:
            return (i + 1) / warm
        q = (i - warm) / max(1, steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    N = len(rows)
    perm = torch.randperm(N, generator=gen, device=dev)
    pos = 0
    evals, best = [], None
    every = max(1, steps // n_evals)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_train = 0.0
    losses = []
    for i in range(steps):
        if pos + batch > N:
            perm = torch.randperm(N, generator=gen, device=dev)
            pos = 0
        idx = perm[pos:pos + batch]
        pos += batch
        logits = model(g(rows[idx]), [s[idx] for s in st])
        loss = 0.0
        for k in range(len(TEACHERS)):
            ce = Fn.cross_entropy(logits[k], post[k][idx], reduction="none")
            loss = loss + (wt[k][pre[k][idx], post[k][idx]] * ce).mean() / len(TEACHERS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if i % 50 == 0:
            losses.append(float(loss.detach()))
        if (i + 1) % every == 0 or i + 1 == steps:
            torch.cuda.synchronize()
            t_train += time.perf_counter() - t0
            lg = predict(model, g, d["inner"], dev)
            ll = float(np.mean([logloss(lg[k], d["inner"], t, weights[t]) for k, t in enumerate(TEACHERS)]))
            evals.append({"step": i + 1, "inner_logloss": ll, "train_loss_recent": float(np.mean(losses[-20:]))})
            log(json.dumps({"spec": spec.get("arch"), **evals[-1]}))
            if best is None or ll < best[0]:
                best = (ll, i + 1, copy.deepcopy(model.state_dict()))
            t0 = time.perf_counter()
    torch.cuda.synchronize()
    t_train += time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"spec": spec, "state": best[2], "step": best[1], "weights": {t: weights[t].tolist() for t in TEACHERS}},
               out / "best.pt")
    model.load_state_dict(best[2])
    return {"model": model, "weights": weights, "best_step": best[1], "best_inner_logloss": best[0], "evals": evals,
            "train_s": round(t_train, 1), "s_per_step": t_train / steps,
            "vram_peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "params_total": AM.n_params(model),
            "params_encoder": AM.n_params(model.enc)}


# ------------------------------------------------------------------------------------------------ stages
_CACHE: dict = {}


def prepared(split: str, W: int):
    key = (split, W)
    if key not in _CACHE:
        feat = _CACHE.get("feat") or Features()
        _CACHE["feat"] = feat
        d = split_data(feat, split, W)
        _CACHE[key] = d
    return _CACHE["feat"], _CACHE[key]


def table_on_device(split: str, d: dict):
    k = ("X", split)
    if _CACHE.get("Xkey") != k:
        _CACHE.pop("X", None)
        torch.cuda.empty_cache()
        X, sc = standardised(_CACHE["feat"], d, device())
        _CACHE.update(X=X, Xkey=k, scaler=sc)
    return _CACHE["X"], _CACHE["scaler"]


def stats() -> dict:
    feat = Features()
    W = int(rp()["window_minutes"])
    ctx = feat.context_len()
    out = {"schema": "rl-arch-imit-stats-1.0", "window": W, "parts": {}, "context": {}}
    for split in splits():
        d = split_data(feat, split, W)
        sp = {}
        for pname in ("fit", "inner", "valid"):
            rec = d[pname]
            sp[pname] = {"rows": int(len(rec["rows"])), **{t: change_counts(rec, t) for t in TEACHERS}}
        d_all = split_data(feat, split, 1)
        for pname in ("fit", "inner", "valid"):
            sp[pname]["rows_without_window_rule"] = int(len(d_all[pname]["rows"]))
            c = ctx[d_all[pname]["rows"]]
            sp[pname]["context_minutes_quantiles"] = {str(q): float(np.percentile(c, q)) for q in (0.1, 1, 5, 50)}
            sp[pname]["share_context_ge"] = {str(w): float((c >= w).mean()) for w in (16, 32, 64, 128, 256, 512)}
        sp["class_weights_fit"] = {t: class_weights(d["fit"], t).tolist() for t in TEACHERS}
        out["parts"][split] = sp
    dev0 = feat.row("2025-04-21T10:48:00Z")
    c = ctx[dev0:]
    syn = feat.synthetic
    dd = np.diff(np.r_[0, syn.astype(int), 0])
    runs = np.flatnonzero(dd == -1) - np.flatnonzero(dd == 1)
    out["context"] = {"repaired_minutes": int(syn.sum()), "repaired_runs": int(len(runs)),
                      "repaired_run_max": int(runs.max()), "minutes_since_gap_quantiles_dev":
                      {str(q): float(np.percentile(c, q)) for q in (0.1, 1, 5, 25, 50)},
                      "share_minutes_with_full_context": {str(w): float((c >= w).mean()) for w in (16, 32, 64, 128, 256,
                                                                                                    512, 1024)},
                      "non_finite_raw": "RP *_center_dist columns are undefined when no level exists (2 470 dev rows "
                                        "after warm-up); imputed by the fit-row median like the PPO scaler; not a gap"}
    _JW(out, STUDY / "imitation_stats.json")
    _JW(out, REPORT / "imitation_stats.json")
    return out


def specs() -> list[dict]:
    p = STUDY / "imitation_plan.json"
    if p.exists():
        return _J(p)["specs"]
    feat = Features()
    return AM.matched_specs(feat.F, DS)


def run_name(name: str, split: str, seed: int) -> Path:
    return IMIT / split / f"{name}_s{seed}"


def run_config(s: dict, split: str, steps: int, seed: int, log=print, force: bool = False) -> dict:
    d0 = run_name(s["name"], split, seed)
    rf = d0 / "result.json"
    if rf.exists() and not force:
        return _J(rf)
    W = int(s["spec"]["window"])
    feat, d = prepared(split, max(W, int(rp()["window_minutes"])))   # one common minute set (64-minute rule)
    X, sc = table_on_device(split, d)
    t0 = time.perf_counter()
    r = train_one(s["spec"], d, X, steps, seed, d0, log=log)
    g = Gather(X, W)
    te = time.perf_counter()
    lg_val = predict(r["model"], g, d["valid"], X.device)
    lg_in = predict(r["model"], g, d["inner"], X.device)
    eval_s = time.perf_counter() - te
    res = {"name": s["name"], "family": s["family"], "role": s["role"], "spec": s["spec"], "split": split,
           "seed": seed, "steps": steps, "scaler": sc, "rows": {p: int(len(d[p]["rows"])) for p in ("fit", "inner",
                                                                                                 "valid")},
           "best_step": r["best_step"], "best_inner_logloss": r["best_inner_logloss"], "evals": r["evals"],
           "valid": metrics(lg_val, d["valid"], r["weights"]), "inner": metrics(lg_in, d["inner"], r["weights"]),
           "cost": {"train_s": r["train_s"], "s_per_step": r["s_per_step"], "eval_s": round(eval_s, 1),
                    "wall_s": round(time.perf_counter() - t0, 1), "vram_peak_gb": r["vram_peak_gb"],
                    "params_total": r["params_total"], "params_encoder": r["params_encoder"]},
           "checkpoint": str((d0 / "best.pt").relative_to(rldata.WT_ROOT)).replace("\\", "/"),
           "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    np.savez_compressed(d0 / "valid_logits.npz", **{t: lg_val[k].astype(np.float32) for k, t in enumerate(TEACHERS)},
                        rows=d["valid"]["rows"])
    _JW(res, rf)
    log(json.dumps({"done": s["name"], "split": split, "score": res["valid"]["score"],
                    "logloss": res["valid"]["logloss_mean"], "train_s": r["train_s"]}))
    del r
    torch.cuda.empty_cache()
    return res


def pilot(steps: int = 400, log=print) -> dict:
    S = {s["name"]: s for s in AM.matched_specs(Features().F, DS)}
    out = {}
    for nm in ("b_mlp", "ps_h", "gt_h"):
        s = S[nm]
        feat, d = prepared("S1", int(rp()["window_minutes"]))
        X, sc = table_on_device("S1", d)
        t0 = time.perf_counter()
        r = train_one(s["spec"], d, X, steps, 37, STUDY / "pilot" / nm, log=log, n_evals=2)
        out[nm] = {"s_per_step": r["s_per_step"], "vram_peak_gb": r["vram_peak_gb"], "evals": r["evals"],
                   "wall_s": round(time.perf_counter() - t0, 1), "params_total": r["params_total"]}
        log(json.dumps({nm: out[nm]}))
    fit = prepared("S1", 64)[1]["fit"]
    out["fit_rows"] = int(len(fit["rows"]))
    out["mask_checks"] = {
        "window_has_no_repaired_minute": bool(_CACHE["feat"].window_ok(64)[fit["rows"]].all()),
        "rows_strictly_increasing": bool(np.all(np.diff(fit["rows"]) > 0)),
        "fit_before_inner": bool(fit["rows"].max() < prepared("S1", 64)[1]["inner"]["rows"].min()),
        "inner_before_valid": bool(prepared("S1", 64)[1]["inner"]["rows"].max()
                                   < prepared("S1", 64)[1]["valid"]["rows"].min())}
    _JW(out, STUDY / "pilot.json")
    return out


def freeze(steps: int) -> dict:
    feat = Features()
    S = AM.matched_specs(feat.F, DS)
    p = {"schema": "rl-arch-imit-plan-1.0", "config_sha256": hashlib.sha256(CFG.read_bytes()).hexdigest(),
         "features_sha256": feat.meta["sha256"], "steps": int(steps), "batch": 512, "seed": int(rp()["seed"]),
         "specs": S, "pilot": _J(STUDY / "pilot.json"), "stats": "imitation_stats.json",
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    dst = STUDY / "imitation_plan.json"
    if dst.exists():
        old = _J(dst)
        if old["specs"] != p["specs"] or old["steps"] != p["steps"]:
            raise RuntimeError("imitation_plan.json exists with different content")
        return old
    _JW(p, dst)
    _JW(p, REPORT / "imitation_plan.json")
    return p


def _split_items(items, worker):
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    return [x for i, x in enumerate(items) if i % n == k]


def screen(worker=None, log=print) -> None:
    plan = _J(STUDY / "imitation_plan.json")
    for s in _split_items(plan["specs"], worker):
        run_config(s, "S1", plan["steps"], plan["seed"], log=log)


def check(names: list[str], worker=None, log=print) -> None:
    plan = _J(STUDY / "imitation_plan.json")
    by = {s["name"]: s for s in plan["specs"]}
    for nm in _split_items(names, worker):
        run_config(by[nm], "S2", plan["steps"], plan["seed"], log=log)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "pilot", "freeze", "screen", "check", "ownstate"])
    ap.add_argument("--steps", type=int)
    ap.add_argument("--worker")
    ap.add_argument("--names")
    a = ap.parse_args(argv)
    if a.cmd == "stats":
        print(json.dumps(stats(), indent=1)[:6000])
    elif a.cmd == "pilot":
        pilot()
    elif a.cmd == "freeze":
        freeze(a.steps)
    elif a.cmd == "screen":
        screen(a.worker)
    elif a.cmd == "check":
        check(a.names.split(","), a.worker)
    elif a.cmd == "ownstate":
        from . import arch_ownstate as OS
        OS.run(a.names.split(","))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
