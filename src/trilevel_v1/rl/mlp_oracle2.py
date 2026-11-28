"""Re-test of the trial-39 MLP for t221 / t68 (configs/rl_mlp_oracle_v2.json).

    python -m trilevel_v1.rl.mlp_oracle2 counts       # eligible rows, exclusions, groups per block
    python -m trilevel_v1.rl.mlp_oracle2 screen       # April recipe screening (+ clipped repeats by the rule)
    python -m trilevel_v1.rl.mlp_oracle2 select       # common recipe + length, frozen before May-July
    python -m trilevel_v1.rl.mlp_oracle2 compare      # separate t221 / t68 and shared 2-head MLP on May / June / July
    python -m trilevel_v1.rl.mlp_oracle2 calibrate    # June-fitted temperature / mixture of the June-block models on July

Every candle of the repaired OHLCV is an ordinary candle: the only row exclusions are the missing label support before
row 43200 and the missing label beyond the development. Targets are the verified full-development targets of v1
(read only from its run directory). The 50/50 loss is applied in training through per-row weights N / (2 n).
"""
from __future__ import annotations

import argparse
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

CFG = Path("configs/rl_mlp_oracle_v2.json")
OUT = rldata.RL_ROOT / "runs" / "mlp_oracle_v2"
V1_RUN = Path(os.environ.get("TRILEVEL_MLP_V1_RUN", rldata.WT_ROOT.parent / "TrilevelOptTrader-mlp" / "data" / "rl"
                             / "runs" / "mlp_oracle_v1"))
TEACHERS = V1.TEACHERS
WARM = V1.WARM
NEAR = V1.NEAR
SEED = 37
FRACS = (0.25, 0.5, 1.0, 2.0)
BATCHES = (256, 1024)
LR_LOW = 1e-4
SCHEDULES = ("constant", "warmup")
WARM_SHARE = 0.05
SPIKE_X = 10.0
P99_MIN = 100
EVAL_BATCH = 4096
COMPARE_MONTHS = ("2026-05", "2026-06", "2026-07")
VARIANTS = ("sep_t221", "sep_t68", "shared")

_j, _jw, _pw, sha_file, now, log, ns = V1._j, V1._jw, V1._pw, V1.sha_file, V1.now, V1.log, V1.ns


def cfg() -> dict:
    return _j(CFG)


def trial39() -> dict:
    led = _j(V1_RUN / "ledger.json")
    t = [x for x in led["trials"] if x["number"] == 39][0]
    p = V1.canon(t["params"])
    if V1.cfg_id(p) != t["cfg_id"] or t["cfg_id"] != "85869bd744124177":
        raise RuntimeError("trial 39 parameters differ from the ledger id")
    if (p["n_layers"], p["width"], p["history"], [p[f"act_{i}"] for i in range(3)]) != \
            (3, 26, 10, ["relu", "silu", "relu"]):
        raise RuntimeError("trial 39 is not the 3 x 26 ReLU/SiLU/ReLU H10 MLP")
    return p


# ================================================================================================= data
class Data:
    """Development feature table, eligible rows (support + label only), v1 targets, change windows, blocks."""

    def __init__(self):
        t0 = time.perf_counter()
        from trilevel_v1.students import teacher as STT
        from trilevel_v1.students.market_only.labels import reference_side
        self.grid = V1.dev_grid()
        g = self.grid
        n = g.n
        meta = _j(V1.FEAT_DIR / "meta.json")
        if meta["n_columns"] != 354 or meta["schema"] != "rl-features-2.0" or meta["dev_rows"] != n:
            raise RuntimeError("features2 meta differs from the reference table")
        self.feature_meta = {"path": str(V1.FEAT_DIR), "sha256": meta["sha256"], "x_sha256": meta["x_sha256"],
                             "n_columns": meta["n_columns"], "data_version": meta["data_version"]}
        self.names = list(meta["columns"])
        with np.load(V1.FEAT_DIR / "features.npz") as z:
            minute = z["minute_start_ns"][:n]
            self.synthetic = z["synthetic"][:n].astype(bool)          # diagnostics only, never a row filter
            self.X = np.ascontiguousarray(z["X"][:n])
        if not np.array_equal(minute, g.t_ns):
            raise RuntimeError("feature minutes != Oracle grid minutes")
        self.X[np.isinf(self.X)] = np.nan
        t = np.arange(n)
        self.elig = (t >= WARM) & (t <= n - 2)
        if WARM < V1.H_MAX:
            raise RuntimeError("history rows before row 0")
        self.q, self.side, self.near, self.trades, self.ref_side, self.tman = {}, {}, {}, {}, {}, {}
        for name in TEACHERS:
            d = V1_RUN / "targets" / name
            man = _j(d / "manifest.json")
            for k in ("targets", "path_trades"):
                if sha_file(d / f"{k}.parquet") != man["files"][f"{k}_sha256"]:
                    raise RuntimeError(f"{name}: {k} differs from its v1 manifest")
            if not (man["checks"]["range_full_development"] and man["checks"]["export_complete"]
                    and man["checks"]["path_resolved_identical"]):
                raise RuntimeError(f"{name}: v1 target checks not satisfied")
            tg = pl.read_parquet(d / "targets.parquet")
            self.q[name] = tg.select("q_flat", "q_long", "q_short").to_numpy().astype(np.float32)
            side = np.r_[tg["side_before"].to_numpy(), tg["side_after"].to_numpy()[-1:]].astype(np.int8)
            self.side[name] = side
            self.near[name] = change_windows(side, n)
            self.trades[name] = STT._trades_of(pl.read_parquet(d / "path_trades.parquet"))
            self.ref_side[name] = reference_side(g.g, self.trades[name])
            if not np.array_equal(self.ref_side[name][:n], side):
                raise RuntimeError(f"{name}: path side != target side")
            self.tman[name] = man
        self.blocks = {}
        rows = np.arange(n)
        for b, (a, e) in cfg()["technical"]["blocks"].items():
            ms, me = g.row(ns(a)), g.row(ns(e))
            tr = np.flatnonzero(self.elig & (rows + 1 < ms))
            va = np.flatnonzero(self.elig & (rows + 1 >= ms) & (rows + 1 < me))
            self.blocks[b] = {"ms": ms, "me": me, "train": tr, "valid": va, "utc": [a, e]}
        self._sub = {}
        self.seconds = time.perf_counter() - t0

    def weights(self, block: str, name: str) -> np.ndarray:
        """Per-row weight over the whole training set of the block and teacher: N / (2 n_group)."""
        return group_weights(self.near[name][self.blocks[block]["train"]])

    def prior(self, block: str, name: str) -> np.ndarray:
        """Constant distribution minimising the 50/50 CE on the block's training rows: 0.5 mean_near q + 0.5 mean_far q."""
        tr = self.blocks[block]["train"]
        q = self.q[name][tr].astype(np.float64)
        nr = self.near[name][tr]
        return 0.5 * q[nr].mean(0) + 0.5 * q[~nr].mean(0)

    def sub(self, block: str):
        if block not in self._sub:
            b = self.blocks[block]
            self._sub[block] = self.grid.sub(b["ms"], b["me"])
        return self._sub[block]

    def counts(self) -> dict:
        n = self.grid.n
        t = np.arange(n)
        syn_in_hist = np.zeros(n, bool)
        cs = np.r_[0, np.cumsum(self.synthetic.astype(np.int64))]
        lo = np.maximum(t - V1.H_MAX + 1, 0)
        syn_in_hist = (cs[t + 1] - cs[lo]) > 0
        out = {"dev_rows": n, "eligible_rows": int(self.elig.sum()),
               "excluded": {"no_label_support_rows_0_43199": WARM, "no_label_beyond_development_row_715031": 1},
               "v1_rule_rows_now_kept": int((self.elig & syn_in_hist).sum()),
               "synthetic_minutes_dev": int(self.synthetic.sum()),
               "synthetic_minutes_in_eligible_rows": int((self.elig & self.synthetic).sum()),
               "nonfinite_feature_cells_eligible": int((~np.isfinite(self.X[self.elig])).sum()),
               "nonfinite_feature_cells_at_synthetic_eligible_rows":
                   int((~np.isfinite(self.X[self.elig & self.synthetic])).sum()),
               "blocks": {}}
        for b, m in self.blocks.items():
            rec = {"utc": m["utc"], "train_rows": int(len(m["train"])), "valid_rows": int(len(m["valid"])),
                   "train_rows_range": [int(m["train"][0]), int(m["train"][-1])],
                   "valid_rows_range": [int(m["valid"][0]), int(m["valid"][-1])], "teachers": {}}
            for name in TEACHERS:
                ntr = self.near[name][m["train"]]
                nva = self.near[name][m["valid"]]
                rec["teachers"][name] = {"train_near": int(ntr.sum()), "train_far": int((~ntr).sum()),
                                         "valid_near": int(nva.sum()), "valid_far": int((~nva).sum()),
                                         "prior": self.prior(b, name).tolist()}
            out["blocks"][b] = rec
        return out


def group_weights(near: np.ndarray) -> np.ndarray:
    """Row weight N / (2 n_group) over a whole training set: mean(w * ce) = 0.5 mean_near ce + 0.5 mean_far ce."""
    near = np.asarray(near, bool)
    N, n1 = len(near), int(near.sum())
    n0 = N - n1
    if n1 == 0 or n0 == 0:
        raise RuntimeError("a change group is missing in the training set")
    return np.where(near, N / (2.0 * n1), N / (2.0 * n0)).astype(np.float32)


class Buffers:
    """Per block: standardised float32 feature rows [0, end) on the device (block scaler) + q of both teachers."""

    def __init__(self, data: "Data", device: str = "cuda"):
        import torch
        self.d, self.dev, self.torch = data, device, torch
        self.q = {nm: torch.from_numpy(data.q[nm]).to(device) for nm in TEACHERS}
        self.blocks = {}

    def block(self, key: str, train_rows: np.ndarray, end: int):
        if key not in self.blocks:
            from trilevel_v1.students.market_only import prep
            pp = prep.fit(self.d.X, train_rows)
            pp["sha"] = prep.sha(pp)
            Z = self.torch.from_numpy(prep.apply(self.d.X[:end], pp)).to(self.dev)
            _jw(prep.to_json(pp, self.d.names), OUT / "scalers" / f"{key}.json")
            self.blocks[key] = {"Z": Z, "pp": pp, "scaler_sha": pp["sha"], "end": end}
        return self.blocks[key]


def change_windows(side: np.ndarray, n: int) -> np.ndarray:
    """Decision row t -> True when its label minute t + 1 lies within +-NEAR of a change minute of the hard path
    (position at the open of minute m differs from minute m - 1); union of overlapping windows."""
    ch = np.flatnonzero(side[1:] != side[:-1]) + 1
    cover = np.zeros(n, bool)
    for m in ch:
        cover[max(m - NEAR, 0):min(m + NEAR + 1, n)] = True
    return cover[1:n]


def score_5050(ce: np.ndarray, near: np.ndarray) -> dict:
    nn_, nf = int(near.sum()), int((~near).sum())
    cn = float(ce[near].mean()) if nn_ else None
    cf = float(ce[~near].mean()) if nf else None
    return {"n_near": nn_, "n_far": nf, "ce_near": cn, "ce_far": cf,
            "score": 0.5 * (cn + cf) if (cn is not None and cf is not None) else None,
            "ce_all": float(ce.mean()), "status": "OK" if (nn_ and nf) else "GROUP_MISSING"}


def ce_np(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return -(q.astype(np.float64) * np.log(np.clip(p.astype(np.float64), 1e-300, None))).sum(1)


# ================================================================================================ model / training
def build_model(F: int, p: dict, heads: tuple):
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            layers, d = [], F * int(p["history"])
            for i in range(int(p["n_layers"])):
                act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[p[f"act_{i}"]]
                layers += [nn.Linear(d, int(p["width"])), act(), nn.Dropout(float(p["dropout"]))]
                d = int(p["width"])
            self.body = nn.Sequential(*layers)
            self.heads = nn.ModuleDict({h: nn.Linear(d, 3) for h in heads})
            self.head_names = tuple(heads)

        def forward(self, x):
            h = self.body(x)
            return [self.heads[k](h) for k in self.head_names]

    return MLP()


def recipe_id(r: dict) -> str:
    c = "noclip" if r.get("clip") is None else f"clip{r['clip']:.6g}"
    return f"b{r['batch']}_lr{r['lr']:.6g}_{r['schedule']}_{c}"


class Run:
    """One model (one or two heads) of one block, trained by a recipe; evaluated at fixed update counts."""

    def __init__(self, data: Data, bufs, p: dict, heads: tuple, block: str, recipe: dict, seed: int = SEED):
        torch = V1.setup_torch()
        self.torch, self.data, self.p, self.heads, self.block, self.r, self.seed = torch, data, p, heads, block, \
            recipe, seed
        self.dev = "cuda"
        b = data.blocks[block]
        self.blk = bufs.block(block, b["train"], b["me"])
        self.Z = self.blk["Z"]
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.model = build_model(self.Z.shape[1], p, heads).to(self.dev)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=recipe["lr"], weight_decay=p["weight_decay"],
                                     betas=(0.9, 0.999), eps=1e-8)
        self.rows_np = b["train"]
        self.rows = torch.from_numpy(self.rows_np.astype(np.int64)).to(self.dev)
        self.N = len(self.rows_np)
        self.B = int(recipe["batch"])
        self.spe = math.ceil(self.N / self.B)
        self.warm = math.ceil(WARM_SHARE * self.spe) if recipe["schedule"] == "warmup" else 0
        # weights indexed by the position in the training set; q by global row
        self.w = {h: torch.from_numpy(data.weights(block, h)).to(self.dev) for h in heads}
        self.q = {h: bufs.q[h] for h in heads}
        self.off = torch.arange(-int(p["history"]) + 1, 1, device=self.dev, dtype=torch.int64)
        self.step = 0
        self.norms, self.clipped = [], []
        self.n_params = int(sum(x.numel() for x in self.model.parameters()))
        self.train_s = 0.0
        self.aborted = None

    def lr(self, k: int) -> float:
        lr = self.r["lr"]
        return lr * (k + 1) / self.warm if k < self.warm else lr

    def train_to(self, target_steps: int) -> bool:
        """Advance to `target_steps` updates. Returns False when a non-finite loss / gradient aborted the run (the
        update of that step is not applied)."""
        torch = self.torch
        params = [x for x in self.model.parameters()]
        self.model.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while self.step < target_steps:
            e, k = divmod(self.step, self.spe)
            if k == 0 or not hasattr(self, "_perm") or self._perm_epoch != e + 1:
                self._perm = torch.from_numpy(np.random.default_rng([self.seed, e + 1]).permutation(self.N)).to(self.dev)
                self._perm_epoch = e + 1
            pos = self._perm[k * self.B:(k + 1) * self.B]
            idx = self.rows[pos]
            outs = self.model(V1.gather(self.Z, idx, self.off))
            losses = [(self.w[h][pos] * V1.soft_ce(o, self.q[h][idx])).mean() for h, o in zip(self.heads, outs)]
            loss = losses[0] if len(losses) == 1 else 0.5 * (losses[0] + losses[1])
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x.grad) for x in params
                                                       if x.grad is not None]))
            lv, gv = float(loss.item()), float(gn.item())
            if not (math.isfinite(lv) and math.isfinite(gv)):
                self.aborted = {"step": self.step, "loss": lv, "grad_norm": gv}
                self.train_s += time.perf_counter() - t0
                return False
            self.norms.append(gv)
            clip = self.r.get("clip")
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(params, clip)
                self.clipped.append(gv > clip)
            for gr in self.opt.param_groups:
                gr["lr"] = self.lr(self.step)
            self.opt.step()
            self.step += 1
        torch.cuda.synchronize()
        self.train_s += time.perf_counter() - t0
        return True

    def probs(self, rows: np.ndarray, Z=None) -> dict:
        torch = self.torch
        Z = self.Z if Z is None else Z
        self.model.eval()
        r = torch.from_numpy(np.asarray(rows, np.int64)).to(self.dev)
        lg = {h: [] for h in self.heads}
        with torch.no_grad():
            for i in range(0, len(r), EVAL_BATCH):
                outs = self.model(V1.gather(Z, r[i:i + EVAL_BATCH], self.off))
                for h, o in zip(self.heads, outs):
                    lg[h].append(o.double().cpu())
        return {h: torch.cat(lg[h]).numpy() for h in self.heads}

    def evaluate(self) -> dict:
        va = self.data.blocks[self.block]["valid"]
        lg = self.probs(va)
        out = {}
        for h in self.heads:
            ce = -(self.data.q[h][va].astype(np.float64) * log_softmax(lg[h])).sum(1)
            out[h] = score_5050(ce, self.data.near[h][va])
        return out

    def save(self, path: Path) -> str:
        torch = self.torch
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"params": self.p, "heads": list(self.heads), "recipe": self.r, "seed": self.seed,
                    "block": self.block, "step": self.step, "spe": self.spe, "N": self.N,
                    "scaler_sha": self.blk["scaler_sha"],
                    "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()}}, tmp)
        os.replace(tmp, path)
        return sha_file(path)


def log_softmax(lg: np.ndarray) -> np.ndarray:
    m = lg.max(1, keepdims=True)
    return lg - m - np.log(np.exp(lg - m).sum(1, keepdims=True))


def softmax(lg: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(lg))


def norm_stats(x) -> dict:
    a = np.asarray(x, np.float64)
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max()), "min": float(a.min())}


def run_train(data, bufs, p, heads, block, recipe, d: Path, fracs) -> dict:
    """Train one model through the checkpoints `fracs` (epochs); evaluate + save weights at each."""
    res = _j(d / "result.json")
    if res and res.get("complete"):
        return res
    torch = V1.setup_torch()
    torch.cuda.reset_peak_memory_stats()
    run = Run(data, bufs, p, heads, block, recipe)
    cps, prev = [], 0
    ok = True
    for f in fracs:
        target = int(round(f * run.spe))
        ok = run.train_to(target)
        seg = run.norms[prev:]
        segc = run.clipped[prev:] if recipe.get("clip") is not None else []
        prev = len(run.norms)
        if not ok:
            break
        t1 = time.perf_counter()
        ev = run.evaluate()
        wsha = run.save(d / f"ckpt_e{f:g}.pt")
        cps.append({"epochs": f, "updates": run.step, "train_s": run.train_s, "eval_s": time.perf_counter() - t1,
                    "valid": ev, "score": float(np.mean([ev[h]["score"] for h in heads])),
                    "grad_norm_segment": norm_stats(seg),
                    "clipped_steps_segment": int(np.sum(segc)) if segc else 0,
                    "weights": str(d / f"ckpt_e{f:g}.pt"), "weights_sha256": wsha})
        log(f"  {block} {'+'.join(heads)} {recipe_id(recipe)} e{f:g} ({run.step} upd): "
            + " ".join(f"{h} {ev[h]['score']:.4f} (near {ev[h]['ce_near']:.4f} far {ev[h]['ce_far']:.4f})"
                       for h in heads) + f" [{run.train_s:.1f}s]")
    norms = np.asarray(run.norms, np.float64)
    med = float(np.median(norms)) if len(norms) else None
    spikes = int((norms > SPIKE_X * med).sum()) if med is not None else 0
    res = {"block": block, "heads": list(heads), "recipe": recipe, "recipe_id": recipe_id(recipe), "seed": SEED,
           "params": p, "train_rows": run.N, "steps_per_epoch": run.spe, "warmup_steps": run.warm,
           "batch_weights": {h: {"near": float(data.weights(block, h)[data.near[h][data.blocks[block]['train']]][0]),
                                 "far": float(data.weights(block, h)[~data.near[h][data.blocks[block]['train']]][0])}
                             for h in heads},
           "scaler_sha": run.blk["scaler_sha"], "n_params": run.n_params, "checkpoints": cps,
           "aborted": run.aborted, "numerically_ok": ok and run.aborted is None,
           "grad_norm": {**norm_stats(norms), "spike_threshold": SPIKE_X * med if med is not None else None,
                         "spike_steps": spikes,
                         "spike_step_list": [int(i) for i in np.flatnonzero(norms > SPIKE_X * med)[:50]]
                         if med is not None else []},
           "clipped_steps": int(np.sum(run.clipped)) if recipe.get("clip") is not None else 0,
           "clipped_share": float(np.mean(run.clipped)) if run.clipped else 0.0,
           "train_s": run.train_s, "peak_vram_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
           "t": now(), "complete": True}
    cl = np.asarray(run.clipped, bool) if run.clipped else np.zeros(len(norms), bool)
    _pw(pl.DataFrame({"step": np.arange(len(norms), dtype=np.int32), "grad_norm": norms, "clipped": cl}),
        d / "grad_norms.parquet")
    _jw(res, d / "result.json")
    del run
    torch.cuda.empty_cache()
    return res


# ================================================================================================ plan
def plan() -> dict:
    cur = {"config_sha256": sha_file(CFG), "features_sha256": _j(V1.FEAT_DIR / "meta.json")["sha256"],
           "targets": {nm: _j(V1_RUN / "targets" / nm / "manifest.json")["files"]["content_sha256"] for nm in TEACHERS},
           "trial39": trial39()}
    pl_ = _j(OUT / "plan.json")
    if pl_ is None:
        pl_ = dict(cur, code_sha256=sha_file(Path(__file__)), t=now(), note="frozen before the first training")
        _jw(pl_, OUT / "plan.json")
    elif {k: pl_[k] for k in cur} != cur:
        raise RuntimeError("plan inputs changed (config / features / targets / trial 39)")
    return pl_


# ================================================================================================ 2. screening
def screen_recipes() -> list:
    lr39 = trial39()["lr"]
    out = []
    for b in BATCHES:
        for lr in (LR_LOW, lr39):
            for s in SCHEDULES:
                out.append({"batch": b, "lr": lr, "lr_label": "1e-4" if lr == LR_LOW else "trial39",
                            "schedule": s, "clip": None})
    return out


def screen(log=log) -> dict:
    plan()
    data = Data()
    bufs = Buffers(data)
    p = trial39()
    _jw({"t": now(), **data.counts(), "feature_meta": data.feature_meta}, OUT / "data_counts.json")
    rows = []
    for r in screen_recipes():
        base = {h: run_train(data, bufs, p, (h,), "2026-04", r, OUT / "screen" / recipe_id(r) / h, FRACS)
                for h in TEACHERS}
        trig = {h: {"aborted": base[h]["aborted"] is not None, "spike_steps": base[h]["grad_norm"]["spike_steps"]}
                for h in TEACHERS}
        need = any(t["aborted"] or t["spike_steps"] > 0 for t in trig.values())
        rows.append({"recipe": r, "recipe_id": recipe_id(r), "triggers": trig, "clip_repeat": need})
        if need:
            p99s, note = {}, []
            for h in TEACHERS:
                z = pl.read_parquet(OUT / "screen" / recipe_id(r) / h / "grad_norms.parquet")["grad_norm"].to_numpy()
                p99s[h] = float(np.percentile(z, 99)) if len(z) >= P99_MIN else None
            if all(v is None for v in p99s.values()):
                raise RuntimeError(f"{recipe_id(r)}: both records too short for a p99")
            for h, v in p99s.items():
                if v is None:
                    note.append(f"{h}: record shorter than {P99_MIN} finite norms; the p99 of the other run is used")
            thr = max(v for v in p99s.values() if v is not None)
            rc = dict(r, clip=thr)
            for h in TEACHERS:
                run_train(data, bufs, p, (h,), "2026-04", rc, OUT / "screen" / recipe_id(rc) / h, FRACS)
            rows.append({"recipe": rc, "recipe_id": recipe_id(rc), "clip_from": recipe_id(r), "p99": p99s,
                         "threshold": thr, "notes": note})
    _jw({"t": now(), "runs": rows}, OUT / "screen.json")
    return select(log)


def select(log=log) -> dict:
    """Common recipe + length by the mean April 50/50 score of both separate MLPs (written once)."""
    if _j(OUT / "selection.json"):
        return _j(OUT / "selection.json")
    scr = _j(OUT / "screen.json")
    cands, excluded = [], []
    for i, row in enumerate(scr["runs"]):
        res = {h: _j(OUT / "screen" / row["recipe_id"] / h / "result.json") for h in TEACHERS}
        if not all(res[h]["numerically_ok"] for h in TEACHERS):
            excluded.append({"recipe_id": row["recipe_id"], "reason": "aborted (non-finite)"})
            continue
        for j, f in enumerate(FRACS):
            cp = {h: [c for c in res[h]["checkpoints"] if c["epochs"] == f][0] for h in TEACHERS}
            sc = {h: cp[h]["valid"][h]["score"] for h in TEACHERS}
            cands.append({"order": [i, j], "recipe_id": row["recipe_id"], "recipe": row["recipe"], "epochs": f,
                          "value": float(np.mean(list(sc.values()))), "scores": sc,
                          "ce_near": {h: cp[h]["valid"][h]["ce_near"] for h in TEACHERS},
                          "ce_far": {h: cp[h]["valid"][h]["ce_far"] for h in TEACHERS},
                          "updates": {h: cp[h]["updates"] for h in TEACHERS},
                          "clipped_share": {h: res[h]["clipped_share"] for h in TEACHERS}})
    best = sorted(cands, key=lambda c: (c["value"], c["order"]))[0]
    sel = {"t": now(), "rule": "lowest mean April 50/50 score of the separate t221 / t68 MLPs; ties -> earlier "
                              "variant (config technical.selection_ties)",
           "recipe": best["recipe"], "recipe_id": best["recipe_id"], "epochs": best["epochs"], "value": best["value"],
           "scores": best["scores"], "n_candidates": len(cands), "excluded": excluded, "candidates": cands,
           "note": "recorded before any May-July training"}
    _jw(sel, OUT / "selection.json")
    sel["sha256"] = sha_file(OUT / "selection.json")
    log(f"selection: {best['recipe_id']} at {best['epochs']} epochs, April mean {best['value']:.5f}")
    return sel


# ================================================================================================ 3. comparison
def replay(data: Data, block: str, sides: np.ndarray, name: str, label: str) -> dict:
    from trilevel_v1.extopt import student as ST
    from trilevel_v1.students.market_only import evaluate as EV
    m = data.blocks[block]
    ms, me = m["ms"], m["me"]
    hz, g = data.sub(block)
    if g.equity0 != 10000.0:
        raise ValueError("replay equity0")
    rows = np.arange(g.L, dtype=np.int64)
    bg = ST.BlockGrids(data.grid, {"hz": hz, "g": g}, ms, me)
    res = EV.evaluate_prediction(bg, "valid", rows, sides, data.ref_side[name][ms:me], label)
    if not res["checks"]["ok"]:
        raise RuntimeError(f"replay checks failed {label}")
    ec = res["economics"]
    return {"J": res["metrics"]["J"], **{k: ec[k] for k in ("pnl_usdc", "equity_final", "fees", "funding",
                                                             "turnover_usdc", "openings", "closes_real", "reversals",
                                                             "trades", "exposure_share_minutes",
                                                             "max_drawdown_close")}}


def compare(log=log) -> dict:
    plan()
    sel = _j(OUT / "selection.json")
    if sel is None:
        raise RuntimeError("run `select` first: the recipe is chosen in April before May-July")
    data = Data()
    bufs = Buffers(data)
    p = trial39()
    rc, E = sel["recipe"], float(sel["epochs"])
    out = {"t": now(), "selection_sha256": sha_file(OUT / "selection.json"), "recipe": rc, "epochs": E, "cells": {}}
    for block in COMPARE_MONTHS:
        m = data.blocks[block]
        hz, g = data.sub(block)
        rows_dec = np.arange(g.L, dtype=np.int64) + m["ms"]
        cell = {}
        for var in VARIANTS:
            heads = TEACHERS if var == "shared" else (var.split("_")[1],)
            d = OUT / "compare" / var / block
            res = run_train(data, bufs, p, heads, block, rc, d, (E,))
            if not res["numerically_ok"]:
                raise RuntimeError(f"{var} {block}: non-finite training")
            pr = _j(d / "replay.json")
            if pr is None:
                torch = V1.setup_torch()
                run = Run(data, bufs, p, heads, block, rc)
                ck = torch.load(res["checkpoints"][-1]["weights"], map_location="cuda", weights_only=False)
                run.model.load_state_dict({k: v.to("cuda") for k, v in ck["model"].items()})
                lg = run.probs(rows_dec)
                pr = {}
                cols = {"decision_row": rows_dec}
                for h in heads:
                    pp = softmax(lg[h])
                    sides = V1.CLASS_SIDE[pp.argmax(1)]
                    for c, k in enumerate(("flat", "long", "short")):
                        cols[f"p_{h}_{k}"] = pp[:, c].astype(np.float32)
                    cols[f"side_{h}"] = sides
                    pr[h] = replay(data, block, sides, h, f"mlp2_{var}_{block}_{h}")
                _pw(pl.DataFrame(cols), d / "prediction.parquet")
                pr["prediction_sha256"] = sha_file(d / "prediction.parquet")
                _jw(pr, d / "replay.json")
                del run
            cp = res["checkpoints"][-1]
            cell[var] = {h: {**cp["valid"][h], "replay": pr[h]} for h in heads}
            cell[var]["_train"] = {"updates": cp["updates"], "train_s": res["train_s"],
                                   "weights": cp["weights"], "weights_sha256": cp["weights_sha256"],
                                   "clipped_share": res["clipped_share"], "grad_norm": res["grad_norm"]}
        # constant reference per teacher
        ref = {}
        va = m["valid"]
        for h in TEACHERS:
            c = data.prior(block, h)
            ce = ce_np(np.broadcast_to(c, (len(va), 3)), data.q[h][va])
            side = int(V1.CLASS_SIDE[int(np.argmax(c))])
            ref[h] = {"prior": c.tolist(), **score_5050(ce, data.near[h][va]),
                      "replay": replay(data, block, np.full(g.L, side, np.int8), h, f"mlp2_prior_{block}_{h}")}
        cell["prior"] = ref
        out["cells"][block] = cell
        log(f"{block}: " + " | ".join(
            f"{h} sep {cell['sep_' + h][h]['score']:.4f} shared {cell['shared'][h]['score']:.4f} "
            f"prior {ref[h]['score']:.4f}" for h in TEACHERS))
    summ = {}
    for h in TEACHERS:
        imp = {b: out["cells"][b]["prior"][h]["score"] - out["cells"][b][f"sep_{h}"][h]["score"] for b in COMPARE_MONTHS}
        d_sh = {b: out["cells"][b]["shared"][h]["score"] - out["cells"][b][f"sep_{h}"][h]["score"]
                for b in COMPARE_MONTHS}
        summ[h] = {"improvement_vs_prior": imp, "mean_improvement": float(np.mean(list(imp.values()))),
                   "shared_minus_separate": d_sh, "mean_shared_minus_separate": float(np.mean(list(d_sh.values())))}
    win = sorted(TEACHERS, key=lambda h: (-summ[h]["mean_improvement"], TEACHERS.index(h)))[0]
    out["summary"] = summ
    out["choice"] = {"oracle": win, "rule": "largest mean improvement of the separate MLP over its own constant "
                     "reference over May-July (prior score - model score)",
                     "both_lose_to_reference": all(summ[h]["mean_improvement"] < 0 for h in TEACHERS)}
    _jw(out, OUT / "compare.json")
    log(f"choice: {win}; mean improvements " + ", ".join(f"{h} {summ[h]['mean_improvement']:+.5f}" for h in TEACHERS))
    return out


# ================================================================================================ 4. calibration
def calibrate(log=log) -> dict:
    from scipy.optimize import minimize_scalar
    from trilevel_v1.students.market_only import prep
    torch = V1.setup_torch()
    plan()
    cmp_ = _j(OUT / "compare.json")
    if cmp_ is None:
        raise RuntimeError("run `compare` first")
    data = Data()
    bufs = Buffers(data)
    p = trial39()
    rc = cmp_["recipe"]
    jun, jul = data.blocks["2026-06"], data.blocks["2026-07"]
    blk = bufs.block("2026-06", jun["train"], jun["me"])
    Zx = torch.from_numpy(prep.apply(data.X[:jul["me"]], blk["pp"])).to("cuda")   # June-block scaler up to July end
    out = {"t": now(), "historical_checkpoint": "NOT_AVAILABLE: rl_mlp_oracle_v1 deleted the block checkpoints of "
           "trial 39 after each block (run_block unlinks ckpt/last.pt); only its June predictions on June remain, none "
           "on July -> the diagnosis uses the new frozen June-block models of the comparison",
           "models": {}}
    for var in VARIANTS:
        heads = TEACHERS if var == "shared" else (var.split("_")[1],)
        res = _j(OUT / "compare" / var / "2026-06" / "result.json")
        cp = res["checkpoints"][-1]
        if sha_file(cp["weights"]) != cp["weights_sha256"]:
            raise RuntimeError("frozen June weights changed")
        run = Run(data, bufs, p, heads, "2026-06", rc)
        ck = torch.load(cp["weights"], map_location="cuda", weights_only=False)
        run.model.load_state_dict({k: v.to("cuda") for k, v in ck["model"].items()})
        lg_j = run.probs(jun["valid"], Zx)
        lg_l = run.probs(jul["valid"], Zx)
        rec = {"model": f"{var} trained on label minutes before 2026-06-01 (comparison June block, {cp['epochs']} "
                        f"epochs, recipe {res['recipe_id']})", "weights": cp["weights"],
               "weights_sha256": cp["weights_sha256"], "heads": {}}
        for h in heads:
            qj, ql = data.q[h][jun["valid"]], data.q[h][jul["valid"]]
            nj, nl = data.near[h][jun["valid"]], data.near[h][jul["valid"]]
            c = data.prior("2026-06", h)
            c_jul = data.prior("2026-07", h)

            def sc(lg_, q, nr, T):
                return score_5050(-(q.astype(np.float64) * log_softmax(lg_ / T)).sum(1), nr)["score"]

            rt = minimize_scalar(lambda u: sc(lg_j[h], qj, nj, math.exp(u)), bounds=(-6, 6), method="bounded",
                                 options={"xatol": 1e-6})
            T = math.exp(rt.x)
            pj, pl_ = softmax(lg_j[h]), softmax(lg_l[h])

            def mix_sc(a, pp, q, nr):
                return score_5050(ce_np((1 - a) * pp + a * c[None, :], q), nr)["score"]

            ra = minimize_scalar(lambda a: mix_sc(a, pj, qj, nj), bounds=(0.0, 1.0), method="bounded",
                                 options={"xatol": 1e-6})
            a = float(ra.x)
            for edge in (0.0, 1.0):                                   # bounded search excludes the end points
                if mix_sc(edge, pj, qj, nj) < mix_sc(a, pj, qj, nj):
                    a = edge
            pT = softmax(lg_l[h] / T)
            rows = {
                "raw": score_5050(ce_np(pl_, ql), nl),
                "temperature": score_5050(ce_np(pT, ql), nl),
                "mixture": score_5050(ce_np((1 - a) * pl_ + a * c[None, :], ql), nl),
                "constant_june_block": score_5050(ce_np(np.broadcast_to(c, pl_.shape), ql), nl),
                "constant_july_block": score_5050(ce_np(np.broadcast_to(c_jul, pl_.shape), ql), nl),
            }
            june = {"raw": sc(lg_j[h], qj, nj, 1.0), "temperature": sc(lg_j[h], qj, nj, T),
                    "mixture": mix_sc(a, pj, qj, nj),
                    "constant_june_block": score_5050(ce_np(np.broadcast_to(c, pj.shape), qj), nj)["score"]}
            keep = {"july_argmax_equal": int((lg_l[h].argmax(1) == (lg_l[h] / T).argmax(1)).sum()),
                    "july_rows": int(len(lg_l[h])),
                    "june_argmax_equal": int((lg_j[h].argmax(1) == (lg_j[h] / T).argmax(1)).sum()),
                    "june_rows": int(len(lg_j[h]))}
            keep["position_choice_preserved"] = keep["july_argmax_equal"] == keep["july_rows"] and \
                keep["june_argmax_equal"] == keep["june_rows"]
            rec["heads"][h] = {"temperature": T, "mixture_share_constant": a, "constant_june_block": c.tolist(),
                               "constant_july_block": c_jul.tolist(), "june_fit": june, "july": rows,
                               "argmax_check": keep}
            log(f"calib {var} {h}: T {T:.4f} a {a:.4f} | July raw {rows['raw']['score']:.4f} temp "
                f"{rows['temperature']['score']:.4f} mix {rows['mixture']['score']:.4f} const "
                f"{rows['constant_june_block']['score']:.4f}")
        out["models"][var] = rec
        del run
    _jw(out, OUT / "calibration.json")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.mlp_oracle2")
    ap.add_argument("cmd", choices=["counts", "screen", "select", "compare", "calibrate", "all"])
    a = ap.parse_args(argv)
    if a.cmd != "counts":
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
    if a.cmd == "counts":
        print(json.dumps(Data().counts(), indent=1))
    elif a.cmd == "all":
        screen()
        compare()
        calibrate()
    else:
        {"screen": screen, "select": select, "compare": compare, "calibrate": calibrate}[a.cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
