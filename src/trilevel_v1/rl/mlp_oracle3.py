"""New MLP HPO on the t68 targets (configs/rl_mlp_oracle_v3.json).

    python -m trilevel_v1.rl.mlp_oracle3 check      # v3 code reproduces the v2 separate t68 MLP (outside the budget)
    python -m trilevel_v1.rl.mlp_oracle3 study      # 25 random + 75 TPE trials on seed 37 (May / June / July), resumable
    python -m trilevel_v1.rl.mlp_oracle3 finalists  # top 5 on seeds 38 / 39, winner by the 9-cell mean
    python -m trilevel_v1.rl.mlp_oracle3 final      # winner from scratch on the whole development (seed 37, 1 epoch)
    python -m trilevel_v1.rl.mlp_oracle3 holdout    # replay of the frozen model on [2026-08-01, 2026-11-03)

One head (FLAT, LONG, SHORT logits) on the full q of t68. Every candle is an ordinary candle: the only row exclusions
are the missing label support before row 43200 and the missing label beyond the development (as v2). The 50/50 loss
is applied in training through per-row weights N / (2 n) of the whole training part of the block. Recipe of v2:
batch 256, linear warm-up over 5 % of the steps of the one epoch, then constant trial lr, clipping at the v2
threshold, one epoch. The holdout part of the feature table is loaded only by `holdout`.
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
from . import mlp_oracle2 as V2

CFG = Path("configs/rl_mlp_oracle_v3.json")
OUT = rldata.RL_ROOT / "runs" / "mlp_oracle_v3"
V1_RUN = V2.V1_RUN
V2_RUN = Path(os.environ.get("TRILEVEL_MLP_V2_RUN", rldata.WT_ROOT.parent / "TrilevelOptTrader-mlp2" / "data" / "rl"
                             / "runs" / "mlp_oracle_v2"))
HEAD = "t68"
WARM = V1.WARM
NEAR = V1.NEAR
H_MAX = V1.H_MAX
SEED0 = 37
N_RANDOM, N_TPE, N_FINALISTS, EXTRA_SEEDS = 25, 75, 5, (38, 39)
WARM_SHARE = 0.05
EVAL_BATCH = V2.EVAL_BATCH          # 4096, as v2 (the reproduction check compares scores bit for bit)
MONTHS = ("2026-05", "2026-06", "2026-07")
STUDY = "rl_mlp_oracle_v3"
CLASS_SIDE = V1.CLASS_SIDE

_j, _jw, _pw, sha_file, now, log, ns = V1._j, V1._jw, V1._pw, V1.sha_file, V1.now, V1.log, V1.ns
canon, cfg_id, suggest = V1.canon, V1.cfg_id, V1.suggest
group_weights, change_windows, score_5050 = V2.group_weights, V2.change_windows, V2.score_5050
log_softmax, softmax, ce_np, norm_stats = V2.log_softmax, V2.softmax, V2.ce_np, V2.norm_stats


def cfg() -> dict:
    return _j(CFG)


def recipe() -> dict:
    """The chosen v2 recipe (selection.json): batch 256, warm-up, clip threshold, 1 epoch; lr / wd come from the trial."""
    sel = _j(V2_RUN / "selection.json")
    r = sel["recipe"]
    if not (r["batch"] == 256 and r["schedule"] == "warmup" and float(sel["epochs"]) == 1.0
            and r["clip"] is not None and round(r["clip"], 2) == 12.92):
        raise RuntimeError(f"v2 selection is not the agreed recipe: {r} @ {sel['epochs']} epochs")
    return {"batch": 256, "schedule": "warmup", "warm_share": WARM_SHARE, "clip": float(r["clip"]), "epochs": 1,
            "source": str(V2_RUN / "selection.json"), "source_sha256": sha_file(V2_RUN / "selection.json")}


# ================================================================================================= data
class Data:
    """Development feature table (+ holdout rows only on request), eligible rows, t68 targets, change windows, blocks."""

    def __init__(self, with_holdout: bool = False):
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
            minute = z["minute_start_ns"]
            if with_holdout:
                self.X = np.array(z["X"])
                self.minute = minute
            else:
                self.X = np.ascontiguousarray(z["X"][:n])
                self.minute = minute[:n]
            self.synthetic = z["synthetic"][:n].astype(bool)          # diagnostics only, never a row filter
        if not np.array_equal(minute[:n], g.t_ns):
            raise RuntimeError("feature minutes != Oracle grid minutes")
        self.X[np.isinf(self.X)] = np.nan
        t = np.arange(n)
        self.elig = (t >= WARM) & (t <= n - 2)
        if WARM < H_MAX:
            raise RuntimeError("history rows before row 0")
        d = V1_RUN / "targets" / HEAD
        man = _j(d / "manifest.json")
        for k in ("targets", "path_trades"):
            if sha_file(d / f"{k}.parquet") != man["files"][f"{k}_sha256"]:
                raise RuntimeError(f"{HEAD}: {k} differs from its v1 manifest")
        if not (man["checks"]["range_full_development"] and man["checks"]["export_complete"]
                and man["checks"]["path_resolved_identical"]):
            raise RuntimeError(f"{HEAD}: v1 target checks not satisfied")
        if man["files"]["content_sha256"] != _j(V2_RUN / "plan.json")["targets"][HEAD]:
            raise RuntimeError(f"{HEAD}: targets differ from the ones used by v2")
        tg = pl.read_parquet(d / "targets.parquet")
        self.q = tg.select("q_flat", "q_long", "q_short").to_numpy().astype(np.float32)
        self.side = np.r_[tg["side_before"].to_numpy(), tg["side_after"].to_numpy()[-1:]].astype(np.int8)
        self.near = change_windows(self.side, n)
        self.trades = STT._trades_of(pl.read_parquet(d / "path_trades.parquet"))
        self.ref_side = reference_side(g.g, self.trades)
        if not np.array_equal(self.ref_side[:n], self.side):
            raise RuntimeError(f"{HEAD}: path side != target side")
        self.tman = man
        self.blocks = {}
        rows = np.arange(n)
        for b, (a, e) in cfg()["technical"]["blocks"].items():
            ms, me = g.row(ns(a)), g.row(ns(e))
            tr = np.flatnonzero(self.elig & (rows + 1 < ms))
            va = np.flatnonzero(self.elig & (rows + 1 >= ms) & (rows + 1 < me))
            self.blocks[b] = {"ms": ms, "me": me, "train": tr, "valid": va, "utc": [a, e]}
        self.final_rows = np.flatnonzero(self.elig)
        self._sub = {}
        self.seconds = time.perf_counter() - t0

    def weights(self, rows: np.ndarray) -> np.ndarray:
        return group_weights(self.near[rows])

    def prior(self, block: str) -> np.ndarray:
        """Constant distribution: 0.5 mean_near q + 0.5 mean_far q on the block's training rows (as v2)."""
        tr = self.blocks[block]["train"]
        q = self.q[tr].astype(np.float64)
        nr = self.near[tr]
        return 0.5 * q[nr].mean(0) + 0.5 * q[~nr].mean(0)

    def sub(self, block: str):
        if block not in self._sub:
            b = self.blocks[block]
            self._sub[block] = self.grid.sub(b["ms"], b["me"])
        return self._sub[block]

    def counts(self) -> dict:
        out = {"dev_rows": self.grid.n, "eligible_rows": int(self.elig.sum()), "final_rows": int(len(self.final_rows)),
               "synthetic_minutes_in_eligible_rows": int((self.elig & self.synthetic).sum()),
               "nonfinite_feature_cells_eligible": int((~np.isfinite(self.X[:self.grid.n][self.elig])).sum()),
               "blocks": {}}
        for b, m in self.blocks.items():
            ntr, nva = self.near[m["train"]], self.near[m["valid"]]
            out["blocks"][b] = {"utc": m["utc"], "train_rows": int(len(m["train"])), "valid_rows": int(len(m["valid"])),
                                "train_near": int(ntr.sum()), "train_far": int((~ntr).sum()),
                                "valid_near": int(nva.sum()), "valid_far": int((~nva).sum()),
                                "prior": self.prior(b).tolist()}
        ntr = self.near[self.final_rows]
        out["final"] = {"near": int(ntr.sum()), "far": int((~ntr).sum()),
                        "rows_range": [int(self.final_rows[0]), int(self.final_rows[-1])]}
        return out


class Buffers:
    """Per block: standardised float32 feature rows [0, end) on the device (scaler of the block's training rows)."""

    def __init__(self, data: Data, device: str = "cuda"):
        import torch
        self.d, self.dev, self.torch = data, device, torch
        self.q = torch.from_numpy(data.q).to(device)
        self.blocks = {}

    def block(self, key: str, train_rows: np.ndarray, end: int):
        if key not in self.blocks:
            from trilevel_v1.students.market_only import prep
            pp = prep.fit(self.d.X, train_rows)
            pp["sha"] = prep.sha(pp)
            Z = self.torch.from_numpy(prep.apply(self.d.X[:end], pp)).to(self.dev)
            _jw(prep.to_json(pp, self.d.names), OUT / "scalers" / f"{key}.json")
            self.blocks[key] = {"Z": Z, "pp": pp, "scaler_sha": pp["sha"], "end": end,
                                "scaler_file": str(OUT / "scalers" / f"{key}.json")}
        return self.blocks[key]

    def drop(self, key: str) -> None:
        self.blocks.pop(key, None)
        self.torch.cuda.empty_cache()


# ================================================================================================ model / training
class Run:
    """One single-head model trained for one epoch by the v2 recipe with the trial's lr / weight decay."""

    def __init__(self, data: Data, bufs: Buffers, p: dict, seed: int, Z, rows: np.ndarray, rc: dict):
        torch = V1.setup_torch()
        self.torch, self.p, self.seed, self.Z, self.rc = torch, canon(p), int(seed), Z, rc
        self.dev = "cuda"
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.model = V2.build_model(Z.shape[1], self.p, (HEAD,)).to(self.dev)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"],
                                     betas=(0.9, 0.999), eps=1e-8)
        self.rows_np = np.asarray(rows)
        self.rows = torch.from_numpy(self.rows_np.astype(np.int64)).to(self.dev)
        self.N = len(self.rows_np)
        self.B = int(rc["batch"])
        self.spe = math.ceil(self.N / self.B)
        self.warm = math.ceil(rc["warm_share"] * self.spe)
        self.w = torch.from_numpy(data.weights(self.rows_np)).to(self.dev)        # by position in the training set
        self.q = bufs.q                                                            # by global row
        self.off = torch.arange(-int(self.p["history"]) + 1, 1, device=self.dev, dtype=torch.int64)
        self.step = 0
        self.norms, self.clipped = [], []
        self.n_params = int(sum(x.numel() for x in self.model.parameters()))
        self.train_s = 0.0
        self.aborted = None
        self.loss_sum = 0.0

    def lr(self, k: int) -> float:
        lr = self.p["lr"]
        return lr * (k + 1) / self.warm if k < self.warm else lr

    def train_epoch(self) -> bool:
        """The one epoch. Returns False when a non-finite loss / gradient stopped it (update not applied)."""
        torch = self.torch
        params = [x for x in self.model.parameters()]
        self.model.train()
        perm = torch.from_numpy(np.random.default_rng([self.seed, 1]).permutation(self.N)).to(self.dev)
        clip = float(self.rc["clip"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(self.spe):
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
                self.aborted = {"step": self.step, "loss": lv, "grad_norm": gv}
                self.train_s += time.perf_counter() - t0
                return False
            self.norms.append(gv)
            self.loss_sum += lv * int(idx.shape[0])
            torch.nn.utils.clip_grad_norm_(params, clip)
            self.clipped.append(gv > clip)
            for gr in self.opt.param_groups:
                gr["lr"] = self.lr(self.step)
            self.opt.step()
            self.step += 1
        torch.cuda.synchronize()
        self.train_s += time.perf_counter() - t0
        return True

    def logits(self, rows: np.ndarray, Z=None) -> np.ndarray:
        torch = self.torch
        Z = self.Z if Z is None else Z
        self.model.eval()
        r = torch.from_numpy(np.asarray(rows, np.int64)).to(self.dev)
        out = []
        with torch.no_grad():
            for i in range(0, len(r), EVAL_BATCH):
                out.append(self.model(V1.gather(Z, r[i:i + EVAL_BATCH], self.off))[0].double().cpu())
        return torch.cat(out).numpy()

    def load(self, path: Path) -> None:
        ck = self.torch.load(path, map_location=self.dev, weights_only=False)
        if canon(ck["params"]) != self.p or ck["seed"] != self.seed:
            raise RuntimeError(f"{path}: checkpoint of different inputs")
        self.model.load_state_dict({k: v.to(self.dev) for k, v in ck["model"].items()})

    def save(self, path: Path, extra: dict) -> str:
        torch = self.torch
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"params": self.p, "head": HEAD, "classes": ["FLAT", "LONG", "SHORT"], "recipe": self.rc,
                    "seed": self.seed, "step": self.step, "spe": self.spe, "N": self.N, **extra,
                    "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()}}, tmp)
        os.replace(tmp, path)
        return sha_file(path)


def pred_frame(rows: np.ndarray, lg: np.ndarray) -> pl.DataFrame:
    pp = softmax(lg)
    cols = {"decision_row": np.asarray(rows, np.int64)}
    for c, k in enumerate(("flat", "long", "short")):
        cols[f"logit_{k}"] = lg[:, c].astype(np.float32)       # float32 model output, exact
    for c, k in enumerate(("flat", "long", "short")):
        cols[f"p_{k}"] = pp[:, c].astype(np.float32)
    cols["side"] = CLASS_SIDE[pp.argmax(1)]
    return pl.DataFrame(cols)


def replay(data: Data, block: str, sides: np.ndarray, label: str) -> dict:
    """v2 protocol: every decision row of the month sub-grid, own account from FLAT / 10 000 USDC, mtm_v2."""
    from trilevel_v1.extopt import student as ST
    from trilevel_v1.students.market_only import evaluate as EV
    m = data.blocks[block]
    ms, me = m["ms"], m["me"]
    hz, g = data.sub(block)
    if g.equity0 != 10000.0:
        raise ValueError("replay equity0")
    rows = np.arange(g.L, dtype=np.int64)
    bg = ST.BlockGrids(data.grid, {"hz": hz, "g": g}, ms, me)
    res = EV.evaluate_prediction(bg, "valid", rows, sides, data.ref_side[ms:me], label)
    if not res["checks"]["ok"]:
        raise RuntimeError(f"replay checks failed {label}")
    ec = res["economics"]
    met = res["metrics"]
    return {"J": met["J"], "L_position": met.get("L_position"), "F1_TOL5": met.get("F1_TOL5"),
            "accuracy": met.get("accuracy"), "J_executed": res["metrics_executed"]["J"],
            **{k: ec[k] for k in ("pnl_usdc", "equity_final", "fees", "funding", "turnover_usdc", "openings",
                                  "closes_real", "reversals", "trades", "exposure_share_minutes",
                                  "max_drawdown_close")}}


def run_block(data: Data, bufs: Buffers, p: dict, seed: int, block: str, rc: dict, root: Path | None = None) -> dict:
    """Train from scratch on the block's training rows (1 epoch), score the month, keep weights + raw predictions,
    replay the month."""
    torch = V1.setup_torch()
    cid = cfg_id(p)
    d = (root or OUT / "runs") / cid / f"s{seed}" / block
    res = _j(d / "result.json")
    if res and res.get("complete"):
        return res
    m = data.blocks[block]
    blk = bufs.block(block, m["train"], m["me"])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    run = Run(data, bufs, p, seed, blk["Z"], m["train"], rc)
    ok = run.train_epoch()
    if not ok:
        raise RuntimeError(f"{cid} s{seed} {block}: non-finite loss / gradient at step {run.aborted} -- no rule in "
                           f"the plan for this case; the series stops")
    t1 = time.perf_counter()
    va = m["valid"]
    lg_va = run.logits(va)
    ce = -(data.q[va].astype(np.float64) * log_softmax(lg_va)).sum(1)
    sc = score_5050(ce, data.near[va])
    if sc["score"] is None:
        raise RuntimeError(f"{block}: a change group is missing; score undefined")
    hz, g = data.sub(block)
    rows_dec = np.arange(g.L, dtype=np.int64) + m["ms"]
    lg_dec = run.logits(rows_dec)
    eval_s = time.perf_counter() - t1
    wsha = run.save(d / "ckpt.pt", {"block": block, "scaler_sha": blk["scaler_sha"]})
    _pw(pred_frame(va, lg_va), d / "valid_logits.parquet")
    pf = pred_frame(rows_dec, lg_dec)
    _pw(pf, d / "prediction.parquet")
    psha = sha_file(d / "prediction.parquet")
    t2 = time.perf_counter()
    rp = replay(data, block, pf["side"].to_numpy(), f"mlp3_{cid}_s{seed}_{block}")
    norms = np.asarray(run.norms, np.float64)
    _pw(pl.DataFrame({"step": np.arange(len(norms), dtype=np.int32), "grad_norm": norms,
                      "clipped": np.asarray(run.clipped, bool)}), d / "grad_norms.parquet")
    res = {"cfg_id": cid, "params": canon(p), "seed": seed, "block": block, "block_utc": m["utc"], "recipe": rc,
           "train_rows": run.N, "valid_rows": int(len(va)), "replay_rows": int(len(rows_dec)),
           "steps": run.step, "steps_per_epoch": run.spe, "warmup_steps": run.warm,
           "row_weight": {"near": float(data.weights(m["train"])[data.near[m["train"]]][0]),
                          "far": float(data.weights(m["train"])[~data.near[m["train"]]][0])},
           "scaler_sha": blk["scaler_sha"], "scaler_file": blk["scaler_file"], "n_params": run.n_params,
           "valid": sc, "score": sc["score"], "train_loss_mean": run.loss_sum / max(1, run.N), "replay": rp,
           "grad_norm": norm_stats(norms), "clipped_steps": int(np.sum(run.clipped)),
           "clipped_share": float(np.mean(run.clipped)) if run.clipped else 0.0,
           "weights": str(d / "ckpt.pt"), "weights_sha256": wsha, "prediction": str(d / "prediction.parquet"),
           "prediction_sha256": psha, "valid_logits": str(d / "valid_logits.parquet"),
           "train_s": run.train_s, "eval_s": eval_s, "replay_s": time.perf_counter() - t2,
           "wall_s": time.perf_counter() - t0, "peak_vram_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
           "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9, "t": now(), "complete": True}
    _jw(res, d / "result.json")
    del run
    torch.cuda.empty_cache()
    return res


def run_config(data, bufs, p, seed, rc) -> dict:
    blocks = {b: run_block(data, bufs, p, seed, b, rc) for b in MONTHS}
    return {"cfg_id": cfg_id(p), "params": canon(p), "seed": seed,
            "value": float(np.mean([blocks[b]["score"] for b in MONTHS])),
            "blocks": {b: {"score": r["score"], "ce_near": r["valid"]["ce_near"], "ce_far": r["valid"]["ce_far"],
                           "pnl_usdc": r["replay"]["pnl_usdc"], "fees": r["replay"]["fees"],
                           "trades": r["replay"]["trades"], "J": r["replay"]["J"], "train_s": r["train_s"],
                           "n_params": r["n_params"], "clipped_share": r["clipped_share"]}
                       for b, r in blocks.items()}}


# ================================================================================================ plan / references
def plan() -> dict:
    cur = {"config_sha256": sha_file(CFG), "features_sha256": _j(V1.FEAT_DIR / "meta.json")["sha256"],
           "target_t68_content_sha256": _j(V1_RUN / "targets" / HEAD / "manifest.json")["files"]["content_sha256"],
           "v2_selection_sha256": sha_file(V2_RUN / "selection.json"),
           "v2_compare_sha256": sha_file(V2_RUN / "compare.json")}
    pl_ = _j(OUT / "plan.json")
    if pl_ is None:
        pl_ = dict(cur, recipe=recipe(), code_sha256=sha_file(Path(__file__)), t=now(),
                   note="frozen before the reproduction check and the first trial")
        _jw(pl_, OUT / "plan.json")
    elif {k: pl_[k] for k in cur} != cur:
        raise RuntimeError("plan inputs changed (config / features / targets / v2 recipe)")
    return pl_


def priors(data: Data) -> dict:
    """Constant reference per block: 50/50 score on the month and replay with the argmax of the distribution."""
    out = _j(OUT / "priors.json")
    if out:
        return out
    out = {"t": now(), "blocks": {}}
    for b in MONTHS:
        m = data.blocks[b]
        va = m["valid"]
        c = data.prior(b)
        sc = score_5050(ce_np(np.broadcast_to(c, (len(va), 3)), data.q[va]), data.near[va])
        _, g = data.sub(b)
        side = int(CLASS_SIDE[int(np.argmax(c))])
        out["blocks"][b] = {"prior": c.tolist(), **sc,
                            "replay": replay(data, b, np.full(g.L, side, np.int8), f"mlp3_prior_{b}")}
    _jw(out, OUT / "priors.json")
    return out


def v2_reference() -> dict:
    """The stored separate t68 MLP of v2 (trial-39 architecture, v2 recipe, seed 37): scores and replays per month."""
    c = _j(V2_RUN / "compare.json")
    out = {}
    for b in MONTHS:
        cell = c["cells"][b]["sep_t68"]
        out[b] = {"score": cell["t68"]["score"], "ce_near": cell["t68"]["ce_near"], "ce_far": cell["t68"]["ce_far"],
                  "replay": cell["t68"]["replay"], "weights": cell["_train"]["weights"],
                  "prior_score_v2": c["cells"][b]["prior"]["t68"]["score"]}
    return out


# ================================================================================================ check
def check(log=log) -> dict:
    """The v3 code retrains the v2 separate t68 MLP on May / June / July: scores, weights and scaler files must equal v2."""
    torch = V1.setup_torch()
    plan()
    data = Data()
    bufs = Buffers(data)
    rc = recipe()
    t39 = V2.trial39()
    p = dict(t39, lr=V2.LR_LOW)                     # v2 recipe lr 1e-4 with the trial-39 body and weight decay
    ref = v2_reference()
    pri = priors(data)
    out = {"t": now(), "params": canon(p), "blocks": {}}
    ok = True
    for b in MONTHS:
        r = run_block(data, bufs, p, SEED0, b, rc, root=OUT / "check")
        sc_ok = r["score"] == ref[b]["score"] and r["valid"]["ce_near"] == ref[b]["ce_near"] \
            and r["valid"]["ce_far"] == ref[b]["ce_far"]
        a = torch.load(r["weights"], map_location="cpu", weights_only=False)["model"]
        v = torch.load(ref[b]["weights"], map_location="cpu", weights_only=False)["model"]
        w_ok = a.keys() == v.keys() and all(torch.equal(a[k], v[k]) for k in a)
        s_ok = sha_file(OUT / "scalers" / f"{b}.json") == sha_file(V2_RUN / "scalers" / f"{b}.json")
        p_ok = pri["blocks"][b]["score"] == ref[b]["prior_score_v2"]
        rp_ok = r["replay"]["pnl_usdc"] == ref[b]["replay"]["pnl_usdc"] and r["replay"]["trades"] == \
            ref[b]["replay"]["trades"]
        out["blocks"][b] = {"score_v3": r["score"], "score_v2": ref[b]["score"], "score_equal": sc_ok,
                            "weights_equal": w_ok, "scaler_file_equal": s_ok, "prior_score_equal": p_ok,
                            "replay_equal": rp_ok}
        ok &= sc_ok and w_ok and s_ok and p_ok and rp_ok
        log(f"check {b}: v3 {r['score']:.10f} v2 {ref[b]['score']:.10f} score {sc_ok} weights {w_ok} scaler {s_ok} "
            f"prior {p_ok} replay {rp_ok}")
    out["ok"] = bool(ok)
    _jw(out, OUT / "check.json")
    if not ok:
        raise RuntimeError("v3 code does not reproduce v2: study not started")
    return out


# ================================================================================================ study
def storage() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(OUT / 'optuna.db').as_posix()}"


def ledger_add(rec: dict) -> None:
    led = _j(OUT / "ledger.json") or {"schema": "rl-mlp-oracle-v3-ledger-1.0", "trials": []}
    led["trials"] = [t for t in led["trials"] if t["number"] != rec["number"]] + [rec]
    led["trials"].sort(key=lambda t: t["number"])
    _jw(led, OUT / "ledger.json")


def study(log=log) -> dict:
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    plan()
    chk = _j(OUT / "check.json")
    if not (chk and chk["ok"]):
        raise RuntimeError("run `check` first (v3 code must reproduce v2)")
    data = Data()
    bufs = Buffers(data)
    rc = recipe()
    _jw({"t": now(), **data.counts(), "feature_meta": data.feature_meta}, OUT / "data_counts.json")
    priors(data)
    st = storage()
    optuna.create_study(study_name=STUDY, storage=st, direction="minimize", load_if_exists=True)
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
            number, p = run[0].number, dict(run[0].params)
            s = s0
            log(f"resume trial {number}")
        else:
            k = len(trials)
            s = optuna.load_study(study_name=STUDY, storage=st,
                                  sampler=optuna.samplers.TPESampler(n_startup_trials=N_RANDOM, seed=SEED0 + k))
            ot = s.ask()
            p = suggest(ot)
            number = ot.number
        phase = "random" if number < N_RANDOM else "tpe"
        log(f"trial {number} ({phase}) {json.dumps(canon(p))}")
        t0 = time.perf_counter()
        r = run_config(data, bufs, p, SEED0, rc)
        s.tell(number, r["value"])
        ledger_add({"number": number, "phase": phase, "sampler_seed": SEED0 + number, **r,
                    "wall_s": time.perf_counter() - t0, "t": now()})
        log(f"trial {number}: value {r['value']:.6f} "
            + " ".join(f"{b} {r['blocks'][b]['score']:.4f}" for b in MONTHS) + f" ({time.perf_counter() - t0:.0f}s)")
    led = _j(OUT / "ledger.json")
    if len(led["trials"]) != total or [t["number"] for t in led["trials"]] != list(range(total)):
        raise RuntimeError("ledger does not hold exactly the 100 trials")
    return led


# ================================================================================================ finalists
def july_from_june(data: Data, bufs: Buffers, res: dict, Zx, rc: dict) -> dict:
    """June-block model logits on the July valid rows (June-block scaler) for a later June-fitted mixture test."""
    d = Path(res["weights"]).parent
    f = d / "july_logits_from_june.parquet"
    if f.exists():
        return {"file": str(f), "sha256": sha_file(f)}
    if sha_file(res["weights"]) != res["weights_sha256"]:
        raise RuntimeError("June weights changed")
    run = Run(data, bufs, res["params"], res["seed"], Zx, data.blocks["2026-06"]["train"], rc)
    run.load(Path(res["weights"]))
    va = data.blocks["2026-07"]["valid"]
    _pw(pred_frame(va, run.logits(va, Zx)), f)
    del run
    return {"file": str(f), "sha256": sha_file(f)}


def finalists(log=log) -> dict:
    torch = V1.setup_torch()
    plan()
    led = _j(OUT / "ledger.json")
    if led is None or len(led["trials"]) != N_RANDOM + N_TPE:
        raise RuntimeError("study not finished")
    top = sorted(led["trials"], key=lambda t: (t["value"], t["number"]))[:N_FINALISTS]
    data = Data()
    bufs = Buffers(data)
    rc = recipe()
    rows = []
    for t in top:
        per = {str(SEED0): {"value": t["value"], "blocks": t["blocks"]}}
        for sd in EXTRA_SEEDS:
            log(f"finalist trial {t['number']} seed {sd}")
            r = run_config(data, bufs, t["params"], sd, rc)
            per[str(sd)] = {"value": r["value"], "blocks": r["blocks"]}
        cells = [per[s]["blocks"][b]["score"] for s in per for b in MONTHS]
        rows.append({"number": t["number"], "phase": t["phase"], "cfg_id": t["cfg_id"], "params": t["params"],
                     "seeds": per, "mean9": float(np.mean(cells)),
                     "month_mean": {b: float(np.mean([per[s]["blocks"][b]["score"] for s in per])) for b in MONTHS}})
        log(f"finalist {t['number']}: mean over 3 seeds x 3 months {rows[-1]['mean9']:.6f}")
    # June-block logits on July for the mixture test (storage only; not used in any choice)
    from trilevel_v1.students.market_only import prep
    jun, jul = data.blocks["2026-06"], data.blocks["2026-07"]
    blk = bufs.block("2026-06", jun["train"], jun["me"])
    Zx = torch.from_numpy(prep.apply(data.X[:jul["me"]], blk["pp"])).to("cuda")
    for r in rows:
        r["july_from_june"] = {}
        for s in r["seeds"]:
            res = _j(OUT / "runs" / r["cfg_id"] / f"s{s}" / "2026-06" / "result.json")
            r["july_from_june"][s] = july_from_june(data, bufs, res, Zx, rc)
    del Zx
    win = sorted(rows, key=lambda r: (r["mean9"], r["number"]))[0]
    out = {"t": now(), "finalists": rows, "winner": win["number"], "winner_cfg_id": win["cfg_id"],
           "winner_params": win["params"], "rule": "top 5 trials by the seed-37 value (ties -> earlier trial); winner = "
           "lowest mean 50/50 score over seeds 37 / 38 / 39 x May / June / July (ties -> earlier trial)"}
    _jw(out, OUT / "finalists.json")
    log(f"winner: trial {win['number']} ({win['cfg_id']}) mean9 {win['mean9']:.6f}")
    return out


# ================================================================================================ final + holdout
def final(log=log) -> dict:
    torch = V1.setup_torch()
    plan()
    fin = _j(OUT / "finalists.json")
    if fin is None:
        raise RuntimeError("run `finalists` first")
    d = OUT / "final"
    man = _j(d / "manifest.json")
    if man and man.get("complete"):
        return man
    data = Data()
    bufs = Buffers(data)
    rc = recipe()
    p = fin["winner_params"]
    rows = data.final_rows
    blk = bufs.block("final_dev", rows, data.grid.n)
    torch.cuda.reset_peak_memory_stats()
    run = Run(data, bufs, p, SEED0, blk["Z"], rows, rc)
    if not run.train_epoch():
        raise RuntimeError(f"final training non-finite: {run.aborted}")
    log(f"final: {run.step} updates, mean training loss {run.loss_sum / run.N:.5f} ({run.train_s:.1f}s)")
    from trilevel_v1.students.market_only import prep
    d.mkdir(parents=True, exist_ok=True)
    wp = d / "weights.pt"
    torch.save({k: v.detach().cpu() for k, v in run.model.state_dict().items()}, wp)
    _jw(prep.to_json(blk["pp"], data.names), d / "scaler.json")
    _jw({"params": canon(p), "cfg_id": cfg_id(p), "trial": fin["winner"], "seed": SEED0, "epochs": 1, "recipe": rc,
         "head": HEAD, "classes": ["FLAT", "LONG", "SHORT"], "columns": data.names,
         "input": "rows t - H + 1 .. t concatenated in time order (current candle last), standardised by scaler.json"},
        d / "config.json")
    norms = np.asarray(run.norms, np.float64)
    _pw(pl.DataFrame({"step": np.arange(len(norms), dtype=np.int32), "grad_norm": norms,
                      "clipped": np.asarray(run.clipped, bool)}), d / "grad_norms.parquet")
    man = {"t": now(), "weights": str(wp), "weights_sha256": sha_file(wp), "scaler": str(d / "scaler.json"),
           "scaler_sha256": sha_file(d / "scaler.json"), "config": str(d / "config.json"),
           "config_sha256": sha_file(d / "config.json"), "training_rows": int(len(rows)),
           "training_rows_range": [int(rows[0]), int(rows[-1])], "last_label_row": int(rows[-1] + 1),
           "steps": run.step, "warmup_steps": run.warm, "train_loss_mean": run.loss_sum / run.N,
           "clipped_share": float(np.mean(run.clipped)), "grad_norm": norm_stats(norms), "n_params": run.n_params,
           "train_s": run.train_s, "peak_vram_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
           "holdout_read": False, "complete": True}
    _jw(man, d / "manifest.json")
    return man


def holdout(log=log) -> dict:
    torch = V1.setup_torch()
    from trilevel_v1 import oracle_budget as ob
    from trilevel_v1.market import horizon
    from trilevel_v1.students import common as SC
    from trilevel_v1.students.market_only import evaluate as EV, prep
    d = OUT / "final"
    man = _j(d / "manifest.json")
    if not (man and man.get("complete")):
        raise RuntimeError("run `final` first")
    for k in ("weights", "scaler", "config"):
        if sha_file(man[k]) != man[f"{k}_sha256"]:
            raise RuntimeError(f"frozen {k} differs from its manifest")
    conf = _j(man["config"])
    data = Data(with_holdout=True)
    if data.names != conf["columns"]:
        raise RuntimeError("feature order differs from the frozen configuration")
    m = SC.load_eval_market(V1.EVAL_MARKET_RUN / "eval_market.npz")
    hz = horizon(m)
    g = ob.prepare(hz, terminal="mtm_v2")
    h0 = data.grid.n
    a, b = cfg()["technical"]["holdout_utc"]
    if int(m.t_ns[0]) != ns(a) or int(m.t_ns[-1]) + V1.NS_MIN != ns(b) or g.equity0 != 10000.0:
        raise RuntimeError("holdout grid bounds / equity")
    if not np.array_equal(data.minute[h0:h0 + g.n], m.t_ns):
        raise RuntimeError("holdout feature minutes != holdout market minutes")
    pp = prep.from_json(_j(man["scaler"]))
    Z = torch.from_numpy(prep.apply(data.X[:h0 + g.n], pp)).to("cuda")
    model = V2.build_model(Z.shape[1], conf["params"], (HEAD,)).to("cuda")
    model.load_state_dict(torch.load(man["weights"], map_location="cuda"))
    model.eval()
    H = int(conf["params"]["history"])
    off = torch.arange(-H + 1, 1, device="cuda", dtype=torch.int64)
    rows = np.arange(g.L, dtype=np.int64)
    r = torch.from_numpy(rows + h0).to("cuda")
    lg = []
    with torch.no_grad():
        for i in range(0, len(r), EVAL_BATCH):
            lg.append(model(V1.gather(Z, r[i:i + EVAL_BATCH], off))[0].double().cpu())
    lg = torch.cat(lg).numpy()
    pf = pred_frame(rows + h0, lg).with_columns(pl.Series("holdout_row", rows), pl.Series("minute_ns", m.t_ns[rows]))
    pp_ = d / "holdout_prediction.parquet"
    _pw(pf, pp_)
    psha = sha_file(pp_)
    sides = pf["side"].to_numpy()
    pred = EV.full_targets(g.n, rows, sides)
    ex = EV.execute(g, pred, 0)
    ec = EV.economics(hz, g, ex, 0, "mlp3_holdout")
    if not ec["checks"]["ok"]:
        raise RuntimeError("holdout replay checks failed")
    e = ec["economics"]
    out = {"t": now(), "holdout_utc": [a, b], "decision_rows": int(g.L), "prediction": str(pp_),
           "prediction_sha256": psha, "frozen": {k: man[f"{k}_sha256"] for k in ("weights", "scaler", "config")},
           "note": "test replay of the frozen model after the choice; the holdout was viewed in earlier studies (never "
                   "blind / independent); no Oracle path beyond 2026-08-01 -> J not computed",
           **{k: e[k] for k in ("pnl_usdc", "pnl_pct", "equity_final", "fees", "funding", "turnover_usdc", "openings",
                                "closes_real", "reversals", "trades", "exposure_share_minutes", "max_drawdown_close",
                                "open_side_at_end", "months")},
           "log_equity_ratio": math.log(e["equity_final"] / g.equity0) if e["equity_final"] > 0 else None,
           "checks": ec["checks"],
           "side_share": {s: float((sides == v).mean()) for s, v in (("FLAT", 0), ("LONG", 1), ("SHORT", -1))}}
    _pw(pl.DataFrame({"entry_idx": ex["trades"]["entry"].astype(np.int64),
                      "exit_idx": ex["trades"]["exit"].astype(np.int64),
                      "side": ex["trades"]["side"].astype(np.int8), "terminal": ex["trades"]["terminal"]}),
        d / "holdout_trades.parquet")
    _pw(pl.DataFrame(ec["equity_hourly"]), d / "holdout_equity_hourly.parquet")
    if sha_file(pp_) != psha:
        raise RuntimeError("holdout prediction changed during execution")
    _jw(out, d / "holdout.json")
    log(f"holdout: PnL {e['pnl_usdc']:.2f} USDC, fees {e['fees']:.2f}, trades {e['trades']}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.mlp_oracle3")
    ap.add_argument("cmd", choices=["counts", "check", "study", "finalists", "final", "holdout", "all"])
    a = ap.parse_args(argv)
    if a.cmd not in ("counts",):
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
    if a.cmd == "counts":
        print(json.dumps(Data().counts(), indent=1))
    elif a.cmd == "all":
        check()
        study()
        finalists()
        final()
        holdout()
    else:
        {"check": check, "study": study, "finalists": finalists, "final": final, "holdout": holdout}[a.cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
