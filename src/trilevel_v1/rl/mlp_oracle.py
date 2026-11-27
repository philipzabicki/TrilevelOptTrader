"""MLP study of Oracle position imitation on the full-development targets (configs/rl_mlp_oracle_v1.json).

    python -m trilevel_v1.rl.mlp_oracle targets     # verify + write the complete targets of t221 / t68
    python -m trilevel_v1.rl.mlp_oracle pilot       # short technical trials (outside the budget): VRAM, speed
    python -m trilevel_v1.rl.mlp_oracle study       # 12 random + 36 TPE trials (seed 37), resumable
    python -m trilevel_v1.rl.mlp_oracle finalists   # top 5 on seeds 38 / 39, winner by the 3-seed mean
    python -m trilevel_v1.rl.mlp_oracle final       # winner from scratch on the whole development, frozen
    python -m trilevel_v1.rl.mlp_oracle holdout     # replay of the frozen model on [2026-08-01, 2026-11-03)

One feature table (features2, 354 columns, float64) is standardised per block with the block's own scaler and kept on
the GPU as float32 (shared by every trial of the process). A batch is gathered from it by index: rows t - H + 1 .. t
are concatenated in time order (current candle last). Two linear heads read the shared MLP body: head 0 = t221,
head 1 = t68; each is trained on its own teacher's soft q. The holdout part of the table is not loaded before the
holdout stage.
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
from . import features as RF

CFG = Path("configs/rl_mlp_oracle_v1.json")
OUT = rldata.RL_ROOT / "runs" / "mlp_oracle_v1"
FEAT_DIR = Path(os.environ.get("TRILEVEL_FEATURES2",
                               rldata.WT_ROOT.parent / "TrilevelOptTrader-rl" / "data" / "rl" / "features2"))
EVAL_MARKET_RUN = RF.MAIN_ROOT / "data" / "results" / "students" / "v1" / "40994b2729a1"
TEACHERS = ("t221", "t68")
NS_MIN = 60 * 10 ** 9
H_MAX = 120
WARM = 43200
BATCH = 256
EVAL_BATCH = 1024
MAX_EPOCHS = 15
PATIENCE = 3
WARMUP_SHARE = 0.05
LR_MIN_RATIO = 0.01
CLIP = 1.0
NEAR = 5
SEED0 = 37
N_RANDOM, N_TPE, N_FINALISTS, EXTRA_SEEDS = 12, 36, 5, (38, 39)
ACTS = ("relu", "gelu", "silu")
CLASS_SIDE = np.array([0, 1, -1], np.int8)


def _j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _jw(obj, p: Path) -> None:
    from hlhist.io import atomic_write_json
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(obj, p)


def _pw(df: pl.DataFrame, p: Path) -> None:
    from hlhist.io import atomic_write_parquet
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(df, p)


def sha_file(p) -> str:
    from hlhist.io import sha256_file
    return sha256_file(Path(p))


def sha_arr(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def now() -> str:
    import datetime as dt
    return dt.datetime.now(dt.timezone.utc).isoformat()


def log(msg: str) -> None:
    print(f"[{now()[:19]}] {msg}", flush=True)


def ns(s: str) -> int:
    return int(np.datetime64(s.replace("Z", ""), "ns").astype(np.int64))


def cfg() -> dict:
    return _j(CFG)


def cfg_sha() -> str:
    return sha_file(CFG)


def solver_cfg() -> dict:
    from trilevel_v1.extopt import next_study as NX
    c = NX.config()
    c["run"] = {"root": "data/rl/runs/mlp_oracle_v1", "run_label": "oracle", "shared_subdir": "oracle"}
    return c


def dev_grid():
    from trilevel_v1.extopt import common as C
    from trilevel_v1.extopt import market as M
    return M.DevGrid(C.expanding_config(solver_cfg()))


# =============================================================================================== 1. targets
def target_dir(name: str) -> Path:
    return OUT / "targets" / name


def build_targets(grid=None) -> dict:
    """Verify the stored full-development targets of both teachers against the ledger parameters and the worktree
    solver; write the path, hard and soft targets and a manifest. A teacher without a complete stored target would
    need a new full-period solve: that case stops here with an explicit error (it does not occur for t221 / t68)."""
    from trilevel_v1.extopt import teacher as T
    from trilevel_v1.target_eng.soft_labels import side_class
    from . import arch_oracle as AO
    grid = grid or dev_grid()
    c = solver_cfg()
    out = {}
    for name in TEACHERS:
        t0 = time.perf_counter()
        p, tid = AO.trial_params(name)
        ld = RF.MAIN_ROOT / RF.STUDY / "teachers" / tid / "fold0" / "labels"
        man = _j(ld / "manifest.json")
        if man is None:
            raise RuntimeError(f"{name}: no stored target -> a new full-development solve is required (not built)")
        src = man["source"]
        K = T.fold_K(p, grid.history_ns, grid.holdout_ns)
        chk = {
            "tau_bits_equal": man["tau_hex"] == float(p["tau"]).hex() == man["key_fields"]["tau_hex"],
            "W_equal": int(man["W"]) == int(p["W"]) and man["key_fields"]["shift_range"] == [-int(p["W"]), int(p["W"])],
            "K_equal": src["K"] == src["requested_K"] == K,
            "h_min_equal": int(src["h_eff"]) == int(p["h_min"]),
            "f_mode_finite": p["f_mode"] == "finite",
            "status_exact": src["status"] == "EXACT",
            "export_complete": man["export_status"]["status"] == "COMPLETE",
            "range_full_development": man["key_fields"]["range_rows"] == [0, grid.n] and src["rows"] == [0, grid.n]
                                      and man["period"]["end_exclusive"] == "2026-08-01T00:00:00Z"
                                      and man["train_utc"] == ["2025-03-22T10:48:00Z", "2026-08-01T00:00:00Z"],
            "source_file_sha256": sha_file(RF.MAIN_ROOT / src["file"]) == src["source_sha256"],
        }
        # path: worktree solver from scratch (own cache) == stored trades
        r = T.reference(c, grid, 0, grid.n, "verify_full", K, int(p["h_min"]), 14, True, True, log)
        stored = pl.read_parquet(RF.MAIN_ROOT / src["cache_object"]["trades"])
        chk["path_resolved_identical"] = bool(
            stored.height == len(r["trades"])
            and np.array_equal(stored["entry_idx"].to_numpy(), np.array([t["entry"] for t in r["trades"]]))
            and np.array_equal(stored["exit_idx"].to_numpy(), np.array([t["exit"] for t in r["trades"]]))
            and np.array_equal(stored["side"].to_numpy(), np.array([t["side"] for t in r["trades"]])))
        chk["objective_identical"] = float(r["objective"]) == float(src["objective"])
        side, entry_px = AO._side_entry(r["g"], grid.m, r["trades"], 0)          # side[0 .. n], after opens
        lab = pl.read_parquet(ld / "labels.parquet")
        L = lab.height
        q = lab.select("q_flat", "q_long", "q_short").to_numpy().astype(np.float32)
        sc = lab["source_class"].to_numpy().astype(np.int8)
        mass = np.abs(q.astype(np.float64).sum(1) - 1.0)
        sup = lab["in_support"].to_numpy()
        chk.update({
            "rows": L == grid.n - 1 and np.array_equal(lab["row"].to_numpy(), np.arange(L)),
            "decision_ns_is_minute_start_t": bool(np.array_equal(lab["decision_ns"].to_numpy(), grid.t_ns[:L])),
            "label_minute_is_t_plus_1": bool(np.array_equal(lab["label_minute_ns"].to_numpy(), grid.t_ns[1:L + 1])),
            "source_class_equals_path_side_t_plus_1": bool(np.array_equal(side_class(side[1:L + 1]), sc)),
            "support_is_every_labelling_minute": bool(np.array_equal(np.flatnonzero(sup), np.arange(WARM, L))),
            "q_finite": bool(np.isfinite(q).all()), "q_nonnegative": bool((q >= 0).all()),
            "q_mass_max_abs_err": float(mass.max()),
            "q_mass_within_repo_tol": bool(mass.max() <= man["export_status"]["tolerances"]["float32_mass_atol"]),
        })
        ok = all(v for k, v in chk.items() if k != "q_mass_max_abs_err")
        if not ok:
            raise RuntimeError(f"{name}: target checks failed {chk}")
        d = target_dir(name)
        _pw(stored, d / "path_trades.parquet")
        tg = pl.DataFrame({"row": np.arange(L, dtype=np.int32), "decision_ns": lab["decision_ns"].to_numpy(),
                           "label_minute_ns": lab["label_minute_ns"].to_numpy(), "in_support": sup,
                           "side_before": side[:L].astype(np.int8), "side_after": side[1:L + 1].astype(np.int8),
                           "source_class": sc, "q_flat": q[:, 0], "q_long": q[:, 1], "q_short": q[:, 2]})
        _pw(tg, d / "targets.parquet")
        chg = int((side[1:L + 1] != side[:L]).sum())
        soft_rows = int((q.max(1) < 1 - 1e-6).sum())
        rec = {"schema": "rl-mlp-oracle-targets-1.0", "t": now(), "teacher": name, "teacher_id": tid,
               "params": {k: p[k] for k in ("f_mode", "f", "h_min", "tau", "W")}, "tau_hex": float(p["tau"]).hex(),
               "K": K, "oracle_period_utc": ["2025-03-22T10:48:00Z", "2026-08-01T00:00:00Z"],
               "rows": [0, grid.n], "decision_rows": [0, L], "support_rows": [WARM, L],
               "alignment": "row t: features of the closed candle t (available at the end of minute t); source_class "
                            "and q describe the position after the fill at the open of t + 1 (label_minute_ns)",
               "classes": ["FLAT", "LONG", "SHORT"],
               "source": {"labels_dir": str(ld), "labels_key": man["key"], "labels_version": man["version"],
                          "labels_sha256": sha_file(ld / "labels.parquet"),
                          "manifest_sha256": sha_file(ld / "manifest.json"),
                          "reference_file": src["file"], "reference_sha256": src["source_sha256"],
                          "path_trades": src["cache_object"]["trades"], "path_sha256": src["cache_object"]["path_sha256"],
                          "data_key": man["key_fields"]["data_key"], "method": man["key_fields"]["method"],
                          "fee_policy": man["key_fields"]["fee_policy"],
                          "funding_policy": man["key_fields"]["funding_policy"], "terminal": "mtm_v2"},
               "resolve": {"status": r["status"], "n_trades": r["n_trades"], "objective": r["objective"],
                           "file": r.get("file"), "seconds": round(time.perf_counter() - t0, 1)},
               "new_solve_needed": False,
               "checks": chk, "n_trades": int(stored.height), "n_side_changes": chg, "soft_rows": soft_rows,
               "files": {"path_trades": str(d / "path_trades.parquet"),
                         "path_trades_sha256": sha_file(d / "path_trades.parquet"),
                         "targets": str(d / "targets.parquet"), "targets_sha256": sha_file(d / "targets.parquet"),
                         "content_sha256": sha_arr(sc, q, side[:L + 1].astype(np.int8))}}
        _jw(rec, d / "manifest.json")
        log(f"targets {name}: {L} rows, {chg} side changes, soft rows {soft_rows}, checks OK")
        out[name] = rec
    return out


# ================================================================================================ 2. data
class Data:
    """Development feature table, eligible rows, targets, change windows, month blocks (CPU side)."""

    def __init__(self, with_holdout: bool = False):
        t0 = time.perf_counter()
        self.grid = dev_grid()
        g = self.grid
        n = g.n
        meta = _j(FEAT_DIR / "meta.json")
        if meta["n_columns"] != 354 or meta["schema"] != "rl-features-2.0" or meta["dev_rows"] != n:
            raise RuntimeError("features2 meta differs from the reference table")
        self.feature_meta = {"path": str(FEAT_DIR), "sha256": meta["sha256"], "x_sha256": meta["x_sha256"],
                             "n_columns": meta["n_columns"], "data_version": meta["data_version"],
                             "trials": [t["trial"] for t in meta["trials"]]}
        self.names = list(meta["columns"])
        with np.load(FEAT_DIR / "features.npz") as z:
            minute = z["minute_start_ns"]
            syn = z["synthetic"].astype(bool)
            X = z["X"]
        if not np.array_equal(minute[:n], g.t_ns):
            raise RuntimeError("feature minutes != Oracle grid minutes")
        self.n_all = int(len(minute))
        if with_holdout:
            self.X = X
            self.minute = minute
        else:
            self.X = np.ascontiguousarray(X[:n])
            self.minute = minute[:n]
            del X
        self.X[np.isinf(self.X)] = np.nan
        self.synthetic = syn
        # eligible decision rows: t in [WARM, n - 2], no repaired minute in rows t - 119 .. t
        cs = np.r_[0, np.cumsum(syn[:n].astype(np.int64))]
        t = np.arange(n)
        lo = np.maximum(t - H_MAX + 1, 0)
        clean = (cs[t + 1] - cs[lo]) == 0
        self.elig = clean & (t >= WARM) & (t <= n - 2) & (t >= H_MAX - 1)
        # targets
        self.q, self.side, self.near, self.trades, self.ref_side, self.tman = {}, {}, {}, {}, {}, {}
        from trilevel_v1.students import teacher as STT
        from trilevel_v1.students.market_only.labels import reference_side
        for name in TEACHERS:
            d = target_dir(name)
            man = _j(d / "manifest.json")
            if man is None:
                raise RuntimeError(f"{name}: run `targets` first")
            if sha_file(d / "targets.parquet") != man["files"]["targets_sha256"]:
                raise RuntimeError(f"{name}: targets differ from their manifest")
            tg = pl.read_parquet(d / "targets.parquet")
            self.q[name] = tg.select("q_flat", "q_long", "q_short").to_numpy().astype(np.float32)
            side = np.r_[tg["side_before"].to_numpy(), tg["side_after"].to_numpy()[-1:]].astype(np.int8)  # 0..n-1
            self.side[name] = side
            ch = np.flatnonzero(side[1:] != side[:-1]) + 1                  # change minutes m (position at open m)
            mark = np.zeros(n + 2 * NEAR + 2, np.int64)
            np.add.at(mark, ch - NEAR + NEAR, 1)
            np.add.at(mark, ch + NEAR + 1 + NEAR, -1)
            cover = np.cumsum(mark)[NEAR:NEAR + n] > 0                      # label minute m covered
            self.near[name] = cover[1:n]                                    # decision row t <-> label minute t + 1
            self.trades[name] = STT._trades_of(pl.read_parquet(d / "path_trades.parquet"))
            self.ref_side[name] = reference_side(g.g, self.trades[name])
            if not np.array_equal(self.ref_side[name][:n], side):
                raise RuntimeError(f"{name}: path side != target side")
            self.tman[name] = man
        self.months = {}
        for mname, (a, b) in cfg()["technical"]["months"].items():
            ms, me = g.row(ns(a)), g.row(ns(b))
            rows = np.arange(n)
            tr = np.flatnonzero(self.elig & (rows + 1 < ms))
            va = np.flatnonzero(self.elig & (rows + 1 >= ms) & (rows + 1 < me))
            self.months[mname] = {"ms": ms, "me": me, "train": tr, "valid": va, "utc": [a, b]}
        self.final_rows = np.flatnonzero(self.elig)
        self._sub = {}
        self.seconds = time.perf_counter() - t0

    def sub(self, mname: str):
        if mname not in self._sub:
            m = self.months[mname]
            self._sub[mname] = self.grid.sub(m["ms"], m["me"])
        return self._sub[mname]

    def counts(self) -> dict:
        out = {"eligible_rows": int(self.elig.sum()), "eligible_rule_dropped_synthetic":
               int(((~self.elig) & (np.arange(self.grid.n) >= WARM) & (np.arange(self.grid.n) <= self.grid.n - 2)).sum()),
               "final_rows": int(len(self.final_rows)), "months": {}}
        for mname, m in self.months.items():
            rec = {"train_rows": int(len(m["train"])), "valid_rows": int(len(m["valid"])),
                   "train_last_label_row": int(m["train"][-1] + 1), "month_rows": [m["ms"], m["me"]],
                   "valid_decision_rows": [int(m["valid"][0]), int(m["valid"][-1])], "teachers": {}}
            for name in TEACHERS:
                nr = self.near[name][m["valid"]]
                sb = self.side[name]
                chs = np.flatnonzero(sb[m["ms"]:m["me"]][1:] != sb[m["ms"]:m["me"]][:-1]) + m["ms"] + 1
                kinds = {"open": 0, "close": 0, "reversal": 0}
                for mm in chs:
                    a, b = int(sb[mm - 1]), int(sb[mm])
                    kinds["open" if a == 0 else "close" if b == 0 else "reversal"] += 1
                rec["teachers"][name] = {"near_rows": int(nr.sum()), "far_rows": int((~nr).sum()),
                                         "changes_in_month": kinds}
            out["months"][mname] = rec
        return out

    def scaler(self, rows: np.ndarray) -> dict:
        from trilevel_v1.students.market_only import prep
        pp = prep.fit(self.X, rows)
        pp["sha"] = prep.sha(pp)
        return pp


class GPUBuffers:
    """Per block: standardised float32 feature rows [0, end) on the device + targets / indices (shared by trials)."""

    def __init__(self, data: Data, device: str = "cuda"):
        import torch
        self.d, self.dev = data, device
        self.q = {nm: torch.from_numpy(data.q[nm]).to(device) for nm in TEACHERS}
        self.blocks = {}
        self.torch = torch

    def block(self, key: str, train_rows: np.ndarray, end: int):
        if key not in self.blocks:
            from trilevel_v1.students.market_only import prep
            torch = self.torch
            pp = self.d.scaler(train_rows)
            Z = torch.from_numpy(prep.apply(self.d.X[:end], pp)).to(self.dev)
            sj = prep.to_json(pp, self.d.names)
            _jw(sj, OUT / "scalers" / f"{key}.json")
            self.blocks[key] = {"Z": Z, "pp": pp, "scaler_sha": pp["sha"], "end": end}
        return self.blocks[key]


# =============================================================================================== 3. model
def build_model(F: int, p: dict):
    import torch.nn as nn

    class MLP2(nn.Module):
        def __init__(self):
            super().__init__()
            layers, d = [], F * int(p["history"])
            for i in range(int(p["n_layers"])):
                act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[p[f"act_{i}"]]
                layers += [nn.Linear(d, int(p["width"])), act(), nn.Dropout(float(p["dropout"]))]
                d = int(p["width"])
            self.body = nn.Sequential(*layers)
            self.head_t221 = nn.Linear(d, 3)
            self.head_t68 = nn.Linear(d, 3)

        def forward(self, x):
            h = self.body(x)
            return self.head_t221(h), self.head_t68(h)

    return MLP2()


def gather(Z, idx, off):
    """(B,) decision rows -> (B, H * F): rows t - H + 1 .. t concatenated, current candle last."""
    B = idx.shape[0]
    return Z[idx[:, None] + off[None, :]].reshape(B, -1)


def soft_ce(logits, q):
    import torch
    return -(q * torch.log_softmax(logits, dim=-1)).sum(-1)


def canon(p: dict) -> dict:
    n = int(p["n_layers"])
    out = {"n_layers": n, "width": int(p["width"]), "dropout": float(p["dropout"]), "history": int(p["history"]),
           "lr": float(p["lr"]), "weight_decay": float(p["weight_decay"])}
    for i in range(n):
        out[f"act_{i}"] = str(p[f"act_{i}"])
    return out


def cfg_id(p: dict) -> str:
    return hashlib.sha256(json.dumps(canon(p), sort_keys=True).encode()).hexdigest()[:16]


def setup_torch():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    return torch


def lr_at(step: int, total: int, warm: int, lr: float) -> float:
    from trilevel_v1.students.market_only.train import lr_at as lr0
    return lr0(step, total, warm, lr, lr * LR_MIN_RATIO)


class Trainer:
    """One model of one block: AdamW, warm-up + cosine over the fixed 15-epoch horizon, epoch checkpoints."""

    def __init__(self, bufs: GPUBuffers, p: dict, seed: int, Z, rows: np.ndarray, ckpt: Path | None):
        torch = setup_torch()
        self.torch, self.bufs, self.p, self.seed, self.Z, self.ckpt = torch, bufs, canon(p), int(seed), Z, ckpt
        dev = bufs.dev
        F = Z.shape[1]
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.model = build_model(F, self.p).to(dev)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"],
                                     betas=(0.9, 0.999), eps=1e-8)
        self.rows = torch.from_numpy(rows.astype(np.int64)).to(dev)
        self.N = len(rows)
        self.spe = math.ceil(self.N / BATCH)
        self.total = MAX_EPOCHS * self.spe
        self.warm = math.ceil(WARMUP_SHARE * self.total)
        H = self.p["history"]
        self.off = torch.arange(-H + 1, 1, device=dev, dtype=torch.int64)
        self.step, self.epoch_done = 0, 0
        self.n_params = int(sum(x.numel() for x in self.model.parameters()))
        self.state = {"history": [], "best_epoch": None, "best_score": None, "since_best": 0, "stopped": False}
        self.best_state = None
        if ckpt is not None and (ckpt / "last.pt").exists():
            self._load(ckpt / "last.pt")

    def _load(self, path: Path):
        torch = self.torch
        ck = torch.load(path, map_location=self.bufs.dev, weights_only=False)
        if ck["cfg"] != self.p or ck["seed"] != self.seed or ck["N"] != self.N:
            raise RuntimeError(f"{path}: checkpoint of different inputs")
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.step, self.epoch_done, self.state = ck["step"], ck["epoch"], ck["state"]
        self.best_state = {k: v.cpu() for k, v in ck["best"].items()} if ck["best"] is not None else None

    def _save(self):
        if self.ckpt is None:
            return
        torch = self.torch
        self.ckpt.mkdir(parents=True, exist_ok=True)
        tmp = self.ckpt / "last.pt.tmp"
        torch.save({"cfg": self.p, "seed": self.seed, "N": self.N, "model": self.model.state_dict(),
                    "opt": self.opt.state_dict(), "step": self.step, "epoch": self.epoch_done, "state": self.state,
                    "best": self.best_state}, tmp)
        os.replace(tmp, self.ckpt / "last.pt")

    def epoch(self, limit_steps: int | None = None) -> dict:
        torch = self.torch
        e = self.epoch_done + 1
        perm = torch.from_numpy(np.random.default_rng([self.seed, e]).permutation(self.N)).to(self.bufs.dev)
        self.model.train()
        qa, qb = self.bufs.q["t221"], self.bufs.q["t68"]
        tot = torch.zeros((), dtype=torch.float64, device=self.bufs.dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        steps = self.spe if limit_steps is None else min(limit_steps, self.spe)
        for b in range(steps):
            idx = self.rows[perm[b * BATCH:(b + 1) * BATCH]]
            la, lb = self.model(gather(self.Z, idx, self.off))
            loss = 0.5 * (soft_ce(la, qa[idx]).mean() + soft_ce(lb, qb[idx]).mean())
            for gr in self.opt.param_groups:
                gr["lr"] = lr_at(self.step, self.total, self.warm, self.p["lr"])
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), CLIP)
            self.opt.step()
            self.step += 1
            tot += loss.detach().double() * idx.shape[0]
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        tl = float(tot.item()) / max(1, min(self.N, steps * BATCH))
        if not math.isfinite(tl):
            raise FloatingPointError("non-finite training loss")
        if limit_steps is None:
            self.epoch_done = e
        return {"epoch": e, "train_soft_ce": tl, "train_s": sec, "steps": steps}

    def logits(self, rows: np.ndarray, Z=None):
        torch = self.torch
        Z = self.Z if Z is None else Z
        self.model.eval()
        r = torch.from_numpy(np.asarray(rows, np.int64)).to(self.bufs.dev)
        A, B = [], []
        with torch.no_grad():
            for i in range(0, len(r), EVAL_BATCH):
                la, lb = self.model(gather(Z, r[i:i + EVAL_BATCH], self.off))
                A.append(la)
                B.append(lb)
        return torch.cat(A), torch.cat(B)


def head_metrics(ce: np.ndarray, near: np.ndarray) -> dict:
    nn_, nf = int(near.sum()), int((~near).sum())
    cn = float(ce[near].mean()) if nn_ else None
    cf = float(ce[~near].mean()) if nf else None
    return {"n_near": nn_, "n_far": nf, "ce_near": cn, "ce_far": cf,
            "score": 0.5 * (cn + cf) if (cn is not None and cf is not None) else None,
            "ce_all": float(ce.mean()), "status": "OK" if (nn_ and nf) else "GROUP_MISSING"}


def eval_month(tr: Trainer, data: Data, mname: str) -> dict:
    torch = tr.torch
    va = data.months[mname]["valid"]
    la, lb = tr.logits(va)
    out = {}
    for name, lg in (("t221", la), ("t68", lb)):
        ce = soft_ce(lg, tr.bufs.q[name][torch.from_numpy(va).to(tr.bufs.dev)]).double().cpu().numpy()
        out[name] = head_metrics(ce, data.near[name][va])
    sc = [out[n]["score"] for n in TEACHERS]
    out["score"] = float(np.mean(sc)) if all(s is not None for s in sc) else None
    return out


def replay_month(tr: Trainer, data: Data, mname: str, pred_path: Path) -> dict:
    """v4 July protocol: decisions on every row of the month's sub-grid from the best-epoch model, each head on its
    own account; J against the teacher's full-development path slice."""
    from trilevel_v1.extopt import student as ST
    from trilevel_v1.students.market_only import evaluate as EV
    torch = tr.torch
    m = data.months[mname]
    ms, me = m["ms"], m["me"]
    hz, g = data.sub(mname)
    if g.equity0 != 10000.0:
        raise ValueError("replay equity0")
    rows = np.arange(g.L, dtype=np.int64)
    la, lb = tr.logits(rows + ms)
    sa, sb = torch.softmax(la, -1).cpu().numpy(), torch.softmax(lb, -1).cpu().numpy()
    sides = {"t221": CLASS_SIDE[sa.argmax(1)], "t68": CLASS_SIDE[sb.argmax(1)]}
    _pw(pl.DataFrame({"decision_row": rows + ms, "p_t221_flat": sa[:, 0], "p_t221_long": sa[:, 1],
                      "p_t221_short": sa[:, 2], "p_t68_flat": sb[:, 0], "p_t68_long": sb[:, 1],
                      "p_t68_short": sb[:, 2], "side_t221": sides["t221"], "side_t68": sides["t68"]}), pred_path)
    bg = ST.BlockGrids(data.grid, {"hz": hz, "g": g}, ms, me)
    out = {"prediction": str(pred_path), "prediction_sha256": sha_file(pred_path)}
    for name in TEACHERS:
        res = EV.evaluate_prediction(bg, "valid", rows, sides[name], data.ref_side[name][ms:me], f"mlp_{mname}_{name}")
        if not res["checks"]["ok"]:
            raise RuntimeError(f"replay checks failed {mname} {name}")
        ec = res["economics"]
        out[name] = {"J": res["metrics"]["J"], "L_position": res["metrics"]["L_position"],
                     "F1_TOL5": res["metrics"].get("F1_TOL5"), "accuracy": res["metrics"]["accuracy"],
                     "J_executed": res["metrics_executed"]["J"],
                     **{k: ec[k] for k in ("pnl_usdc", "equity_final", "fees", "funding", "turnover_usdc", "openings",
                                           "closes_real", "reversals", "trades", "exposure_share_minutes",
                                           "max_drawdown_close", "open_side_at_end")},
                     "log_equity_ratio": math.log(ec["equity_final"] / g.equity0) if ec["equity_final"] > 0 else None,
                     "booking_vs_kernel_rel": res["checks"]["booking_vs_kernel_rel"]}
    return out


def run_block(data: Data, bufs: GPUBuffers, p: dict, seed: int, mname: str, log=log) -> dict:
    """Train from scratch on the history before the month, choose the epoch by the month score, replay."""
    torch = setup_torch()
    cid = cfg_id(p)
    d = OUT / "runs" / cid / f"s{seed}" / mname
    res = _j(d / "result.json")
    if res and res.get("complete"):
        return res
    m = data.months[mname]
    blk = bufs.block(mname, m["train"], m["me"])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tr = Trainer(bufs, p, seed, blk["Z"], m["train"], d / "ckpt")
    while not tr.state["stopped"] and tr.epoch_done < MAX_EPOCHS:
        e = tr.epoch()
        t1 = time.perf_counter()
        ev = eval_month(tr, data, mname)
        e.update(eval_s=time.perf_counter() - t1, valid=ev)
        st = tr.state
        st["history"].append(e)
        if ev["score"] is None:
            raise RuntimeError(f"{cid} {mname}: a change group is missing; score undefined")
        if st["best_score"] is None or ev["score"] < st["best_score"]:
            st["best_score"], st["best_epoch"], st["since_best"] = ev["score"], e["epoch"], 0
            tr.best_state = {k: v.detach().cpu().clone() for k, v in tr.model.state_dict().items()}
        else:
            st["since_best"] += 1
            if st["since_best"] >= PATIENCE:
                st["stopped"] = True
        tr._save()
        log(f"  {cid} s{seed} {mname} ep {e['epoch']}: train {e['train_soft_ce']:.5f} score {ev['score']:.5f} "
            f"(t221 {ev['t221']['score']:.4f} / t68 {ev['t68']['score']:.4f}) best {st['best_epoch']} "
            f"[{e['train_s']:.1f}s]")
    tr.model.load_state_dict({k: v.to(bufs.dev) for k, v in tr.best_state.items()})
    best = tr.state["history"][tr.state["best_epoch"] - 1]
    t2 = time.perf_counter()
    rp = replay_month(tr, data, mname, d / "prediction.parquet")
    res = {"cfg_id": cid, "params": canon(p), "seed": seed, "month": mname, "month_utc": m["utc"],
           "train_rows": int(len(m["train"])), "valid_rows": int(len(m["valid"])), "scaler_sha": blk["scaler_sha"],
           "n_params": tr.n_params, "epochs_run": tr.epoch_done, "best_epoch": tr.state["best_epoch"],
           "score": tr.state["best_score"], "valid": best["valid"], "replay": rp,
           "curve": [{"epoch": h["epoch"], "train_soft_ce": h["train_soft_ce"], "score": h["valid"]["score"],
                      "train_s": h["train_s"]} for h in tr.state["history"]],
           "train_s": float(sum(h["train_s"] for h in tr.state["history"])), "replay_s": time.perf_counter() - t2,
           "wall_s": time.perf_counter() - t0, "peak_vram_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
           "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9, "steps_per_epoch": tr.spe,
           "t": now(), "complete": True}
    _jw(res, d / "result.json")
    del tr
    ck = d / "ckpt" / "last.pt"
    if ck.exists():
        ck.unlink()                       # the block result + prediction remain; the checkpoint was a resume buffer
    torch.cuda.empty_cache()
    return res


def run_config(data, bufs, p, seed, log=log) -> dict:
    blocks = {mn: run_block(data, bufs, p, seed, mn, log) for mn in data.months}
    heads = [blocks[mn]["valid"][nm]["score"] for mn in blocks for nm in TEACHERS]
    return {"cfg_id": cfg_id(p), "params": canon(p), "seed": seed, "value": float(np.mean(heads)),
            "blocks": {mn: {"score": b["score"], "best_epoch": b["best_epoch"]} for mn, b in blocks.items()}}


# =============================================================================================== 4. study
def suggest(t) -> dict:
    n = t.suggest_int("n_layers", 1, 7)
    p = {"n_layers": n, "width": t.suggest_int("width", 16, 1024)}
    for i in range(n):
        p[f"act_{i}"] = t.suggest_categorical(f"act_{i}", list(ACTS))
    p["dropout"] = t.suggest_float("dropout", 0.0, 0.30)
    p["history"] = t.suggest_int("history", 1, 120)
    p["lr"] = t.suggest_float("lr", 1e-4, 3e-3, log=True)
    p["weight_decay"] = t.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    return p


def plan() -> dict:
    pl_ = _j(OUT / "plan.json")
    cur = {"config_sha256": cfg_sha(), "features_sha256": _j(FEAT_DIR / "meta.json")["sha256"],
           "targets": {nm: _j(target_dir(nm) / "manifest.json")["files"]["content_sha256"] for nm in TEACHERS},
           "code": {"mlp_oracle.py": sha_file(Path(__file__))}}
    if pl_ is None:
        pl_ = dict(cur, t=now(), note="frozen before the first trial")
        _jw(pl_, OUT / "plan.json")
    elif {k: pl_[k] for k in ("config_sha256", "features_sha256", "targets")} != \
            {k: cur[k] for k in ("config_sha256", "features_sha256", "targets")}:
        raise RuntimeError("plan inputs changed (config / features / targets)")
    return pl_


def storage() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(OUT / 'optuna.db').as_posix()}"


def ledger_add(rec: dict) -> None:
    led = _j(OUT / "ledger.json") or {"schema": "rl-mlp-oracle-ledger-1.0", "trials": []}
    led["trials"] = [t for t in led["trials"] if t["number"] != rec["number"]] + [rec]
    led["trials"].sort(key=lambda t: t["number"])
    _jw(led, OUT / "ledger.json")


def study(log=log) -> dict:
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    plan()
    data = Data()
    bufs = GPUBuffers(data)
    _jw({"t": now(), **data.counts(), "feature_meta": data.feature_meta}, OUT / "data_counts.json")
    name, st = "rl_mlp_oracle_v1", storage()
    optuna.create_study(study_name=name, storage=st, direction="minimize", load_if_exists=True)
    total = N_RANDOM + N_TPE
    while True:
        s0 = optuna.load_study(study_name=name, storage=st)
        trials = s0.get_trials(deepcopy=False)
        done = [t for t in trials if t.state == TrialState.COMPLETE]
        if len(done) >= total:
            break
        run = [t for t in trials if t.state == TrialState.RUNNING]
        if run:
            number, p = run[0].number, dict(run[0].params)
            s = s0
            log(f"resume trial {number}")
        else:
            k = len(trials)
            s = optuna.load_study(study_name=name, storage=st,
                                  sampler=optuna.samplers.TPESampler(n_startup_trials=N_RANDOM, seed=SEED0 + k))
            ot = s.ask()
            p = suggest(ot)
            number = ot.number
        phase = "random" if number < N_RANDOM else "tpe"
        log(f"trial {number} ({phase}) {json.dumps(canon(p))}")
        t0 = time.perf_counter()
        r = run_config(data, bufs, p, SEED0, log)
        s.tell(number, r["value"])
        ledger_add({"number": number, "phase": phase, "sampler_seed": SEED0 + number, **r,
                    "wall_s": time.perf_counter() - t0, "t": now()})
        log(f"trial {number}: value {r['value']:.6f} ({time.perf_counter() - t0:.0f}s)")
    return _j(OUT / "ledger.json")


def finalists(log=log) -> dict:
    plan()
    led = _j(OUT / "ledger.json")
    tr = [t for t in led["trials"]]
    if len(tr) < N_RANDOM + N_TPE:
        raise RuntimeError("study not finished")
    top = sorted(tr, key=lambda t: (t["value"], t["number"]))[:N_FINALISTS]
    data = Data()
    bufs = GPUBuffers(data)
    rows = []
    for t in top:
        per = {SEED0: t["value"]}
        eps = [t["blocks"][mn]["best_epoch"] for mn in data.months]
        for sd in EXTRA_SEEDS:
            log(f"finalist trial {t['number']} seed {sd}")
            r = run_config(data, bufs, t["params"], sd, log)
            per[sd] = r["value"]
            eps += [r["blocks"][mn]["best_epoch"] for mn in data.months]
        rows.append({"number": t["number"], "cfg_id": t["cfg_id"], "params": t["params"],
                     "values": {str(k): v for k, v in per.items()}, "mean3": float(np.mean(list(per.values()))),
                     "best_epochs_9": eps})
    win = sorted(rows, key=lambda r: (r["mean3"], r["number"]))[0]
    out = {"t": now(), "finalists": rows, "winner": win["number"], "winner_cfg_id": win["cfg_id"],
           "final_epochs": int(np.median(win["best_epochs_9"])), "rule": "mean of the 50/50 metric over seeds 37 / 38 / "
           "39; ties -> earlier trial; final epochs = median of the 9 best epochs"}
    _jw(out, OUT / "finalists.json")
    return out


# =============================================================================================== 5. final + holdout
def final(log=log) -> dict:
    torch = setup_torch()
    plan()
    fin = _j(OUT / "finalists.json")
    win = [r for r in fin["finalists"] if r["number"] == fin["winner"]][0]
    E = int(fin["final_epochs"])
    d = OUT / "final"
    man = _j(d / "manifest.json")
    if man and man.get("complete"):
        return man
    data = Data()
    bufs = GPUBuffers(data)
    rows = data.final_rows
    blk = bufs.block("final_dev", rows, data.grid.n)
    tr = Trainer(bufs, win["params"], SEED0, blk["Z"], rows, d / "ckpt")
    hist = list(tr.state["history"])
    while tr.epoch_done < E:
        e = tr.epoch()
        hist.append(e)
        tr.state["history"] = hist
        tr._save()
        log(f"final epoch {e['epoch']}/{E}: train soft CE {e['train_soft_ce']:.5f} ({e['train_s']:.1f}s)")
    wp = d / "weights.pt"
    torch.save({k: v.cpu() for k, v in tr.model.state_dict().items()}, wp)
    from trilevel_v1.students.market_only import prep
    _jw(prep.to_json(blk["pp"], data.names), d / "scaler.json")
    _jw({"params": win["params"], "cfg_id": win["cfg_id"], "trial": win["number"], "seed": SEED0, "epochs": E,
         "lr_horizon_epochs": MAX_EPOCHS, "columns": data.names, "heads": {"head_t221": "t221", "head_t68": "t68"},
         "classes": ["FLAT", "LONG", "SHORT"], "input": "rows t - H + 1 .. t concatenated, current last"},
        d / "config.json")
    man = {"t": now(), "weights": str(wp), "weights_sha256": sha_file(wp), "scaler": str(d / "scaler.json"),
           "scaler_sha256": sha_file(d / "scaler.json"), "config": str(d / "config.json"),
           "config_sha256": sha_file(d / "config.json"), "training_rows": int(len(rows)),
           "training_rows_range": [int(rows[0]), int(rows[-1])], "last_label_row": int(rows[-1] + 1),
           "epochs": E, "curve": hist, "n_params": tr.n_params, "holdout_read": False, "complete": True}
    _jw(man, d / "manifest.json")
    ck = d / "ckpt" / "last.pt"
    if ck.exists():
        ck.unlink()
    return man


def holdout(log=log) -> dict:
    torch = setup_torch()
    from trilevel_v1 import oracle_budget as ob
    from trilevel_v1.market import horizon
    from trilevel_v1.students import common as SC
    from trilevel_v1.students.market_only import evaluate as EV, prep
    d = OUT / "final"
    man = _j(d / "manifest.json")
    for k in ("weights", "scaler", "config"):
        if sha_file(man[k]) != man[f"{k}_sha256"]:
            raise RuntimeError(f"frozen {k} differs from its manifest")
    conf = _j(man["config"])
    data = Data(with_holdout=True)
    m = SC.load_eval_market(EVAL_MARKET_RUN / "eval_market.npz")
    hz = horizon(m)
    g = ob.prepare(hz, terminal="mtm_v2")
    h0 = data.grid.n
    a, b = cfg()["technical"]["holdout"]
    if int(m.t_ns[0]) != ns(a) or int(m.t_ns[-1]) + NS_MIN != ns(b) or g.equity0 != 10000.0:
        raise RuntimeError("holdout grid bounds / equity")
    if not np.array_equal(data.minute[h0:h0 + g.n], m.t_ns):
        raise RuntimeError("holdout feature minutes != holdout market minutes")
    pp = prep.from_json(_j(man["scaler"]))
    Z = torch.from_numpy(prep.apply(data.X[:h0 + g.n], pp)).to("cuda")
    model = build_model(Z.shape[1], conf["params"]).to("cuda")
    model.load_state_dict(torch.load(man["weights"], map_location="cuda"))
    model.eval()
    H = int(conf["params"]["history"])
    off = torch.arange(-H + 1, 1, device="cuda", dtype=torch.int64)
    rows = np.arange(g.L, dtype=np.int64)
    r = torch.from_numpy(rows + h0).to("cuda")
    A, B = [], []
    with torch.no_grad():
        for i in range(0, len(r), EVAL_BATCH):
            la, lb = model(gather(Z, r[i:i + EVAL_BATCH], off))
            A.append(torch.softmax(la, -1))
            B.append(torch.softmax(lb, -1))
    sa, sb = torch.cat(A).cpu().numpy(), torch.cat(B).cpu().numpy()
    sides = {"t221": CLASS_SIDE[sa.argmax(1)], "t68": CLASS_SIDE[sb.argmax(1)]}
    pp_ = d / "holdout_prediction.parquet"
    _pw(pl.DataFrame({"holdout_row": rows, "feature_row": rows + h0, "minute_ns": m.t_ns[rows],
                      "p_t221_flat": sa[:, 0], "p_t221_long": sa[:, 1], "p_t221_short": sa[:, 2],
                      "p_t68_flat": sb[:, 0], "p_t68_long": sb[:, 1], "p_t68_short": sb[:, 2],
                      "side_t221": sides["t221"], "side_t68": sides["t68"]}), pp_)
    psha = sha_file(pp_)
    out = {"t": now(), "holdout_utc": [a, b], "decision_rows": int(g.L), "prediction": str(pp_),
           "prediction_sha256": psha, "frozen": {k: man[f"{k}_sha256"] for k in ("weights", "scaler", "config")},
           "note": "test replay of the frozen model; the holdout was viewed in earlier studies (never blind / "
                   "independent); no Oracle path beyond 2026-08-01 -> J not computed", "heads": {}}
    for name in TEACHERS:
        pred = EV.full_targets(g.n, rows, sides[name])
        ex = EV.execute(g, pred, 0)
        ec = EV.economics(hz, g, ex, 0, f"mlp_holdout_{name}")
        if not ec["checks"]["ok"]:
            raise RuntimeError(f"holdout replay checks failed {name}")
        e = ec["economics"]
        out["heads"][name] = {**{k: e[k] for k in ("pnl_usdc", "pnl_pct", "equity_final", "fees", "funding",
                                                  "turnover_usdc", "openings", "closes_real", "reversals", "trades",
                                                  "exposure_share_minutes", "max_drawdown_close", "open_side_at_end",
                                                  "months")},
                              "log_equity_ratio": math.log(e["equity_final"] / g.equity0) if e["equity_final"] > 0
                              else None, "checks": ec["checks"],
                              "side_share": {s: float((sides[name] == v).mean()) for s, v in
                                             (("FLAT", 0), ("LONG", 1), ("SHORT", -1))}}
        _pw(pl.DataFrame({"entry_idx": ex["trades"]["entry"].astype(np.int64),
                          "exit_idx": ex["trades"]["exit"].astype(np.int64),
                          "side": ex["trades"]["side"].astype(np.int8), "terminal": ex["trades"]["terminal"]}),
            d / f"holdout_trades_{name}.parquet")
        _pw(pl.DataFrame(ec["equity_hourly"]), d / f"holdout_equity_hourly_{name}.parquet")
        log(f"holdout {name}: PnL {e['pnl_usdc']:.2f} USDC, fees {e['fees']:.2f}, trades {e['trades']}")
    if sha_file(pp_) != psha:
        raise RuntimeError("holdout prediction changed during execution")
    _jw(out, d / "holdout.json")
    return out


# =============================================================================================== pilot
def pilot(log=log) -> dict:
    """Short technical trials outside the budget: memory and throughput at the extremes, determinism of steps."""
    torch = setup_torch()
    data = Data()
    bufs = GPUBuffers(data)
    mname = "2026-07"
    m = data.months[mname]
    blk = bufs.block(mname, m["train"], m["me"])
    big = {"n_layers": 7, "width": 1024, "dropout": 0.3, "history": 120, "lr": 3e-3, "weight_decay": 1e-2,
           **{f"act_{i}": ACTS[i % 3] for i in range(7)}}
    mid = {"n_layers": 3, "width": 256, "dropout": 0.1, "history": 60, "lr": 1e-3, "weight_decay": 1e-4,
           **{f"act_{i}": "gelu" for i in range(3)}}
    small = {"n_layers": 1, "width": 16, "dropout": 0.0, "history": 1, "lr": 1e-3, "weight_decay": 1e-4,
             "act_0": "relu"}
    res = {"t": now(), "device": torch.cuda.get_device_name(0), "block": mname,
           "buffers_gb": torch.cuda.memory_allocated() / 1e9, "configs": {}}
    for tag, p in (("big", big), ("mid", mid), ("small", small)):
        torch.cuda.reset_peak_memory_stats()
        tr = Trainer(bufs, p, SEED0, blk["Z"], m["train"], None)
        e1 = tr.epoch(limit_steps=40)                      # warm-up
        e2 = tr.epoch(limit_steps=300)
        t1 = time.perf_counter()
        ev = eval_month(tr, data, mname)
        ev_s = time.perf_counter() - t1
        tr2 = Trainer(bufs, p, SEED0, blk["Z"], m["train"], None)
        e3 = tr2.epoch(limit_steps=40)
        res["configs"][tag] = {"params": p, "n_params": tr.n_params, "ms_per_step": 1000 * e2["train_s"] / e2["steps"],
                               "steps_per_epoch": tr.spe, "est_epoch_s": e2["train_s"] / e2["steps"] * tr.spe,
                               "eval_s": ev_s, "peak_vram_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
                               "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                               "repeat_40_steps_identical_loss": e1["train_soft_ce"] == e3["train_soft_ce"],
                               "loss_40": e1["train_soft_ce"], "score_after_340_steps": ev["score"]}
        log(json.dumps({tag: res["configs"][tag]}, default=str))
        del tr, tr2
        torch.cuda.empty_cache()
    res["counts"] = data.counts()
    _jw(res, OUT / "pilot.json")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.mlp_oracle")
    ap.add_argument("cmd", choices=["targets", "pilot", "study", "finalists", "final", "holdout", "counts"])
    a = ap.parse_args(argv)
    if a.cmd in ("study", "finalists", "final"):
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
    if a.cmd == "targets":
        build_targets()
    elif a.cmd == "counts":
        print(json.dumps(Data().counts(), indent=1))
    else:
        {"pilot": pilot, "study": study, "finalists": finalists, "final": final, "holdout": holdout}[a.cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
