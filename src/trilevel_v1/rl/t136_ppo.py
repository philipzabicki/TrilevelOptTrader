"""A/B pilot: the 87 learned features of t136 (rl_tcn_oracle_v3) in the current PPO (configs/rl_t136_ppo_pilot_v1.json).

    python -m trilevel_v1.rl.t136_ppo vectors              # t136 vectors per seed (once), logits reproduction
    python -m trilevel_v1.rl.t136_ppo check                # integration checks + A / B smoke + pipeline check
    python -m trilevel_v1.rl.t136_ppo freeze               # plan.json (config, code, vectors, segments)
    python -m trilevel_v1.rl.t136_ppo train [--worker k/n] # 6 trainings (A / B x 37 / 38 / 39) + replays
    python -m trilevel_v1.rl.t136_ppo report

PPO = s00 of rl_window_hpo_v2 as run in the arch study (hpo_run.train_and_eval with hpo_v2.cfg()). The only change is
the feature table the networks read: 354 standardised PPO columns (jul scaler) + 87 columns (A zeros, B t136 vectors
of the paired seed). The row index of an observation is unchanged (last features2 row available at t_obs - obs_delay),
so the t136 vector of row r is the TCN output for rows [r-1, r]. Training range = the jul block (fragments ending at or
before 2026-07-01); replays: jul (main), feb / apr (diagnostics: seen in training) with the training table.
Development only: the 87 columns are NaN on holdout rows (never read).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD
from . import hpo_run as R
from . import hpo_v2 as V2

CFG = Path("configs/rl_t136_ppo_pilot_v1.json")
OUT = rldata.RL_ROOT / "runs" / "t136_ppo_pilot_v1"
REPORT = Path("reports/rl_t136_ppo_pilot_v1")
MLP6 = rldata.WT_ROOT.parent / "TrilevelOptTrader-mlp6"
T136_RUN = MLP6 / "data" / "rl" / "runs" / "tcn_oracle_v3"
T136_CID = "124a8e8463f67c33"
T136_BLOCK = "2026-07"
SEEDS = (37, 38, 39)
VARIANTS = ("A", "B")
TRAIN_BLOCK = "jul"
TARGET = 98
CKPTS = [12, 25, 49, 98]
DIAG = {"feb": [49, 98], "apr": [49, 98]}
EXTRA = 87
ARCH_S00 = rldata.RL_ROOT / "runs" / "arch_study_v1" / "ppo" / "runs" / "s00"
_j, _jw, _sha_file = R._j, R._jw, R._sha_file


def _jo(p):
    return _j(p) if Path(p).exists() else None
_CUR: dict = {}


def cfg() -> dict:
    return V2.cfg()


def pcfg() -> dict:
    return _j(CFG)


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def ns(s: str) -> int:
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) * rldata.NS


def sha_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha_state(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def s00_params() -> dict:
    return _j(V2.V2 / "runs" / "s00" / "feb_s37" / "run.json")["params"]


def params(variant: str) -> dict:
    """s00 params + the extra-input tag (stored in run.json and the checkpoints; ignored by the network builder)."""
    p = dict(s00_params())
    if variant != "none":
        p["extra_input"] = {"A": "t136_zeros_87", "B": "t136_last_block_87"}[variant]
    return p


# ============================================================================================ t136 model (copy)
def t136_canon(p: dict) -> dict:
    return p   # the checkpoint stores the canonical form of tcn_oracle2.canon


def build_t136(F: int, c: dict):
    """tcn_oracle2.build_model(F, p, trim=True) (mlp6 worktree), copied: same modules, same order of operations.
    Checked against the original code by `check` (reference forward through the mlp6 package)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    d = c["d_model"]
    act_cls = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}
    spans = [(b["kernel"] - 1) * b["dilation"] for b in c["blocks"]]
    n_out = [min(c["window"], 1 + sum(spans[i + 1:])) for i in range(len(spans))]

    class Block(nn.Module):
        def __init__(self, b):
            super().__init__()
            self.span = (b["kernel"] - 1) * b["dilation"]
            self.ln = nn.LayerNorm(d) if c["layer_norm"] else None
            self.dw = nn.Conv1d(d, d, b["kernel"], dilation=b["dilation"], groups=d)
            self.pw = nn.Conv1d(d, d, 1)
            self.act = act_cls[c["act"]]()
            self.drop = nn.Dropout(c["dropout"]) if c["dropout"] > 0.0 else nn.Identity()

        def forward(self, x, n_out: int):
            T = x.shape[2]
            need = n_out + self.span
            y = x[:, :, max(0, T - need):]
            if self.ln is not None:
                y = self.ln(y.transpose(1, 2)).transpose(1, 2)
            if need > y.shape[2]:
                y = Fn.pad(y, (need - y.shape[2], 0))
            y = self.drop(self.act(self.pw(self.dw(y))))
            return x[:, :, T - n_out:] + y

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.window = c["window"]
            self.direct_skip = c["direct_skip"]
            self.n_out = n_out
            self.proj = nn.Linear(F, d)
            self.blocks = nn.ModuleList([Block(b) for b in c["blocks"]])
            layers, din = [], (2 * d if c["direct_skip"] else d)
            for w in c["head_widths"]:
                layers += [nn.Linear(din, w), act_cls[c["head_act"]]()]
                if c["head_dropout"] > 0.0:
                    layers.append(nn.Dropout(c["head_dropout"]))
                din = w
            layers.append(nn.Linear(din, 3))
            self.head = nn.Sequential(*layers)

        def tcn(self, x):
            B = x.shape[0]
            z = self.proj(x.reshape(B, self.window, -1))
            h = z.transpose(1, 2)
            for b, n in zip(self.blocks, self.n_out):
                h = b(h, n)
            return z, h

        def last_block(self, x):                       # the 87 values of the decision row (newest position)
            return self.tcn(x)[1][:, :, -1]

        def forward(self, x):
            z, h = self.tcn(x)
            r = h[:, :, -1]
            if self.direct_skip:
                r = torch.cat([r, z[:, -1, :]], dim=1)
            return [self.head(r)]

    return TCN()


@contextlib.contextmanager
def t136_numerics():
    """Numerics of the t136 training (mlp_oracle.setup_torch); restored afterwards."""
    import torch
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
           torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled(),
           torch.backends.cudnn.benchmark)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    try:
        yield torch
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old[0], old[1]
        torch.set_float32_matmul_precision(old[2])
        torch.use_deterministic_algorithms(old[3])
        torch.backends.cudnn.benchmark = old[4]


def t136_dir(seed: int) -> Path:
    return T136_RUN / "runs" / T136_CID / T136_BLOCK / f"s{seed}"


def load_t136(seed: int, device="cuda"):
    import torch
    d = t136_dir(seed)
    res = _j(d / "result.json")
    if _sha_file(d / "ckpt.pt") != res["weights_sha256"]:
        raise RuntimeError(f"t136 s{seed}: ckpt.pt sha differs from result.json")
    ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
    if (ck["cfg_id"], ck["block"], ck["seed"]) != (T136_CID, T136_BLOCK, seed):
        raise RuntimeError(f"t136 s{seed}: checkpoint of different inputs")
    model = build_t136(354, ck["params"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    for x in model.parameters():
        x.requires_grad_(False)
    return model, ck, res


def features_dev():
    """features2 (the PPO FeatureSource) and its development row count; must be the table t136 was trained on."""
    fs = R.feature_source()
    if fs.meta["sha256"] != _j(T136_RUN / "plan.json")["features_sha256"]:
        raise RuntimeError("features2 differs from the table of rl_tcn_oracle_v3")
    n = int(fs.meta["dev_rows"])
    if int(fs.minute[n - 1]) + 60 * rldata.NS != ns("2026-08-01T00:00:00Z"):
        raise RuntimeError("dev_rows does not end at the holdout start")
    return fs, n


def t136_scaler(fs, n: int) -> dict:
    """Stored 2026-07 scaler of tcn_oracle_v3, refitted on its rows (eligible rows, label minute before 2026-07-01:
    t >= 43200, t <= n - 2, t + 1 < row(2026-07-01)) and compared."""
    from trilevel_v1.students.market_only import prep
    st = _j(T136_RUN / "scalers" / f"{T136_BLOCK}.json")
    if st["columns"] != fs.names:
        raise RuntimeError("t136 scaler column order != features2 column order")
    ms = int(np.searchsorted(fs.minute[:n], ns("2026-07-01T00:00:00Z")))
    t = np.arange(n)
    rows = np.flatnonzero((t >= 43200) & (t <= n - 2) & (t + 1 < ms))
    X = np.array(fs.X[:n])
    X[np.isinf(X)] = np.nan
    pp = prep.fit(X, rows)
    if prep.sha(pp) != st["sha"] or pp["n_rows"] != st["n_rows"]:
        raise RuntimeError(f"refitted t136 scaler {prep.sha(pp)} / {pp['n_rows']} != stored {st['sha']} / {st['n_rows']}")
    out = prep.from_json(st)
    out["sha"] = st["sha"]
    return out


def t136_Z(fs, n: int, pp: dict, X=None) -> np.ndarray:
    from trilevel_v1.students.market_only import prep
    X = np.array(fs.X[:n]) if X is None else np.array(X)
    X[np.isinf(X)] = np.nan
    return prep.apply(X, pp)


def t136_vectors(model, Z, rows: np.ndarray, batch: int):
    """(vectors [len(rows), 87], logits [len(rows), 3]) for decision rows (window rows r-1, r), float32, no grad."""
    import torch
    with t136_numerics():
        Zg = torch.from_numpy(np.ascontiguousarray(Z, np.float32)).cuda()
        off = torch.arange(-model.window + 1, 1, device="cuda", dtype=torch.int64)
        r = torch.from_numpy(np.asarray(rows, np.int64)).cuda()
        vs, ls = [], []
        with torch.no_grad():
            for i in range(0, len(r), batch):
                idx = r[i:i + batch]
                x = Zg[idx[:, None] + off[None, :]].reshape(idx.shape[0], -1)       # mlp_oracle.gather
                z, h = model.tcn(x)
                v = h[:, :, -1]
                vs.append(v.cpu())
                ls.append(model.head(v).double().cpu())
        del Zg
    return torch.cat(vs).numpy().astype(np.float32), torch.cat(ls).numpy()


def vec_path(seed: int) -> Path:
    return OUT / "t136_vectors" / f"s{seed}.npz"


def vectors(log=print) -> dict:
    """Vectors of every development row 1 .. n-1 per seed (once), head logits checked against the stored ones."""
    fs, n = features_dev()
    pp = t136_scaler(fs, n)
    Z = t136_Z(fs, n, pp)
    rec = _jo(OUT / "vectors.json") or {"seeds": {}}
    for s in SEEDS:
        if str(s) in rec["seeds"] and vec_path(s).exists() and _sha_file(vec_path(s)) == rec["seeds"][str(s)]["file_sha256"]:
            continue
        model, ck, res = load_t136(s)
        rows = np.arange(1, n, dtype=np.int64)
        v, lg = t136_vectors(model, Z, rows, int(res["eval_batch"]))
        V = np.full((n, EXTRA), np.nan, np.float32)
        V[1:] = v
        L = np.full((n, 3), np.nan, np.float32)
        L[1:] = lg.astype(np.float32)
        d = t136_dir(s)
        with np.load(d / "valid_logits.npz") as z:
            vrows, vl = z["rows"], z["logits"]
        import polars as pl
        jp = pl.read_parquet(d / "july_prediction.parquet")
        jl = jp.select("logit_flat", "logit_long", "logit_short").to_numpy()
        jrows = jp["decision_row"].to_numpy()
        chk = {"valid_rows": int(len(vrows)), "valid_logits_equal": bool(np.array_equal(L[vrows], vl)),
               "valid_max_abs_diff": float(np.abs(L[vrows].astype(np.float64) - vl).max()),
               "july_rows": int(len(jrows)), "july_logits_equal": bool(np.array_equal(L[jrows], jl)),
               "july_max_abs_diff": float(np.abs(L[jrows].astype(np.float64) - jl).max())}
        # recomputation of a slice: bitwise equal (same batch shapes)
        v2, _ = t136_vectors(model, Z, rows[:3 * int(res["eval_batch"])], int(res["eval_batch"]))
        chk["recompute_bitwise_equal"] = bool(np.array_equal(v2, v[:len(v2)]))
        if not (chk["valid_logits_equal"] and chk["july_logits_equal"] and chk["recompute_bitwise_equal"]):
            raise RuntimeError(f"t136 s{s}: stored logits not reproduced: {chk}")
        vec_path(s).parent.mkdir(parents=True, exist_ok=True)
        tmp = vec_path(s).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, V=V)
        os.replace(tmp, vec_path(s))
        fin = V[1:]
        rec["seeds"][str(s)] = {
            "checkpoint": str(d / "ckpt.pt"), "checkpoint_sha256": res["weights_sha256"], "best": ck["best"],
            "params": ck["params"], "scaler_sha": pp["sha"], "eval_batch": int(res["eval_batch"]),
            "rows": [1, n - 1], "dev_rows": n, "V_sha256": sha_arr(V), "file_sha256": _sha_file(vec_path(s)),
            "checks": chk, "stats": {"mean": float(fin.mean()), "std": float(fin.std()), "min": float(fin.min()),
                                     "max": float(fin.max()), "abs_p99": float(np.quantile(np.abs(fin), 0.99)),
                                     "per_dim_std_min": float(fin.std(0).min()), "per_dim_std_max": float(fin.std(0).max())},
            "t": now()}
        _jw(rec, OUT / "vectors.json")
        log(json.dumps({"seed": s, **chk, "V_sha256": rec["seeds"][str(s)]["V_sha256"][:16]}))
        del model
    return rec


def load_vectors(seed: int) -> np.ndarray:
    rec = _j(OUT / "vectors.json")["seeds"][str(seed)]
    with np.load(vec_path(seed)) as z:
        V = z["V"]
    if sha_arr(V) != rec["V_sha256"]:
        raise RuntimeError(f"t136 vectors s{seed}: sha differs from vectors.json")
    return V


# ======================================================================================== PPO feature table
class AugSource:
    """FeatureSource view with 354 + 87 columns (rows / availability unchanged)."""

    def __init__(self, fs, tag: str, extra_sha: str | None):
        self.fs, self.minute, self.avail, self.synthetic = fs, fs.minute, fs.avail, fs.synthetic
        self.F = fs.F + (EXTRA if extra_sha is not None else 0)
        self.names = list(fs.names) + ([f"t136_h{i:02d}" for i in range(EXTRA)] if extra_sha is not None else [])
        self.meta = dict(fs.meta)
        if extra_sha is not None:
            self.meta["sha256"] = hashlib.sha256((fs.meta["sha256"] + tag + extra_sha).encode()).hexdigest()
            self.meta["extra"] = {"tag": tag, "sha256": extra_sha}

    def rows(self, t_obs):
        return self.fs.rows(t_obs)


def build_table(variant: str, seed: int):
    """(AugSource, table on the device, info): jul scaler of the base pilot + the 87 columns of the variant."""
    import torch
    fs = R.feature_source()
    c = cfg()
    pp = fs.fit_scaler(*HD.scaler_range(c, TRAIN_BLOCK))
    Xs = fs.standardised(pp)
    info = {"scaler_sha": pp["sha"], "scaler_range_utc": pp["range_utc"], "variant": variant, "seed": seed}
    if variant == "none":
        return AugSource(fs, "none", None), torch.from_numpy(Xs).to(R.device()), info
    n = int(fs.meta["dev_rows"])
    E = np.full((Xs.shape[0], EXTRA), np.nan, np.float32)
    if variant == "A":
        E[1:n] = 0.0
    else:
        E[:n] = load_vectors(seed)
    info["extra_sha256"] = sha_arr(E)
    X = np.ascontiguousarray(np.concatenate([Xs, E], 1), np.float32)
    return AugSource(fs, f"{variant}{seed}", info["extra_sha256"]), torch.from_numpy(X).to(R.device()), info


def _block_table(cfg_, block):
    """hpo_run.block_table replacement: the table of the current run (its training table for every replay)."""
    key = (_CUR["variant"], _CUR["seed"])
    if R._FEAT.get("t136_key") != key:
        import torch
        R._FEAT.pop("X", None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        fs, X, info = build_table(*key)
        R._FEAT.update({"t136_key": key, "t136_fs": fs, "X": X, "scaler_sha": info["scaler_sha"], "t136_info": info,
                        "block": None})
    return R._FEAT["t136_fs"], R._FEAT["X"]


def _closes_wrapper():
    """hpo_eval.summarise_segment + closes (non-zero -> zero position after a step, reversals counted apart)."""
    from . import hpo_eval as EV
    if getattr(EV, "_t136_wrapped", False):
        return
    orig = EV.summarise_segment

    def summarise(rec, env_cfg, seg):
        pos = rec["pos_after"].copy()
        term = rec["terminated"].astype(bool).any(1)
        last = np.where(term, rec["terminated"].astype(bool).argmax(1), pos.shape[1] - 1)
        out = orig(rec, env_cfg, seg)
        for i, r in enumerate(out["per_policy"]):
            p = np.concatenate([[0.0], pos[i, :last[i] + 1]])
            r["closes"] = int(((p[:-1] != 0) & (p[1:] == 0)).sum())
            r["opens_from_flat"] = int(((p[:-1] == 0) & (p[1:] != 0)).sum())
        return out

    EV.summarise_segment = summarise
    EV._t136_wrapped = True


def _plan() -> dict:
    """hpo_run.plan replacement: the pilot plan once frozen; before (check stage) only the base precision."""
    p = OUT / "plan.json"
    return _j(p) if p.exists() else {"precision": _j(V2.V2 / "plan.json")["precision"]}


def activate() -> None:
    R.STUDY = OUT
    R.block_table = _block_table
    R.plan = _plan
    _closes_wrapper()


def rd(variant: str, seed: int) -> Path:
    return OUT / "runs" / variant / f"{TRAIN_BLOCK}_s{seed}"


def run(variant: str, seed: int, log=print) -> dict:
    activate()
    _CUR.update(variant=variant, seed=seed)
    d = rd(variant, seed)
    c = cfg()
    rec = R.train_and_eval(c, params(variant), TRAIN_BLOCK, seed, d, TARGET, CKPTS, log=log)
    for b, its in DIAG.items():
        for it in its:
            key = f"{b}:{it}"
            if key in rec["evals"]:
                continue
            path = d / rec["checkpoints"][str(it)]["path"]
            rec["evals"][key] = R.evaluate_ckpt(c, b, path, "central", d / f"eval_{b}_{it:04d}_central.npz")
            _jw(rec, d / "run.json")
            log(json.dumps({"run": f"{variant}/{seed}", "replay": key, "score": rec["evals"][key]["score"],
                            "pnl_usd": rec["evals"][key]["pnl_usd"]}))
    rec["table"] = R._FEAT.get("t136_info")
    _jw(rec, d / "run.json")
    return rec


def tasks() -> list[tuple[str, int]]:
    return [(v, s) for s in SEEDS for v in VARIANTS]


def train(worker: str | None = None, log=print) -> None:
    if not (OUT / "plan.json").exists():
        raise RuntimeError("plan.json missing: run check and freeze first")
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, (v, s) in enumerate(tasks()):
        if i % n == k:
            log(json.dumps({"task": i, "variant": v, "seed": s, "t": now()}))
            run(v, s, log=log)


# ================================================================================================= checks
def _two_minutes():
    return [ns(x) for x in pcfg()["research_parameters"]["two_minutes"]]


def _ppo_obs_rows(times, env_cfg, fs):
    """Engine observations at the given decision times (fragment eval_jul_1), feature rows of the PPO Obs."""
    import hlsim
    from . import env as E
    from . import hpo_eval as EV
    from .hpo_train import Obs
    seg = next(s for s in HD.segments(cfg(), "jul") if HD.utc(s["start"]).timestamp() * rldata.NS <= times[0]
               < HD.utc(s["end"]).timestamp() * rldata.NS)
    ecfg = EV.segment_env_cfg(cfg(), seg, "central")
    ecfg["episode_len_ms"] = 10 * 60_000.0      # short probe episode: only the first observation is read
    market, _ = E.make_market(seg["name"])
    core = hlsim.HlEnv(market, ecfg, len(times), 2)
    out = core.reset_at([int(t) for t in times])
    obs = Obs(ecfg, fs, R.device())
    return obs.td(out), out, seg


def _tol_ok(a, ref) -> tuple[bool, float]:
    a, ref = np.asarray(a, np.float64), np.asarray(ref, np.float64)
    d = np.abs(a - ref)
    return bool((d <= 1e-5 * np.maximum(1.0, np.abs(ref))).all()), float(d.max())


def check(log=print) -> dict:
    import torch
    activate()
    out = {"t": now()}
    fs, n = features_dev()
    pp = t136_scaler(fs, n)
    Z = t136_Z(fs, n, pp)
    vrec = _j(OUT / "vectors.json")
    out["vectors_reproduction"] = {s: vrec["seeds"][str(s)]["checks"] for s in SEEDS}
    times = _two_minutes()
    # 1. vector PPO actually receives (input of the actor network's first layer) vs the unmodified t136 forward
    res1 = {}
    for s in SEEDS:
        _CUR.update(variant="B", seed=s)
        afs, X = _block_table(cfg(), TRAIN_BLOCK)
        td, eng, seg = _ppo_obs_rows(times, HD.env_config(cfg())["env"], afs)
        from . import hpo_models as HM
        from .hpo_train import load_eval_actor
        torch.manual_seed(s)
        env_cfg = HD.env_config(cfg())["env"]
        A = 2 + 2 * len(env_cfg["size_fracs"])
        dims = (A, len(env_cfg["leverages"]), 2 + len(env_cfg["sl_bps"]), 2 + len(env_cfg["tp_bps"]))
        actor, critic, holder = HM.build(params("B"), afs.F, *dims, HM.FeatureWindow(X), R.device())
        net = next(m for m in actor.modules() if isinstance(m, HM.Net))
        got = {}
        hk = net.mlp[0].register_forward_pre_hook(lambda m, a: got.__setitem__("x", a[0].detach().float().cpu()))
        with torch.no_grad():
            actor(td.clone(False))
        hk.remove()
        rows = td["feat_idx"].cpu().numpy()
        recv = got["x"][:, fs.F:fs.F + EXTRA].numpy()
        ref_f = OUT / "check" / f"reference_s{s}.npz"
        ref_f.parent.mkdir(parents=True, exist_ok=True)
        envr = {**os.environ, "PYTHONPATH": str(MLP6 / "src"), "PYTHONIOENCODING": "utf-8"}
        cmd = [sys.executable, "-u", str(Path("scripts/rl_t136_reference_forward.py").resolve()),
               "--ckpt", str(t136_dir(s) / "ckpt.pt"), "--scaler", str(T136_RUN / "scalers" / f"{T136_BLOCK}.json"),
               "--features", str(rldata.RL_ROOT / "features2" / "features.npz"),
               "--rows", ",".join(str(int(r)) for r in rows), "--out", str(ref_f)]
        pr = subprocess.run(cmd, env=envr, capture_output=True, text=True, cwd=str(MLP6))
        if pr.returncode != 0:
            raise RuntimeError(f"reference forward failed: {pr.stderr[-2000:]}")
        with np.load(ref_f) as z:
            ref, ref_rows, pkg = z["vec"], z["rows"], str(z["package"])
        if "TrilevelOptTrader-mlp6" not in pkg or not np.array_equal(ref_rows, rows):
            raise RuntimeError(f"reference ran from {pkg} / rows {ref_rows}")
        model, ck, rs = load_t136(s)
        V = load_vectors(s)
        single = np.concatenate([t136_vectors(model, Z, rows[i:i + 1], 1)[0] for i in range(len(rows))])
        ok_r, d_r = _tol_ok(recv, ref)
        ok_s, d_s = _tol_ok(V[rows], single)
        rng = np.random.default_rng(s)
        rr = np.sort(rng.choice(np.arange(43200, n - 1), 64, replace=False))
        single64 = np.concatenate([t136_vectors(model, Z, rr[i:i + 1], 1)[0] for i in range(len(rr))])
        ok64, d64 = _tol_ok(V[rr], single64)
        acc_cols = got["x"][:, X.shape[1]:].numpy()
        res1[s] = {"decision_times_utc": pcfg()["research_parameters"]["two_minutes"],
                   "engine_t_ns": [int(x) for x in eng["t"]], "obs_delay_ms": env_cfg["obs_delay_ms"],
                   "feature_rows": rows.tolist(),
                   "row_minute_start_utc": [dt.datetime.fromtimestamp(int(fs.minute[r]) / 1e9, dt.timezone.utc).isoformat()
                                            for r in rows],
                   "row_available_utc": [dt.datetime.fromtimestamp(int(fs.avail[r]) / 1e9, dt.timezone.utc).isoformat()
                                         for r in rows],
                   "t136_window_rows": [[int(r) - 1, int(r)] for r in rows],
                   "reference_package": pkg,
                   "received_vs_reference": {"within_tolerance": ok_r, "max_abs_diff": d_r,
                                             "bitwise_equal": bool(np.array_equal(recv, ref))},
                   "received_equals_stored_table": bool(np.array_equal(recv, V[rows])),
                   "table_vs_single_step_two_minutes": {"within_tolerance": ok_s, "max_abs_diff": d_s,
                                                        "bitwise_equal": bool(np.array_equal(V[rows], single))},
                   "table_vs_single_step_64_random_rows": {"within_tolerance": ok64, "max_abs_diff": d64,
                                                           "bitwise_equal": bool(np.array_equal(V[rr], single64))},
                   "account_block_after_features": int(acc_cols.shape[1]),
                   "example_vector_first5": [recv[0, :5].tolist(), ref[0, :5].tolist()]}
        log(json.dumps({"seed": s, "received_vs_reference": res1[s]["received_vs_reference"],
                        "single": res1[s]["table_vs_single_step_two_minutes"]}))
        del actor, critic, model
    out["received_vs_reference"] = res1
    # 2. causality: features of row r+1 changed -> t136 vector and PPO observation of row r unchanged
    s = SEEDS[0]
    model, ck, rs = load_t136(s)
    r = int(res1[s]["feature_rows"][0])
    caus = {"row": r, "rule": "raw rows r-3 .. r+2; row r+1 modified; t136 vectors of rows r-2 .. r+2 and the PPO "
                              "table slice (354 standardised + 87) rebuilt from the base and the modified raw rows with "
                              "the same batch shapes; observation = FeatureWindow row of the decision"}
    from trilevel_v1.students.market_only import prep
    from . import hpo_models as HM
    ppp = _ppo_scaler(fs)
    Xb = np.array(fs.X[r - 3:r + 3])
    loc = np.arange(1, 6)

    def slice_table(Xraw):
        vv, _ = t136_vectors(model, t136_Z(fs, n, pp, Xraw), loc, len(loc))
        ext = np.full((len(Xraw), EXTRA), np.nan, np.float32)
        ext[loc] = vv
        return vv, torch.from_numpy(np.concatenate([prep.apply(Xraw, ppp), ext], 1)).to(R.device())

    vb, tb = slice_table(Xb)
    Vs = load_vectors(s)
    for kind in ("plus1000", "nan"):
        Xm = Xb.copy()
        Xm[4] = Xm[4] + 1000.0 if kind == "plus1000" else np.nan          # local row 4 = global row r + 1
        vm, tm = slice_table(Xm)
        i_r, i_r1 = torch.tensor([3], device=tb.device), torch.tensor([4], device=tb.device)
        caus[kind] = {"t136_row_r_bitwise_equal": bool(np.array_equal(vb[2], vm[2])),
                      "t136_row_r1_changed": bool(not np.array_equal(vb[3], vm[3])),
                      "t136_rows_before_r_bitwise_equal": bool(np.array_equal(vb[:2], vm[:2])),
                      "ppo_obs_row_r_bitwise_equal": bool(torch.equal(HM.FeatureWindow(tb).window(i_r, 1),
                                                                      HM.FeatureWindow(tm).window(i_r, 1))),
                      "ppo_obs_row_r1_changed": bool(not torch.equal(HM.FeatureWindow(tb).window(i_r1, 1),
                                                                     HM.FeatureWindow(tm).window(i_r1, 1)))}
    sr, dr = _tol_ok(Vs[r], vb[2])
    caus["slice_vs_stored_row_r"] = {"within_tolerance": sr, "max_abs_diff": dr,
                                     "bitwise_equal": bool(np.array_equal(Vs[r], vb[2]))}
    out["causality"] = caus
    log(json.dumps({"causality": caus}))
    del model
    # 3. smoke: one PPO iteration per variant; t136 weights and the table untouched by the update
    out["smoke"] = smoke(log=log)
    # 4. pipeline: no extra columns -> stored arch s00 jul s37 ckpt 12 bitwise
    out["pipeline_s00"] = pipeline_check(log=log)
    _jw(out, OUT / "checks.json")
    return out


def _ppo_scaler(fs):
    if "ppo_pp" not in _CUR:
        _CUR["ppo_pp"] = fs.fit_scaler(*HD.scaler_range(cfg(), TRAIN_BLOCK))
    return _CUR["ppo_pp"]


def smoke(log=print) -> dict:
    import torch
    from . import hpo_train as HT
    from . import hpo_models as HM
    res = {}
    s = SEEDS[0]
    model, ck, rs = load_t136(s)
    w0 = sha_state(model.state_dict())
    ck_sha0 = _sha_file(t136_dir(s) / "ckpt.pt")
    init = {}
    for v in VARIANTS:
        _CUR.update(variant=v, seed=s)
        afs, X = _block_table(cfg(), TRAIN_BLOCK)
        x_sha0 = sha_arr(X.cpu().numpy())
        d = OUT / "smoke" / v
        d.mkdir(parents=True, exist_ok=True)
        tr = HT.Trainer(cfg(), params(v), TRAIN_BLOCK, s, d, afs, X, threads=R.threads(), micro=R.micro_for(params(v)),
                        device=R.device(), log=lambda *_: None, precision=R.plan()["precision"]["mode"])
        init[v] = {"actor": sha_state(tr.actor.state_dict()), "critic": sha_state(tr.critic.state_dict())}
        net = next(m for m in tr.actor.modules() if isinstance(m, HM.Net))
        seen, idx_seen = [], []
        h1 = net.register_forward_pre_hook(lambda m, a: idx_seen.append(a[0].detach().reshape(-1).clone()))
        h2 = net.mlp[0].register_forward_pre_hook(lambda m, a: seen.append(a[0].detach().float().clone()))
        try:
            a0 = sha_state(tr.actor.state_dict())
            tr.train(1, [1])
        finally:
            h1.remove()
            h2.remove()
        a1 = sha_state(tr.actor.state_dict())
        in_params = any(p.data_ptr() == X.data_ptr() for p in tr.loss.parameters())
        if len(seen) != len(idx_seen):
            raise RuntimeError("actor input hooks out of step")
        cols = torch.cat([x[:, fs_F(afs):fs_F(afs) + EXTRA] for x in seen[:8]])
        rows = torch.cat(idx_seen[:8])
        tab_cols = X[rows][:, fs_F(afs):].float()
        res[v] = {"rollout_input_dim": int(seen[0].shape[1]), "table_columns": int(X.shape[1]),
                  "extra_columns_match_table": bool(torch.equal(cols, tab_cols)),
                  "actor_forward_calls_checked": min(8, len(seen)),
                  "extra_all_zero": bool((cols[:, :EXTRA] == 0).all()),
                  "extra_finite": bool(torch.isfinite(cols[:, :EXTRA]).all()),
                  "rows_checked": int(rows.numel()), "actor_changed_by_update": a0 != a1,
                  "table_unchanged": sha_arr(X.cpu().numpy()) == x_sha0, "table_requires_grad": bool(X.requires_grad),
                  "table_in_optimised_parameters": bool(in_params), "iterations": tr.it, "decisions": tr.decisions,
                  "mean_reward": tr.metrics[-1]["mean_reward"] if tr.metrics else None}
        del tr
        torch.cuda.empty_cache()
    res["same_initial_weights_A_B"] = {"actor": init["A"]["actor"] == init["B"]["actor"],
                                       "critic": init["A"]["critic"] == init["B"]["critic"]}
    res["t136_weights_unchanged"] = {"state_sha256_before": w0, "state_sha256_after": sha_state(model.state_dict()),
                                     "equal": w0 == sha_state(model.state_dict()),
                                     "checkpoint_file_unchanged": ck_sha0 == _sha_file(t136_dir(s) / "ckpt.pt"),
                                     "requires_grad": any(p.requires_grad for p in model.parameters())}
    log(json.dumps({"smoke": res}))
    return res


def fs_F(afs) -> int:
    return afs.fs.F


def pipeline_check(log=print) -> dict:
    import torch
    _CUR.update(variant="none", seed=37)
    d = OUT / "smoke" / "s00_pipeline"
    rec = R.train_and_eval(cfg(), params("none"), TRAIN_BLOCK, 37, d, 12, [12], log=lambda *_: None, evaluate=False)
    mine = torch.load(d / rec["checkpoints"]["12"]["path"], map_location="cpu", weights_only=False)
    old = torch.load(ARCH_S00 / "jul_s37" / "ckpt_0012.pt", map_location="cpu", weights_only=False)
    r = {"actor_bitwise_equal": sha_state(mine["actor"]) == sha_state(old["actor"]),
         "critic_bitwise_equal": sha_state(mine["critic"]) == sha_state(old["critic"]),
         "params_equal": mine["params"] == old["params"], "scaler_sha": rec["train"][-1]["scaler_sha"],
         "stored_scaler_sha": _j(ARCH_S00 / "jul_s37" / "run.json")["train"][-1]["scaler_sha"]}
    log(json.dumps({"pipeline_s00": r}))
    return r


# ================================================================================================= freeze
CODE = ["src/trilevel_v1/rl/t136_ppo.py", "scripts/rl_t136_reference_forward.py", "src/trilevel_v1/rl/hpo_run.py",
        "src/trilevel_v1/rl/hpo_train.py", "src/trilevel_v1/rl/hpo_models.py", "src/trilevel_v1/rl/hpo_eval.py",
        "src/trilevel_v1/rl/hpo_data.py", "src/trilevel_v1/rl/hpo_v2.py"]


def freeze() -> dict:
    chk = _jo(OUT / "checks.json")
    if not chk:
        raise RuntimeError("run check first")
    p2 = _j(V2.V2 / "plan.json")
    c = cfg()
    frags = HD.train_fragments(c)
    fr = HD.block_fragments(c, frags, TRAIN_BLOCK)
    p = {"schema": "rl-t136-ppo-plan-1.0", "config": str(CFG).replace("\\", "/"), "config_sha256": _sha_file(CFG),
         "code_sha256": {f: _sha_file(f) for f in CODE}, "base_plan": "data/rl/runs/window_hpo_v1/v2/plan.json",
         "base_plan_config_sha256": p2["config_sha256"], "features": p2["features"], "precision": p2["precision"],
         "criterion": p2["criterion"], "ppo_config": {k: c["research_parameters"][k] for k in
                                                      ("ppo", "iters_per_fragment", "schedule_order",
                                                       "decisions_per_iteration", "train_start", "fragment_cuts",
                                                       "fragment_days") if k in c["research_parameters"]},
         "env_config": HD.env_config(c)["env"], "params": {v: params(v) for v in VARIANTS},
         "train_block": TRAIN_BLOCK, "train_fragments": fr,
         "train_fragment_ranges": [[f["start"], f["end"]] for f in frags if f["name"] in set(fr)],
         "scaler_range_utc": [x.isoformat() for x in HD.scaler_range(c, TRAIN_BLOCK)],
         "segments": {b: HD.segments(c, b) for b in ("feb", "apr", "jul")},
         "excluded_days": {b: HD.excluded_days(c["blocks"][b]["start"], c["blocks"][b]["end"]) for b in ("feb", "apr", "jul")},
         "target_iterations": TARGET, "checkpoints": CKPTS, "diagnostic_replays": DIAG, "tasks": tasks(),
         "vectors": {s: {k: v for k, v in _j(OUT / "vectors.json")["seeds"][str(s)].items() if k != "params"}
                     for s in SEEDS},
         "t136_params": _j(OUT / "vectors.json")["seeds"]["37"]["params"], "checks_sha256": _sha_file(OUT / "checks.json"),
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "frozen_utc": now()}
    dst = OUT / "plan.json"
    if dst.exists():
        old = _j(dst)
        skip = ("frozen_utc", "git_head")
        if {k: v for k, v in old.items() if k not in skip} != json.loads(json.dumps({k: v for k, v in p.items() if k not in skip})):
            raise RuntimeError("plan.json exists with different content")
        return old
    _jw(p, dst)
    _jw(p, REPORT / "plan.json")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.t136_ppo")
    ap.add_argument("cmd", choices=["vectors", "check", "freeze", "train", "report"])
    ap.add_argument("--worker")
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    if a.cmd == "vectors":
        vectors()
    elif a.cmd == "check":
        print(json.dumps(check(), indent=1, default=str)[:6000])
    elif a.cmd == "freeze":
        freeze()
    elif a.cmd == "train":
        train(a.worker)
    else:
        from .t136_ppo_report import report
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
