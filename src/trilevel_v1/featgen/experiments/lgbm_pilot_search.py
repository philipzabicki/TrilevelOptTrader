"""HISTORICAL (pilot 2026-11-08, commit 537b0b6) — not the default flow (instruction 2026-11-09): LightGBM
was the baseline / arbiter without agreement and `validate` read 2026-08-01 .. 2026-09-15, inside the registered
holdout. Kept for provenance; it no longer runs end to end (data.load_targets refuses the full period).

Incremental pseudo-boost-gain selection per Oracle (contract §7-§8), resumable.

Per Oracle (own selection, own baseline, own checkpoint directory):
  context   calibration table (dev, labels end 2026-08-01) on the minute grid; decision rows after the burn-in split
            into `blocks` contiguous dev blocks; models for block b train on rows before block b minus the embargo
  baseline  chronological OOF LightGBM (one regressor per non-KEEP action, legal rows only) on BASE + state +
            accepted features -> F_oof for blocks 1..B-1; frozen for the round; g, h computed once
  screen    candidates per family (equal column budget, deterministic RNG seeded by (seed, round, family)),
            warm-up admissibility, full-series output hash dedup, probe score per column (probe.py)
  finalists top candidates by probe score (<= 2 per family) + control candidates with score <= 0; each is checked
            by the full model (same OOF folds, whole output group added) -> proxy vs model table
  accept    best finalist with OOF improvement >= min_rel_improvement and >= min_blocks_improved blocks; its columns
            enter the feature store, the baseline is refreshed before the next round
  validate  once per run: models trained on all dev rows (BASE + state vs + accepted) evaluated on the full-period
            rows 2026-08-01 .. 2026-09-15 (leak-free w.r.t. dev labels; development check, see config)
Checkpoint (atomic JSON / npz / parquet): versions of data / code / loss / probe, Oracle, folds and masks, baseline
hash per round, accepted features, planned candidate keys per round, evaluated candidates (scores, statuses,
costs), finalist checks, status COMPLETE / PARTIAL / FAILED. Resume never re-evaluates a stored candidate of the
same baseline hash and refuses a changed configuration / code / data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from .. import data, loss, probe, registry

FEATGEN_DIR = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ utilities
COMPUTE_MODULES = ("data.py", "indicators.py", "loss.py", "ma.py", "probe.py", "profiles.py", "registry.py", "search.py")


def code_hash() -> str:
    """Hash of the modules that compute features, targets, scores and decisions (reports / audit excluded)."""
    h = hashlib.sha1()
    for p in sorted(FEATGEN_DIR / m for m in COMPUTE_MODULES):
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(bytes([13, 10]), bytes([10])))   # independent of the git EOL checkout
    return h.hexdigest()[:16]


def config_hash(cfg) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


class PeakRSS:
    def __init__(self, every=0.25):
        import psutil
        self.p = psutil.Process()
        self.peak = self.p.memory_info().rss
        self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True, args=(every,))
        self.t.start()

    def _run(self, every):
        while not self._stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(every)

    def gb(self):
        self.peak = max(self.peak, self.p.memory_info().rss)
        return self.peak / 1e9

    def stop(self):
        self._stop = True


class Timers(dict):
    def add(self, k, dt):
        self[k] = self.get(k, 0.0) + dt


def _lgb_train(X, y, params):
    import lightgbm as lgb
    p = dict(params)
    rounds = p.pop("num_boost_round")
    ds = lgb.Dataset(X, label=y, free_raw_data=True, params={"verbose": -1})
    return lgb.train(p, ds, num_boost_round=rounds)


# ------------------------------------------------------------------------------------------------ context
class Context:
    def __init__(self, oracle: str, cfg: dict):
        self.cfg = cfg
        self.oracle = oracle
        dcfg = cfg["data"]
        self.ohlcv = data.load_ohlcv()
        self.base_names, self.base_x, bmeta = data.load_base()
        if not np.array_equal(bmeta["minute_start_ns"], self.ohlcv["minute_start_ns"]):
            raise RuntimeError("BASE grid != OHLCV grid")
        self.base_meta = {k: v for k, v in bmeta.items() if k != "minute_start_ns"}
        self.dev = data.load_targets(dcfg["dev_period"], oracle)
        self.full = data.load_targets(dcfg["validation"]["period"], oracle)
        self.n_grid = len(self.ohlcv["close"])
        self.n_dev = self.dev["n"]
        s0 = self.ohlcv["minute_start_ns"][0]

        def idx(ts):
            from datetime import datetime
            t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return int((int(t.timestamp() * 1e9) - s0) // 60_000_000_000)
        self.val_lo, self.val_hi = idx(dcfg["validation"]["start"]), idx(dcfg["validation"]["end"])
        if self.val_lo != self.n_dev:
            raise RuntimeError("validation must start at the end of the dev period")
        self.burn = int(cfg["warmup"]["burn_in_minutes"])
        B = int(dcfg["blocks"])
        self.embargo = int(dcfg["embargo_minutes"])
        edges = np.linspace(self.burn, self.n_dev, B + 1).astype(np.int64)
        self.block_edges = edges
        blk = np.full(self.n_dev, -1, np.int64)
        for b in range(B):
            blk[edges[b]:edges[b + 1]] = b
        blk[~self.dev["decision"]] = -1
        self.block = blk
        self.B = B
        self.prob_dev = loss.problem(self.dev)
        self.prob_full = loss.problem(self.full)
        self.state_dev = self._state(self.dev)
        self.state_full = self._state(self.full)
        side = self.dev["state_side"].astype(np.int64)
        self.stratum = np.clip(side + 1, 0, 2)
        self.eps_grid = json.loads((data.ROOT / "configs/oracle_epsilon_v2.json").read_text())["epsilon"]["pilot"]
        self.versions = {
            "targets_dev_sha256": self.dev["targets_sha256"], "targets_full_sha256": self.full["targets_sha256"],
            "targets_schema": self.dev["schema_version"], "epsilon_semantics": self.dev["epsilon_semantics"],
            "base": self.base_meta["schema_version"], "base_code_id": self.base_meta["code_id"],
            "bars": json.loads((data.ROOT / "configs/base_features.json").read_text())["input"]["bar_version"],
            "featgen_code": code_hash(), "config": config_hash(cfg),
            "semantics": cfg["semantics"], "K_dev": self.dev["K"], "K_full": self.full["K"],
            "h_min": self.dev["h_min"], "G_star_log_dev": self.dev["G_star_log"]}

    def _state(self, t):
        n = t["n"]
        rem_days = np.maximum((n - np.arange(n)) / 1440.0, 1.0 / 1440.0)
        return np.column_stack([t["state_side"], t["state_hold_left"], t["state_left"] / rem_days])

    def cols(self, lo=0, hi=None):
        hi = self.n_grid if hi is None else hi
        return {k: self.ohlcv[k][lo:hi] for k in ("open", "high", "low", "close", "volume")}


# ------------------------------------------------------------------------------------------------ models
class FeatureStore:
    """Target-independent materialised feature columns on the full grid (shared by Oracles; score / selection
    stay per Oracle)."""

    def __init__(self, root: Path):
        self.root = root / "features"

    def path(self, k):
        return self.root / f"{k}.parquet"

    def get(self, ctx, family, params) -> np.ndarray:
        k = registry.key(family, params)
        f = self.path(k)
        if f.exists():
            df = pl.read_parquet(f)
            meta = json.loads((self.root / f"{k}.json").read_text())
            if meta["canonical"] != registry.canonical(family, params) or df.height != ctx.n_grid:
                raise RuntimeError(f"feature store entry {k} does not match its spec")
            return df.to_numpy()
        x = registry.make(family, params).run(ctx.cols())
        names = registry.column_names(family, params)
        atomic_write_parquet(pl.DataFrame({n: x[:, j] for j, n in enumerate(names)}), f)
        atomic_write_json({"canonical": registry.canonical(family, params), "columns": names,
                           "sha1": hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()}, self.root / f"{k}.json")
        return x


def design(ctx, accepted_x, rows, which="dev"):
    st = ctx.state_dev if which == "dev" else ctx.state_full
    parts = [ctx.base_x[rows], st[rows if which == "dev" else rows]]
    for x in accepted_x:
        parts.append(x[rows])
    return np.ascontiguousarray(np.column_stack(parts))


def oof_predict(ctx, extra_x, timers, keep_models=None):
    """Chronological OOF predictions for dev blocks 1..B-1 with BASE + state + extra_x (list of [n_grid, k])."""
    cfg = ctx.cfg["baseline"]
    params = cfg["params"]
    stride = int(cfg["train_row_stride"])
    y, m = ctx.prob_dev["y"], ctx.prob_dev["m"]
    F = np.full((ctx.n_dev, 3), np.nan)
    allx = None
    t0 = time.perf_counter()
    rows_all = np.arange(ctx.n_dev)
    Xall = design(ctx, [x[:ctx.n_dev] for x in extra_x], rows_all)
    for b in range(1, ctx.B):
        start = ctx.block_edges[b]
        tr = (ctx.block >= 0) & (ctx.block < b) & (rows_all < start - ctx.embargo)
        tr_idx = np.flatnonzero(tr)[::stride]
        pr_idx = np.flatnonzero(ctx.block == b)
        for a in range(3):
            ti = tr_idx[m[tr_idx, a]]
            mdl = _lgb_train(Xall[ti], y[ti, a], params)
            F[pr_idx, a] = mdl.predict(Xall[pr_idx], num_threads=params["num_threads"])
            if keep_models is not None:
                keep_models[(b, a)] = mdl.model_to_string()
    timers.add("model_fit_predict", time.perf_counter() - t0)
    return F


def block_losses(ctx, F):
    y, m = ctx.prob_dev["y"], ctx.prob_dev["m"]
    out = np.zeros(ctx.B)
    for b in range(1, ctx.B):
        r = ctx.block == b
        out[b] = loss.loss(F[r], y[r], m[r])
    return out


def dev_metrics(ctx, F):
    r = ctx.block >= 1
    p = ctx.prob_dev
    met = loss.decision_metrics(F[r], p["y"][r], p["m"][r], p["dec"][r], p["eps_req"][r], ctx.eps_grid)
    met["loss"] = loss.loss(F[r], p["y"][r], p["m"][r])
    met["rmse"] = math.sqrt(met["loss"] / max(int(p["m"][r].sum()), 1))
    return met


# ------------------------------------------------------------------------------------------------ search
class Search:
    def __init__(self, oracle: str, cfg: dict | None = None, root: Path | None = None, log=print):
        self.cfg = cfg or registry.config()
        self.oracle = oracle
        self.log = log
        out = data.ROOT / self.cfg["output"]["root"] if root is None else root
        self.root = out
        self.dir = out / "search" / oracle / config_hash(self.cfg)
        self.store = FeatureStore(out)
        self.timers = Timers()
        self.rss = PeakRSS()

    # -------------------------------------------------------------- checkpoint
    def _state_path(self):
        return self.dir / "state.json"

    def load_state(self, ctx):
        p = self._state_path()
        if not p.exists():
            return {"oracle": self.oracle, "status": "PARTIAL", "versions": ctx.versions, "created": time.time(),
                    "folds": {"block_edges": ctx.block_edges.tolist(), "embargo": ctx.embargo, "burn_in": ctx.burn,
                              "dev_period": self.cfg["data"]["dev_period"], "n_dev": ctx.n_dev,
                              "validation_rows": [ctx.val_lo, ctx.val_hi],
                              "decision_rows_per_block": [int((ctx.block == b).sum()) for b in range(ctx.B)]},
                    "accepted": [], "rounds": {}, "costs": {}, "candidates_evaluated": 0}
        st = json.loads(p.read_text())
        if st["versions"] != ctx.versions:
            diff = {k: (st["versions"].get(k), v) for k, v in ctx.versions.items() if st["versions"].get(k) != v}
            raise RuntimeError(f"checkpoint {p} was written with other versions {diff}: refusing to mix scores; "
                               "start a new run directory (config change) or restore the code/data")
        return st

    def save_state(self, st):
        st["costs"] = {k: round(v, 3) for k, v in self.timers.items()}
        st["peak_rss_gb"] = round(self.rss.gb(), 3)
        st["updated"] = time.time()
        atomic_write_json(st, self._state_path())

    def _cand_path(self, r):
        return self.dir / f"candidates_r{r}.json"

    # -------------------------------------------------------------- baseline
    def baseline(self, ctx, st, r, accepted_x):
        acc_keys = [a["key"] for a in st["accepted"]]
        bh = hashlib.sha1(json.dumps({"acc": acc_keys, "v": ctx.versions, "r": r}, sort_keys=True).encode()) \
            .hexdigest()[:16]
        f = self.dir / f"baseline_r{r}.npz"
        if f.exists():
            z = np.load(f)
            if str(z["hash"]) == bh:
                self.log(f"[r{r}] baseline {bh} loaded")
                return z["F"], bh
        self.log(f"[r{r}] baseline OOF fit (accepted: {acc_keys})")
        models = {}
        F = oof_predict(ctx, accepted_x, self.timers, keep_models=models)
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f".tmp_baseline_r{r}.npz"
        np.savez(tmp, F=F, hash=np.array(bh))
        os.replace(tmp, f)
        mdir = self.dir / f"models_r{r}"
        mdir.mkdir(exist_ok=True)
        for (b, a), s in models.items():
            (mdir / f"fold{b}_{data.ACTIONS[a]}.txt").write_text(s)
        return F, bh

    # -------------------------------------------------------------- plan
    def plan(self, r):
        sc = self.cfg["search"]
        plan = []
        for fi, fam in enumerate(sc["families"]):
            rng = np.random.default_rng([int(sc["seed"]), r, fi])
            n_out = registry.n_outputs_typical(fam)
            cnt = max(1, int(sc["column_budget_per_family"]) // n_out)
            seen = set()
            tries = 0
            while len([p for p in plan if p[0] == fam]) < cnt and tries < 50 * cnt:
                tries += 1
                p = registry.sample(fam, rng, self.cfg)
                k = registry.key(fam, p)
                if k in seen:
                    continue
                seen.add(k)
                plan.append((fam, p, k))
        return plan

    # -------------------------------------------------------------- one candidate
    def evaluate(self, ctx, fam, params, g, h, base_bl, warm, hashes):
        rec = {"family": fam, "params": params, "key": registry.key(fam, params), "status": "OK"}
        w = warm.generator(fam, params)
        rec["warmup"] = None if math.isinf(w) else float(w)
        if not (w <= ctx.burn):
            rec["status"] = "REJECTED_WARMUP"
            return rec
        t0 = time.perf_counter()
        try:
            gen = registry.make(fam, params)
            x = gen.run(ctx.cols(0, ctx.val_hi))
            rec["state_bytes"] = int(gen.state_bytes())
        except Exception as ex:                                    # a generator error is a status, never a score
            rec["status"] = "FAILED_GENERATOR"
            rec["error"] = f"{type(ex).__name__}: {ex}"
            return rec
        dt = time.perf_counter() - t0
        self.timers.add("generate", dt)
        rec["gen_s"] = dt
        names = registry.column_names(fam, params)
        outs = registry.outputs(fam, params)
        rec["columns"] = []
        t1 = time.perf_counter()
        pcfg = self.cfg["probe"]
        bp = np.where(ctx.block >= 1, ctx.block, -1)
        for j, nm in enumerate(names):
            col = np.ascontiguousarray(x[:ctx.n_dev, j])
            hcol = hashlib.sha1(np.ascontiguousarray(x[:, j]).tobytes()).hexdigest()
            cr = {"name": nm, "output": outs[j], "hash": hcol}
            dev_rows = ctx.block >= 0
            cr["nan_share_dev"] = float(np.mean(~np.isfinite(col[dev_rows])))
            if hcol in hashes:
                cr["status"] = "DUPLICATE_OUTPUT"
                cr["duplicate_of"] = hashes[hcol]
            elif np.nanstd(col[dev_rows]) == 0 or cr["nan_share_dev"] > 0.5:
                cr["status"] = "DEGENERATE"
            else:
                hashes[hcol] = nm
                cr.update(probe.score_column(col, g, h, bp, ctx.stratum, base_bl, pcfg))
                cr["status"] = "OK"
            rec["columns"].append(cr)
        self.timers.add("probe", time.perf_counter() - t1)
        rec["probe_s"] = time.perf_counter() - t1
        ok = [c for c in rec["columns"] if c["status"] == "OK"]
        rec["score"] = max((c["score"] for c in ok), default=None)
        return rec

    # -------------------------------------------------------------- full-model check
    def model_check(self, ctx, base_F, base_bl, accepted_x, fam, params):
        x = self.store.get(ctx, fam, params)
        F = oof_predict(ctx, accepted_x + [x], self.timers)
        bl = block_losses(ctx, F)
        d = bl[1:] - base_bl[1:]
        return {"rel_improvement": float(-d.sum() / base_bl[1:].sum()), "blocks_improved": int((d < 0).sum()),
                "block_dloss": d.tolist(), "metrics": dev_metrics(ctx, F)}

    # -------------------------------------------------------------- driver
    def run(self, max_rounds=None, stop_after_candidates=None):
        t_start = time.perf_counter()
        sc = self.cfg["search"]
        self.log(f"[{self.oracle}] context ...")
        t0 = time.perf_counter()
        ctx = Context(self.oracle, self.cfg)
        self.timers.add("io_context", time.perf_counter() - t0)
        self.dir.mkdir(parents=True, exist_ok=True)
        st = self.load_state(ctx)
        if st["status"] == "COMPLETE":
            self.log("already COMPLETE")
            return st
        warm = registry.load_warmup(self.cfg)
        accepted_x = [self.store.get(ctx, a["family"], a["params"]) for a in st["accepted"]]
        n_eval_session = 0
        rounds = int(sc["rounds"]) if max_rounds is None else min(int(sc["rounds"]), max_rounds)
        try:
            for r in range(1, rounds + 1):
                rs = st["rounds"].setdefault(str(r), {"status": "PENDING"})
                if rs["status"] in ("FINALIZED", "STOPPED_NO_ACCEPT"):
                    if rs["status"] == "STOPPED_NO_ACCEPT":
                        break
                    continue
                F, bh = self.baseline(ctx, st, r, accepted_x)
                if rs.get("baseline_hash") not in (None, bh):
                    raise RuntimeError("round baseline hash changed: refusing to mix scores")
                rs["baseline_hash"] = bh
                bl = block_losses(ctx, F)
                rs["baseline_block_loss"] = bl.tolist()
                rs["baseline_metrics"] = dev_metrics(ctx, F)
                g, h = loss.grad_hess(np.nan_to_num(F), ctx.prob_dev["y"], ctx.prob_dev["m"])
                g[ctx.block < 1] = 0.0
                h[ctx.block < 1] = 0.0
                plan = self.plan(r)
                plan_hash = hashlib.sha1(json.dumps([k for _, _, k in plan]).encode()).hexdigest()[:16]
                if rs.get("plan_hash") not in (None, plan_hash):
                    raise RuntimeError("round plan changed: refusing to mix")
                rs["plan_hash"] = plan_hash
                rs["planned"] = len(plan)
                self.save_state(st)
                cpath = self._cand_path(r)
                cands = json.loads(cpath.read_text()) if cpath.exists() else []
                done = {c["key"] for c in cands}
                hashes = {}
                for a in accepted_x:
                    for j in range(a.shape[1]):
                        hashes[hashlib.sha1(np.ascontiguousarray(a[:ctx.val_hi, j]).tobytes()).hexdigest()] = "accepted"
                for c in cands:
                    for cc in c.get("columns", []):
                        if cc.get("status") == "OK":
                            hashes[cc["hash"]] = cc["name"]
                if rs["status"] == "PENDING":
                    self.log(f"[r{r}] screening {len(plan)} planned, {len(done)} already evaluated")
                    for i, (fam, p, k) in enumerate(plan):
                        if k in done:
                            continue
                        if time.perf_counter() - t_start > float(sc["max_seconds"]) or \
                                st["candidates_evaluated"] >= int(sc["max_candidates_total"]) or \
                                (stop_after_candidates is not None and n_eval_session >= stop_after_candidates):
                            st["status"] = "PARTIAL"
                            st["stop_reason"] = "limit (time / candidates / session stop)"
                            atomic_write_json(cands, cpath)
                            self.save_state(st)
                            return st
                        rec = self.evaluate(ctx, fam, p, g, h, bl, warm, hashes)
                        rec["baseline_hash"] = bh
                        cands.append(rec)
                        done.add(k)
                        st["candidates_evaluated"] += 1
                        n_eval_session += 1
                        if len(cands) % 10 == 0:
                            atomic_write_json(cands, cpath)
                            self.save_state(st)
                    atomic_write_json(cands, cpath)
                    rs["status"] = "SCREENED"
                    rs["screened"] = len(cands)
                    self.save_state(st)
                if rs["status"] == "SCREENED":
                    self.finalize_round(ctx, st, r, cands, F, bl, accepted_x)
                    if rs["status"] == "STOPPED_NO_ACCEPT":
                        break
                    acc = st["accepted"][-1]
                    accepted_x.append(self.store.get(ctx, acc["family"], acc["params"]))
            st["validation"] = self.validate(ctx, st, accepted_x)
            st["noise_floor"] = self.noise_floor(ctx)
            st["status"] = "COMPLETE"
            st["complete_reason"] = ("all planned rounds finalized" if all(
                st["rounds"].get(str(r), {}).get("status") == "FINALIZED" for r in range(1, int(sc["rounds"]) + 1))
                else "stopped: a round had no finalist passing the acceptance rule")
            if max_rounds is not None and max_rounds < int(sc["rounds"]) and \
                    st["rounds"].get(str(max_rounds), {}).get("status") == "FINALIZED":
                st["status"] = "PARTIAL"
                st["stop_reason"] = f"max_rounds={max_rounds} session limit"
        except Exception as ex:
            st["status"] = "FAILED"
            st["error"] = f"{type(ex).__name__}: {ex}"
            st["traceback"] = traceback.format_exc()[-4000:]
            self.save_state(st)
            raise
        st["wall_s_session"] = time.perf_counter() - t_start
        self.save_state(st)
        return st

    def finalize_round(self, ctx, st, r, cands, F, bl, accepted_x):
        sc = self.cfg["search"]
        rs = st["rounds"][str(r)]
        ok = [c for c in cands if c["status"] == "OK" and c.get("score") is not None]
        ok.sort(key=lambda c: (-c["score"], c["key"]))
        fins, per_fam = [], {}
        for c in ok:
            if c["score"] <= 0 or len(fins) >= int(sc["finalists_per_round"]):
                break
            if per_fam.get(c["family"], 0) >= 2:
                continue
            per_fam[c["family"]] = per_fam.get(c["family"], 0) + 1
            fins.append(c)
        rng = np.random.default_rng([int(sc["seed"]), r, 999])
        neg = [c for c in ok if c["score"] <= 0]
        controls = [neg[i] for i in sorted(rng.choice(len(neg), min(2, len(neg)), replace=False))] if neg else []
        fpath = self.dir / f"finalists_r{r}.json"
        checks = json.loads(fpath.read_text()) if fpath.exists() else []
        have = {c["key"] for c in checks}
        for role, group in (("finalist", fins), ("control", controls)):
            for c in group:
                if c["key"] in have:
                    continue
                self.log(f"[r{r}] model check {role} {c['family']} {c['key']} proxy={c['score']:.3g}")
                mc = self.model_check(ctx, F, bl, accepted_x, c["family"], c["params"])
                checks.append({"role": role, "key": c["key"], "family": c["family"], "params": c["params"],
                               "proxy_score": c["score"], **mc})
                atomic_write_json(checks, fpath)
                self.save_state(st)
        qual = [c for c in checks if c["role"] == "finalist"
                and c["rel_improvement"] >= float(sc["min_rel_improvement"])
                and c["blocks_improved"] >= int(sc["min_blocks_improved"])]
        rs["finalists"] = len(fins)
        rs["controls"] = len(controls)
        if not qual:
            rs["status"] = "STOPPED_NO_ACCEPT"
            self.save_state(st)
            return
        best = max(qual, key=lambda c: (c["rel_improvement"], c["key"]))
        st["accepted"].append({"round": r, "key": best["key"], "family": best["family"], "params": best["params"],
                               "columns": registry.column_names(best["family"], best["params"]),
                               "rel_improvement_oof": best["rel_improvement"], "proxy_score": best["proxy_score"],
                               "warmup": registry.load_warmup(self.cfg).generator(best["family"], best["params"])})
        rs["accepted"] = best["key"]
        rs["status"] = "FINALIZED"
        self.save_state(st)

    # -------------------------------------------------------------- noise of the model check
    def noise_floor(self, ctx) -> dict:
        """Noise of the full-model check itself: the round-1 baseline (no candidate) refitted with other LightGBM
        seeds (feature_fraction < 1 makes the seed matter), compared with the stored baseline as if it were a
        candidate: the 'improvement' a useless candidate could obtain. Reported; the acceptance rule is not changed."""
        f = self.dir / "noise_floor.json"
        if f.exists():
            return json.loads(f.read_text())
        seeds = self.cfg["search"].get("noise_seeds", [38, 39, 40])
        z = np.load(self.dir / "baseline_r1.npz")
        base_bl = block_losses(ctx, z["F"])
        out = {"baseline_seed": self.cfg["baseline"]["params"]["seed"], "runs": []}
        cfg0 = ctx.cfg
        try:
            for sd in seeds:
                c2 = json.loads(json.dumps(cfg0))
                c2["baseline"]["params"]["seed"] = int(sd)
                ctx.cfg = c2
                F = oof_predict(ctx, [], self.timers)
                bl = block_losses(ctx, F)
                d = bl[1:] - base_bl[1:]
                out["runs"].append({"seed": int(sd), "rel_improvement": float(-d.sum() / base_bl[1:].sum()),
                                    "blocks_improved": int((d < 0).sum()), "block_rel": (-d / base_bl[1:]).tolist()})
        finally:
            ctx.cfg = cfg0
        out["max_abs_rel"] = float(np.max(np.abs([r["rel_improvement"] for r in out["runs"]])))
        atomic_write_json(out, f)
        return out

    # -------------------------------------------------------------- validation
    def validate(self, ctx, st, accepted_x):
        vpath = self.dir / "validation.json"
        acc_keys = [a["key"] for a in st["accepted"]]
        if vpath.exists():
            v = json.loads(vpath.read_text())
            if v.get("accepted") == acc_keys:
                return v
        cfg = self.cfg["baseline"]
        params = cfg["params"]
        stride = int(cfg["train_row_stride"])
        pd_, pf = ctx.prob_dev, ctx.prob_full
        tr = np.flatnonzero(ctx.block >= 0)[::stride]
        va = np.arange(ctx.val_lo, ctx.val_hi)
        va = va[pf["dec"][va]]
        out = {"accepted": acc_keys, "train_rows": int(len(tr)), "validation_rows": int(len(va)),
               "validation_range": self.cfg["data"]["validation"], "variants": {}}
        t0 = time.perf_counter()
        for name, xs in (("base_state", []), ("base_state_accepted", accepted_x)):
            Xtr = design(ctx, [x[:ctx.n_dev] for x in xs], tr, "dev")
            Xva = design(ctx, xs, va, "full")
            F = np.zeros((len(va), 3))
            for a in range(3):
                ti = tr[pd_["m"][tr, a]]
                mdl = _lgb_train(Xtr[np.searchsorted(tr, ti)], pd_["y"][ti, a], params)
                F[:, a] = mdl.predict(Xva, num_threads=params["num_threads"])
            met = loss.decision_metrics(F, pf["y"][va], pf["m"][va], pf["dec"][va], pf["eps_req"][va], ctx.eps_grid)
            met["loss"] = loss.loss(F, pf["y"][va], pf["m"][va])
            met["rmse"] = math.sqrt(met["loss"] / max(int(pf["m"][va].sum()), 1))
            zero = loss.loss(np.zeros_like(F), pf["y"][va], pf["m"][va])
            met["loss_zero_prediction"] = zero
            out["variants"][name] = met
        b, a = out["variants"]["base_state"]["loss"], out["variants"]["base_state_accepted"]["loss"]
        out["rel_improvement_accepted_vs_base"] = (b - a) / b
        self.timers.add("validation", time.perf_counter() - t0)
        atomic_write_json(out, vpath)
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="feature generator selection (configs/feature_generators.json)")
    ap.add_argument("--oracle", action="append", help="Oracle id (default: data.oracles_pilot of the config)")
    ap.add_argument("--max-rounds", type=int, default=None)
    ap.add_argument("--stop-after-candidates", type=int, default=None, help="session limit (resume test)")
    a = ap.parse_args(argv)
    cfg = registry.config()
    for o in a.oracle or cfg["data"]["oracles_pilot"]:
        s = Search(o, cfg, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
        st = s.run(max_rounds=a.max_rounds, stop_after_candidates=a.stop_after_candidates)
        print(json.dumps({k: st[k] for k in ("oracle", "status", "candidates_evaluated", "accepted")}, indent=1,
                         default=str))


if __name__ == "__main__":
    main()

