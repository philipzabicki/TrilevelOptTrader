"""One pipeline task Oracle(phi) -> own feature-fit psi(phi) -> own Student theta(phi) -> economic replay.

A task = (oracle_id, fold). Everything is fitted on data before fold.start:
  1. Oracle regenerated on the inner prefix [data_start, inner_val_start) -> inner-train labels, and on the
     train prefix [data_start, fold.start) -> inner-val scoring labels and final-fit labels (each with its own
     terminal close; no global path is cut). Oracle on [fold.start, fold.end) -> hindsight X (separate account).
  2. Baseline Student on BASE (full LightGBM, early stopping on inner-val), tau chosen on the inner-val replay.
  3. Feature-fit: forward selection over the candidate transforms with a cheap LightGBM probe (inner-train ->
     inner-val multi-logloss), each round on top of BASE + features already accepted for THIS Oracle.
  4. Student on the selected features (same model/tau procedure), refit on the train prefix window, decisions on
     the fold window from causal features only, executed by the Oracle V1 contract, booked by the replay.
The Student's real position comes from its own decisions; nothing from the teacher enters the replay."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from . import features_v1 as fv
from .market import Market, horizon
from .oracle_solver import OracleParams, solve
from .oracle_targets import position_during, trainable_mask
from .replay import replay

NODEC = -128
DAY = 1440


def task_seed(*parts: str) -> int:
    """Seed from the stable task identity (never from execution order)."""
    return 37 + int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16) % 1_000_000


@njit(cache=True)
def signals_to_trades(desired, exe, L):
    """Student decisions -> trades in the Oracle V1 execution contract. desired[t] in {-1,0,1} or NODEC (no
    decision: invalid bar). A decision after the close of t fills at the open of t+1 only if executable,
    otherwise it expires; a same-direction decision is a hold; an opposite one a reversal (two fills);
    the open position is closed at the terminal close of L."""
    n = desired.shape[0]
    ent = np.empty(n, np.int64)
    ext = np.empty(n, np.int64)
    sd = np.empty(n, np.int8)
    term = np.empty(n, np.bool_)
    m = 0
    pos = 0
    entry = -1
    for t in range(n - 1):
        d = desired[t]
        if d == NODEC:
            continue
        k = t + 1
        if k > L or not exe[k]:
            continue
        if d != pos:
            if pos != 0:
                ent[m], ext[m], sd[m], term[m] = entry, k, pos, False
                m += 1
            if d != 0:
                entry = k
            pos = d
    if pos != 0:
        ent[m], ext[m], sd[m], term[m] = entry, L + 1, pos, True
        m += 1
    return ent[:m], ext[:m], sd[:m], term[:m]


def to_trades(ent, ext, sd, term) -> np.ndarray:
    from .oracle_solver import TRADE_DTYPE
    out = np.empty(len(ent), dtype=TRADE_DTYPE)
    out["entry"], out["exit"], out["side"], out["terminal"] = ent, ext, sd, term
    return out


def desired_from_proba(p: np.ndarray, tau: float, valid: np.ndarray) -> np.ndarray:
    """p: [n, 3] probabilities of classes (SHORT, FLAT, LONG). Frozen rule (population.json)."""
    ps, pl_ = p[:, 0], p[:, 2]
    d = np.zeros(len(p), np.int8)
    d[(pl_ >= tau) & (pl_ >= ps)] = 1
    d[(ps >= tau) & (ps > pl_)] = -1
    return np.where(valid, d, NODEC).astype(np.int8)


@dataclass
class Window:
    i0: int
    i1: int


def _rows(mask: np.ndarray, i0: int, i1: int, step: int) -> np.ndarray:
    r = i0 + np.flatnonzero(mask[i0:i1])
    return r[::step] if step > 1 else r


class Task:
    def __init__(self, m: Market, fcache: Path, cfg: dict, oracle: dict, fold: dict, out: Path):
        from .oracle_common import iso_to_ns
        self.m, self.fcache, self.cfg, self.o, self.fold, self.out = m, fcache, cfg, oracle, fold, out
        st = cfg["student"]
        self.st = st
        self.p = OracleParams(oracle_id=oracle["oracle_id"], min_hold=int(oracle["min_hold"]),
                              min_edge=float(oracle["min_edge"]), edge_on=bool(oracle["edge_on"]),
                              virtual_fee=float(oracle["virtual_fee"]))
        self.d0 = m.index_of(iso_to_ns(cfg["calendar"]["data_start"]))
        self.f0 = m.index_of(iso_to_ns(fold["start"]))
        self.f1 = m.index_of(iso_to_ns(fold["end"]))
        self.iv0 = self.f0 - cfg["calendar"]["inner_validation_days"] * DAY
        self.seed = task_seed(oracle["oracle_id"], fold["fold_id"])
        self.log: list[str] = []
        self.timing: dict[str, float] = {}

    # ---------------------------------------------------------------- oracle labels on allowed prefixes
    def labels(self, i0: int, i1: int) -> tuple[np.ndarray, np.ndarray, dict]:
        """Oracle on [i0, i1) -> (class per global row in [i0, i1) (pos+1), trainable mask, info)."""
        hz = horizon(self.m.slice(i0, i1))
        sol = solve(hz, self.p)
        pos, _ = position_during(hz, sol.trades)
        tgt = np.r_[pos[1:], 0].astype(np.int8)
        if hz.L >= 0:
            tgt[hz.L:] = 0
        return (tgt + 1).astype(np.int8), trainable_mask(hz), {
            "solver_status": sol.status, "trades": sol.n_trades, "objective_log": float(np.log(sol.objective / 1e4)),
            "horizon": [int(i0), int(i1)], "label_dependency_end": int(self.m.t_ns[i1 - 1] + 60_000_000_000)}

    def hindsight(self) -> dict:
        hz = horizon(self.m.slice(self.f0, self.f1))
        sol = solve(hz, self.p)
        r = replay(hz, sol.trades, run_id=f"{self.p.oracle_id}_{self.fold['fold_id']}_oracle")
        return {"solver_status": sol.status, "optimization_score_log": float(np.log(sol.objective / 1e4)),
                **{k: r.summary[k] for k in SUMMARY_KEYS}}

    # ---------------------------------------------------------------- models
    def _lgb(self, X, y, Xv, yv, params: dict, n_iter: int, early: int | None):
        import lightgbm as lgb
        pr = {"objective": "multiclass", "num_class": 3, "verbose": -1, "seed": self.seed, "deterministic": True,
              "force_row_wise": True, **params}
        dtr = lgb.Dataset(X, y, free_raw_data=True)
        cb = []
        valid = []
        if Xv is not None:
            valid = [lgb.Dataset(Xv, yv, reference=dtr)]
            if early:
                cb.append(lgb.early_stopping(early, verbose=False))
        b = lgb.train(pr, dtr, num_boost_round=n_iter, valid_sets=valid, callbacks=cb)
        return b

    @staticmethod
    def _logloss(p: np.ndarray, y: np.ndarray) -> float:
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))))

    def _model_params(self) -> dict:
        md = dict(self.st["model"])
        return {k: v for k, v in md.items() if k not in ("model", "objective", "num_iterations_max",
                                                         "early_stopping_rounds")}

    def student_replay(self, booster, names: list[str], i0: int, i1: int, tau: float) -> tuple[dict, object]:
        """Causal decisions on [i0, i1) (own account, terminal close at the window end)."""
        hz = horizon(self.m.slice(i0, i1))
        X = fv.load_matrix(self.fcache, names, np.arange(i0, i1))
        p = booster.predict(X, num_iteration=booster.best_iteration or None)
        d = desired_from_proba(p, tau, self.m.valid[i0:i1])
        tr = to_trades(*signals_to_trades(d, hz.exe, hz.L))
        r = replay(hz, tr, run_id=f"{self.p.oracle_id}_{self.fold['fold_id']}_student")
        return r.summary, r

    def fit_and_select(self, names, Xtr, ytr, Xiv, yiv) -> dict:
        md = self.st["model"]
        b = self._lgb(Xtr, ytr, Xiv, yiv, self._model_params(), md["num_iterations_max"], md["early_stopping_rounds"])
        piv = b.predict(Xiv, num_iteration=b.best_iteration)
        ll = self._logloss(piv, yiv)
        acc = float((piv.argmax(1) == yiv).mean())
        best = None
        taus = []
        for tau in self.st["tau_grid"]:
            s, _ = self.student_replay(b, names, self.iv0, self.f0, tau)
            taus.append({"tau": tau, "log_return": s["log_return"], "trades": s["n_trades"]})
            if best is None or s["log_return"] > best[0] or (s["log_return"] == best[0] and tau > best[1]):
                best = (s["log_return"], tau)
        return {"booster": b, "best_iter": int(b.best_iteration or md["num_iterations_max"]), "inner_logloss": ll,
                "inner_acc": acc, "tau": best[1], "inner_tau_scan": taus}

    def final(self, names, best_iter, tau, rows_tr, y_all, tag) -> dict:
        md = self.st["model"]
        X = fv.load_matrix(self.fcache, names, rows_tr)
        b = self._lgb(X, y_all, None, None, self._model_params(), best_iter, None)
        s, r = self.student_replay(b, names, self.f0, self.f1, tau)
        if self.out is not None:
            from hlhist.io import atomic_write_parquet
            atomic_write_parquet(r.trades, self.out / f"student_{tag}_trades.parquet")
            atomic_write_parquet(r.ledger, self.out / f"student_{tag}_ledger.parquet")
            import polars as pl
            atomic_write_parquet(pl.DataFrame({"t_ns": r.path["t_ns"], "qty": r.path["qty"],
                                               "equity": r.path["equity"]}), self.out / f"student_{tag}_equity.parquet")
        return {k: s[k] for k in SUMMARY_KEYS}

    # ---------------------------------------------------------------- the pipeline
    def run(self) -> dict:
        t0 = time.perf_counter()
        cal = self.cfg["calendar"]
        st = self.st
        fit = st["feature_fit"]
        y_in, tm_in, info_in = self.labels(self.d0, self.iv0)          # inner-train labels
        y_tr, tm_tr, info_tr = self.labels(self.d0, self.f0)           # train-prefix labels (incl. inner-val)
        self.timing["oracles"] = time.perf_counter() - t0
        X_hind = self.hindsight()
        # row sets (global indices); y arrays are indexed relative to the horizon start d0
        model_days, probe_days = st["train_window_days"], fit["probe"]["train_window_days"]
        r_in_model = _rows(tm_in, max(0, self.iv0 - self.d0 - model_days * DAY), self.iv0 - self.d0,
                           st["train_row_step"]) + self.d0
        r_in_probe = _rows(tm_in, max(0, self.iv0 - self.d0 - probe_days * DAY), self.iv0 - self.d0,
                           fit["probe"]["train_row_step"]) + self.d0
        r_iv = _rows(tm_tr, self.iv0 - self.d0, self.f0 - self.d0, 1) + self.d0
        r_final = _rows(tm_tr, max(0, self.f0 - self.d0 - model_days * DAY), self.f0 - self.d0,
                        st["train_row_step"]) + self.d0
        y_in_model, y_in_probe = y_in[r_in_model - self.d0], y_in[r_in_probe - self.d0]
        y_iv, y_final = y_tr[r_iv - self.d0], y_tr[r_final - self.d0]
        class_frac = {"inner_train": np.bincount(y_in_model, minlength=3).tolist(),
                      "inner_val": np.bincount(y_iv, minlength=3).tolist(),
                      "final_train": np.bincount(y_final, minlength=3).tolist()}

        # ---- 1) baseline Student on BASE
        t1 = time.perf_counter()
        base = list(fv.BASE)
        Xb_in = fv.load_matrix(self.fcache, base, r_in_model)
        Xb_iv = fv.load_matrix(self.fcache, base, r_iv)
        fb = self.fit_and_select(base, Xb_in, y_in_model, Xb_iv, y_iv)
        Y_base = self.final(base, fb["best_iter"], fb["tau"], r_final, y_final, "base")
        self.timing["baseline"] = time.perf_counter() - t1

        # ---- 2) feature-fit with the probe (inner-train -> inner-val), incremental
        t2 = time.perf_counter()
        pr = fit["probe"]
        probe_params = {"learning_rate": pr["learning_rate"], "num_leaves": pr["num_leaves"],
                        "min_data_in_leaf": pr["min_data_in_leaf"], "num_threads": pr["num_threads"]}
        cands = fv.candidate_names(st["feature_candidates"])
        chosen: list[str] = []

        def probe(names):
            Xa = fv.load_matrix(self.fcache, names, r_in_probe)
            Xv = fv.load_matrix(self.fcache, names, r_iv)
            b = self._lgb(Xa, y_in_probe, None, None, probe_params, pr["num_iterations"], None)
            return self._logloss(b.predict(Xv), y_iv)

        trace = []
        cur = probe(base)
        probe_base = cur
        for rnd in range(fit["rounds"]):
            scores = {c: probe(base + chosen + [c]) for c in cands if c not in chosen}
            if not scores:
                break
            c_best = min(scores, key=lambda c: (scores[c], cands.index(c)))
            gain = cur - scores[c_best]
            trace.append({"round": rnd + 1, "best": c_best, "logloss": scores[c_best], "gain": gain,
                          "evaluated": len(scores), "all": scores})
            if gain < fit["accept_if_logloss_gain_at_least"]:
                break
            chosen.append(c_best)
            cur = scores[c_best]
        self.timing["feature_fit"] = time.perf_counter() - t2

        # ---- 3) Student on BASE + selected (periodic full-model validator + final)
        t3 = time.perf_counter()
        names = base + chosen
        if chosen:
            Xf_in = fv.load_matrix(self.fcache, names, r_in_model)
            Xf_iv = fv.load_matrix(self.fcache, names, r_iv)
            ff = self.fit_and_select(names, Xf_in, y_in_model, Xf_iv, y_iv)
            Y_ff = self.final(names, ff["best_iter"], ff["tau"], r_final, y_final, "ff")
        else:
            ff, Y_ff = fb, Y_base
        self.timing["student"] = time.perf_counter() - t3
        self.timing["total"] = time.perf_counter() - t0
        clean = lambda d: {k: v for k, v in d.items() if k != "booster"}
        return {"oracle_id": self.p.oracle_id, "fold_id": self.fold["fold_id"], "role": self.fold["role"],
                "status": "complete", "seed": self.seed, "params": self.p.as_dict(),
                "oracle_inner": info_in, "oracle_train": info_tr, "X_oracle": X_hind,
                "rows": {"inner_model": len(r_in_model), "inner_probe": len(r_in_probe), "inner_val": len(r_iv),
                         "final_train": len(r_final)}, "class_counts_SFL": class_frac,
                "baseline": {**clean(fb), "Y": Y_base},
                "feature_fit": {"chosen": chosen, "probe_logloss_base": probe_base, "probe_logloss_final": cur,
                                "probe_gain": probe_base - cur, "trace": trace},
                "student": {**clean(ff), "features": names, "Y": Y_ff},
                "timing_s": self.timing}


SUMMARY_KEYS = ("equity_final", "net_return", "log_return", "price_pnl", "fees", "funding", "economic_pnl",
                "n_trades", "n_fills", "n_entries_refused", "n_terminal", "turnover_x_equity0", "exposure_frac",
                "long_frac", "short_frac", "max_drawdown_close", "min_equity_close", "equity_nonpositive_minutes",
                "margin_breach_minutes_close", "settlements_in_position", "settlements_unpriced",
                "accounting_residual", "funding_status")


def run_task(args: tuple) -> dict:
    """Process-pool entry point (spawn): loads the shared read-only caches, runs one task, writes the result
    atomically (checkpoint). An existing result with the same key is returned without recomputation."""
    market_dir, fcache, cfg, oracle, fold, out_root, key = args
    import os
    out = Path(out_root) / f"{oracle['oracle_id']}__{fold['fold_id']}"
    res_path = out / "result.json"
    if res_path.exists():
        r = json.loads(res_path.read_text(encoding="utf-8"))
        if r.get("key") == key:
            r["resumed"] = True
            return r
    out.mkdir(parents=True, exist_ok=True)
    from .population import load_market_cache
    m = load_market_cache(Path(market_dir))
    try:
        res = Task(m, Path(fcache), cfg, oracle, fold, out).run()
    except Exception as e:                                     # explicit error status, never a zero result
        import traceback
        res = {"oracle_id": oracle["oracle_id"], "fold_id": fold["fold_id"], "role": fold["role"],
               "status": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    res["key"] = key
    res["pid"] = os.getpid()
    from .population import _peak_rss_mb
    res["peak_rss_mb"] = _peak_rss_mb()
    from hlhist.io import atomic_write_json
    atomic_write_json(res, res_path)
    return res
