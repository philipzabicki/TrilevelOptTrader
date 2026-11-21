"""Teacher side of one trial of the external optimiser: exact Oracle paths and soft targets per outer fold
(docs/oracle_external_opt_contract.md §4).

    fold_K(p, a_ns, b_ns)        K = floor(f * D) of the horizon [a, b) (None = unlimited)
    reference(...)               exact mtm_v2 optimum of (K, h_min) on dev rows [a, b) from FLAT / 10 000 USDC
                                 (oracle_budget.solve_family via students/teacher.reference, replay-checked); cached
                                 under a key of range, actual K or unlimited, h_min, teacher code and data hash -
                                 tau and W never enter; no counterfactual action table is built
    fold_labels(...)             soft targets FLAT / LONG / SHORT of the fold's training range from the joint v2
                                 builder on that fold's own training path, with the sampled tau and W

Only this module (and the reference economics of the replay) reads f / h_min / K. Nothing reads the 216-teacher
archive or its registry: a teacher is addressed by space.teacher_id of its sampled parameters."""
from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import common as C
from . import space as S

LABELS_VERSION = "xo-labels-1.0"
REF_VERSION = "xo-ref-1.0"


def fold_K(p: dict, a_ns: int, b_ns: int):
    """Openings budget of the horizon [a_ns, b_ns) by the Oracle-family contract (exact rational arithmetic)."""
    from ..oracle_family import K_of
    if p["f_mode"] == S.UNLIMITED:
        return None
    return K_of(p["f"], Fraction(int(b_ns) - int(a_ns), 86_400 * 10 ** 9))


def ref_tag(K, h: int) -> str:
    return f"{'unl' if K is None else 'K' + str(int(K))}_h{int(h)}"


def ref_name(kind: str, a: int, b: int) -> str:
    return f"{kind}_r{int(a)}_{int(b)}"


def ref_key(grid) -> str:
    """Teacher code hash + market data hash + version (the cache never mixes another solver, data or terminal)."""
    from .. import oracle_common as oc
    from ..students import v2common as V
    if not hasattr(grid, "_xo_data_hash"):
        grid._xo_data_hash = oc.data_hash(grid.m)
    return C.sha_obj({"teacher_code": V.code_hash(V.MOD_TEACHER), "data": grid._xo_data_hash, "v": REF_VERSION,
                      "terminal": V.TERMINAL})


def _load_ref(out: Path, name: str, tag: str, key: str):
    import polars as pl
    from ..students.teacher import _trades_of
    fj, fp = out / f"ref_{name}_{tag}.json", out / f"ref_{name}_{tag}.parquet"
    if fj.exists() and fp.exists():
        r = C.jread(fj)
        if r.get("key") == key and r.get("complete"):
            return dict(r, trades=_trades_of(pl.read_parquet(fp)), file=C.rel(fp))
    return None


def reference(cfg: dict, grid, a: int, b: int, kind: str, K, h: int, threads: int, compute: bool = True,
              with_grid: bool = True, log=C.log, *, equity_row: int | None = None) -> dict | None:
    """Exact optimum of (K, h) on dev rows [a, b) (see module doc). Inactive budget: when the unlimited optimum of
    the same range and h uses <= K openings it is the optimum of K (the first branch of solve_family); the unlimited
    reference is then reused. With equity_row, the full-development reference is solved directly and retains
    the closing equity at that row from the continuous account. Returns the record + trades (+ g, hz when with_grid)."""
    from ..students import teacher as T
    out = C.shared_dir(cfg, "references")
    name, key = ref_name(kind, a, b), ref_key(grid)
    full = equity_row is not None
    if full:
        if a != 0 or b != grid.n:
            raise ValueError("continuous equity is reserved for the full development reference")
        # The teacher's eval format persists the already replayed equity path.
        name, key = "eval", C.sha_obj([key, kind, a, b])
    tag = ref_tag(K, h)
    r = _load_ref(out, name, tag, key)
    hz = g = None
    if r is None and K is not None and not full:
        u = _load_ref(out, name, ref_tag(None, h), key)
        if u is None and compute:
            u = reference(cfg, grid, a, b, kind, None, h, threads, True, False, log)
        if u is not None and int(u["n_trades"]) <= int(K) and u["status"] == "EXACT":
            r = dict(u, alias_of=ref_tag(None, h), requested_K=int(K),
                     alias_rule="unlimited optimum fits the budget (solve_family: unlimited_fits_budget)")
    newly_solved = r is None
    if newly_solved:
        if not compute:
            return None
        hz, g = (grid.hz, grid.g) if full else grid.sub(a, b)
        t0 = time.perf_counter()
        r = T.reference(name, tag, g, hz, K, int(h), out, int(threads), key)
        if r["K"] != K or r["h_eff"] != int(h) or r["terminal_semantics"] != "mtm_v2":
            raise RuntimeError(f"reference {name}/{tag}: K / h / terminal")
        r = dict(r, file=C.rel(out / f"ref_{name}_{tag}.parquet"))
        log(f"  reference {name} {tag}: {r['status']} {r['n_trades']} trades, {time.perf_counter() - t0:.1f}s")
    r = dict(r, rows=[int(a), int(b)], tag=tag, requested_K=K)
    if full:
        import polars as pl
        if compute and "cache_object" not in r:
            from .oracle_cache import intern
            r["cache_object"] = intern(out, tag, r["trades"], preserve_existing=not newly_solved)
        equity = pl.scan_parquet(out / f"ref_eval_{tag}_equity.parquet").select("equity").slice(equity_row, 1)
        r["equity_before_replay"] = float(equity.collect().item())
    r["source_sha256"] = C.sha_file(C.ROOT / r["file"])
    if with_grid:
        if g is None:
            hz, g = (grid.hz, grid.g) if full else grid.sub(a, b)
        r.update(g=g, hz=hz)
    return r


def fold_rows(grid, fold: dict) -> tuple[int, int]:
    return grid.row(fold["train"][1]), grid.row(fold["valid"][1])


def fold_references(cfg: dict, grid, p: dict, fold: dict, threads: int, compute: bool = True,
                    with_grid: bool = True, log=C.log) -> tuple[dict | None, dict | None]:
    """(training path on [history start, train end), validation path on [train end, valid end) from FLAT)."""
    te, ve = fold_rows(grid, fold)
    h = int(p["h_min"])
    K_tr = fold_K(p, grid.history_ns, grid.history_ns + te * C.NS_MIN)
    K_va = fold_K(p, grid.history_ns + te * C.NS_MIN, grid.history_ns + ve * C.NS_MIN)
    tr = reference(cfg, grid, 0, te, "train", K_tr, h, threads, compute, with_grid, log)
    va = reference(cfg, grid, te, ve, "valid", K_va, h, threads, compute, with_grid, log)
    return tr, va


def ref_meta(r: dict) -> dict:
    keep = ("key", "K", "h_eff", "status", "objective", "log_opt", "n_trades", "open_at_end", "replay_equity_final",
            "replay_rel", "seconds", "rows", "tag", "requested_K", "alias_of", "file", "source_sha256", "cache_object")
    return {k: r[k] for k in keep if k in r}


# ------------------------------------------------------------------------------------------------ soft targets
def label_dir(cfg: dict, tid: str, k: int) -> Path:
    return C.fold_dir(cfg, tid, k) / "labels"


def load_labels(cfg: dict, tid: str, k: int) -> dict | None:
    """Versioned access to the fold's soft targets of this run: {'q': (L, 3) float32 of rows [0, L), manifest}."""
    import polars as pl
    d = label_dir(cfg, tid, k)
    man = C.jread(d / "manifest.json")
    if not man or not man.get("complete"):
        return None
    if C.sha_file(d / "labels.parquet") != man["file_sha256"]:
        raise RuntimeError(f"{d}: labels differ from their manifest")
    df = pl.read_parquet(d / "labels.parquet")
    q = np.ascontiguousarray(np.column_stack([df[c].to_numpy() for c in ("q_flat", "q_long", "q_short")]),
                             dtype=np.float32)
    return {"q": q, "manifest": man}


def fold_labels(cfg: dict, grid, p: dict, tid: str, fold: dict, ref_tr: dict, te_cfg: dict, force: bool = False,
                log=C.log) -> dict:
    """Soft targets of all rows [0, L) of the fold's training range (support = rows >= warm) with the sampled tau and
    W; market slice [history start, train end) only. Checks of the project: export gate (mass, marginals, float32),
    source witness in its domain, alignment with the reference side. Target engineering receives the trade list and
    the market slice only (never f / K / h_min)."""
    import polars as pl
    from hlhist.io import atomic_write_parquet
    from ..target_eng import costs_v1 as CV
    from ..target_eng import joint_shift as JS
    from ..target_eng import run as TE
    from ..target_eng import shift_profiles as SP
    from ..target_eng import soft_labels as SL
    from ..target_eng.soft_ce import validate_targets
    from ..students.market_only import labels as LB
    k = int(fold["fold"])
    te = grid.row(fold["train"][1])
    g_tr = ref_tr["g"]
    L = int(g_tr.L)
    W, tau = int(p["W"]), float(p["tau"])
    T = {}
    t = time.perf_counter()
    ca = CV.build_cost_arrays(grid.m.slice(0, te), L)
    T["cost_arrays_s"] = time.perf_counter() - t
    if ca.n != te or ca.L != L or L > te - 1:
        raise RuntimeError(f"{tid} fold {k}: cost arrays n {ca.n} / L {ca.L} vs train end row {te} / L {L}")
    kd = {"v": LABELS_VERSION, "data_key": ca.meta["data_key"], "source_sha256": ref_tr["source_sha256"],
          "range_rows": [0, te], "terminal_minute": L, "terminal": CV.TERMINAL,
          "code_key": TE.code_key(TE.CODE_FILES_JOINT), "policy_hash": CV.policy_hash(CV.POLICY_V2),
          "fee_policy": CV.FEE_POLICY, "funding_policy": CV.FUNDING_POLICY_V2, "method": JS.METHOD,
          "labels": JS.LABELS, "tau_hex": tau.hex(), "shift_range": [-W, W], "warm": int(grid.warm)}
    key = C.sha_obj(kd)
    od = label_dir(cfg, tid, k)
    old = C.jread(od / "manifest.json")
    if old and old.get("complete") and old.get("key") == key and not force:
        return dict(load_labels(cfg, tid, k), cached=True)
    trades = ref_tr["trades"]
    M2 = 2 * len(trades)
    B = 2 * W + 1
    chunk = 8192 if M2 * B * B * 8 > 2 * 2 ** 30 else None
    t = time.perf_counter()
    r = JS.joint_inference(ca, trades, -W, W, tau, chunk_layers=chunk)
    T["joint_s"] = time.perf_counter() - t
    T["joint_phases"] = r["timing"]
    if r["tau"] != tau or r["d_min"] != -W or r["d_max"] != W:
        raise RuntimeError("kernel parameters differ from the proposal")
    t = time.perf_counter()
    summ = JS.pair_count_summary(r)
    q32, f32 = TE.to_float32(r["q"])
    gate = TE.export_gate({"joint": {"checks": te_cfg["joint"]["checks"]}}, r, summ, f32)
    Mev = int(r["M"])
    if Mev and not bool(r["dom"][:, W].all()):
        gate["reasons"].append("source witness (zero shift) outside its domain")
    if Mev > 1 and not bool(np.all(np.diff(r["events"]["u"]) > 0)):
        gate["reasons"].append("source events not strictly increasing")
    if gate["reasons"]:
        gate["status"] = "INCOMPLETE"
    sa = SP.side_after(trades, ca.n)
    side_ref = LB.reference_side(g_tr, trades)
    align = bool(np.array_equal(sa, side_ref))
    rows = LB.support_rows(g_tr.n, L, grid.warm)
    q = np.ascontiguousarray(q32[rows])
    validate_targets(q)
    rows_ok = bool(len(q32) == L and int(rows[0]) == grid.warm and int(rows[-1]) == L - 1)
    end_ok = LB.check_label_end(grid.minutes, rows, fold["train"][1])
    if not (align and rows_ok and end_ok and gate["status"] == "COMPLETE"):
        raise RuntimeError(f"{tid} fold {k}: labels refused (alignment {align}, rows {rows_ok}, label end {end_ok}, "
                           f"gate {gate})")
    hard = LB.side_class(sa[rows + 1])
    mx = q.max(axis=1)
    T["checks_s"] = time.perf_counter() - t
    t = time.perf_counter()
    trow = np.arange(L, dtype=np.int64)
    lab = pl.DataFrame({"row": trow.astype(np.int32), "decision_ns": ca.t_ns[:L], "label_minute_ns": ca.t_ns[1:L + 1],
                        "in_support": trow >= grid.warm, "q_flat": q32[:, 0], "q_long": q32[:, 1],
                        "q_short": q32[:, 2], "source_class": SL.side_class(sa[1:L + 1])})
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(lab, od / "labels.parquet")
    T["write_s"] = time.perf_counter() - t
    man = {"t": C.now(), "kind": "extopt_fold_soft_labels", "version": LABELS_VERSION, "key": key, "key_fields": kd,
           "teacher_id": tid, "teacher_id_role": "file addressing only (not an entry of the 216 archive)",
           "fold": k, "train_utc": fold["train_utc"], "valid_utc": fold["valid_utc"],
           "tau": tau, "tau_hex": tau.hex(), "W": W, "chunk_layers": chunk,
           "source": ref_meta(ref_tr), "n_trades": int(len(trades)), "n_events": Mev,
           "period": {"rows": [0, te], "terminal_minute": L, "end_exclusive": fold["train_utc"][1],
                      "validation_block": "not read", "holdout": "not read"},
           "support": {"rows": [int(rows[0]), int(rows[-1]) + 1], "count": int(len(rows))},
           "alignment_with_reference_side": align, "checks": r["checks"], "float32": f32, "export_status": gate,
           "pair_counts": summ, "logZ_rel_to_source": r["logZ"],
           "support_stats": {"soft_share": float((mx < 1 - 1e-6).mean()),
                             "argmax_q_equals_hard_label_share_diagnostic": float((q.argmax(axis=1) == hard).mean()),
                             "class_mass_mean": {nm: float(q[:, c].mean()) for c, nm in enumerate(SL.CLASS_NAMES)}},
           "file": C.rel(od / "labels.parquet"), "file_sha256": C.sha_file(od / "labels.parquet"), "timing": T,
           "complete": True}
    C.jwrite(man, od / "manifest.json")
    log(f"  {tid} fold {k}: labels {Mev} changes, W {W}, tau {tau:.3g}, soft rows "
        f"{man['support_stats']['soft_share']:.3f}, joint {T['joint_s']:.2f}s")
    return {"q": q32, "manifest": man, "cached": False}
