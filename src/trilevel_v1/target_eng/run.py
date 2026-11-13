"""CLI of the soft-position target engineering (configs/target_engineering_soft_position_v1.json, protocol v2).

    python -m trilevel_v1.target_eng.run                      status (nothing is computed)
    ... --export-labels [--oracles A B] [--force]             joint shift distribution (policy v2, approved tau) and
                                                              the complete minute labels of the development sources
    ... --bench [--oracles A B] [--repeats N] [--chunk C]     the same + timing per phase (JIT, warm repeats), RAM
    ... --profiles-v1 [--force]                               historical raw single-event profiles of stage v1

The approved planning decisions (tau = 0.001 common_fixed, ±15 min, joint method, funding v2) are validated against
the config before anything is computed; a missing / different value refuses (exit 2) - no fallback scale.
Outputs (atomic files, manifest last; new directory per key): <root>/joint_labels/<oracle>__<range>__<key>/
{labels,event_marginals,events}.parquet + manifest.json; <root>/bench_<utc>.json. Stage-v1 raw profiles stay in
<root_v1>/raw_profiles. Nothing of the finished campaigns is read for writing or overwritten."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json, atomic_write_parquet

from ..students import common as C
from . import costs_v1 as CV
from . import joint_shift as JS
from . import shift_profiles as SP
from . import soft_labels as SL
from .sources import DevMarket, development_source

CONFIG = Path(os.environ.get("TRILEVEL_TE_CONFIG", C.ROOT / "configs" / "target_engineering_soft_position_v1.json"))
HERE = Path(__file__).resolve().parent
CODE_FILES = ("costs_v1.py", "shift_profiles.py")
CODE_FILES_JOINT = ("costs_v1.py", "shift_profiles.py", "soft_labels.py", "joint_shift.py")

# The approved planning decisions (instruction v2, user approval 2026-11-13). The config must state exactly these;
# any difference refuses the export (a change needs the user's agreement and a new record here and in the config).
APPROVED_TAU = {"value": 0.001, "scope": "common_fixed", "units": "log_growth",
                "provenance": "user_approved_planning_decision", "approved_on": "2026-11-13", "tuned": False,
                "revision_requires_user_agreement": True}
APPROVED_SHIFT = {"d_min": -15, "d_max": 15, "provenance": "user_planning_assumption"}
APPROVED_METHODS = {"collision": JS.METHOD, "labels": JS.LABELS, "scoring_policy": CV.SCORING_POLICY_V2,
                    "funding_policy": CV.FUNDING_POLICY_V2}


class DecisionError(ValueError):
    pass


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


def code_key(files=CODE_FILES) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:16]


def validate_decisions(cfg: dict) -> dict:
    """The approved settings exactly as recorded; raises DecisionError otherwise (no default, no fallback)."""
    t = cfg.get("tau")
    if not isinstance(t, dict):
        raise DecisionError("config has no tau record")
    for k, v in APPROVED_TAU.items():
        if k not in t or t[k] != v or type(t[k]) is not type(v):
            raise DecisionError(f"tau.{k} = {t.get(k)!r} differs from the approved {v!r} "
                                "(a change needs the agreement of the user)")
    sr = cfg.get("shift_range", {})
    for k, v in APPROVED_SHIFT.items():
        if sr.get(k) != v:
            raise DecisionError(f"shift_range.{k} = {sr.get(k)!r} differs from the approved {v!r}")
    am = cfg.get("approved_methods", {})
    for k, v in APPROVED_METHODS.items():
        if am.get(k) != v:
            raise DecisionError(f"approved_methods.{k} = {am.get(k)!r} differs from the implemented {v!r}")
    if cfg.get("scoring", {}).get("scoring_policy") != CV.SCORING_POLICY_V2:
        raise DecisionError("scoring.scoring_policy is not the approved continuous_shift_score_v2")
    und = {k: v for k, v in cfg.get("undecided", {}).items() if k != "note"}
    if any(v is None for v in und.values()):
        raise DecisionError(f"undecided settings left: {sorted(und)}")
    return {"tau": float(t["value"]), "d_min": int(sr["d_min"]), "d_max": int(sr["d_max"])}


def planning_decisions(cfg: dict) -> dict:
    """Registry of the planning decisions for manifests / reports (contract §2)."""
    t = cfg["tau"]
    return {
        "tau": {**{k: t[k] for k in APPROVED_TAU}, "meaning": (
            "economic softness of the schedule distribution (weight exp(-R / tau) of a loss R in log growth); a "
            "planning decision of the user - not a theoretical constant, not derived from data, not a proven optimum; "
            "not tuned (no HPO, no validation); a change needs the agreement of the user and gives a new label key"),
            "scope_note": "common to all Oracles; this export covers the two approved development sources"},
        "shift_range": {"d_min": cfg["shift_range"]["d_min"], "d_max": cfg["shift_range"]["d_max"],
                        "provenance": cfg["shift_range"]["provenance"],
                        "meaning": "earlier working planning assumption (stage v1), not an invariant of the method"},
        "collisions": {"method": JS.METHOD, "provenance": "user_approved_planning_decision", "approved_on": "2026-11-13"},
        "funding_boundary": {"policy": CV.FUNDING_POLICY_V2, "provenance": "user_approved_planning_decision",
                             "approved_on": "2026-11-13"},
        "text": cfg.get("planning_decisions", {}),
    }


def export_gate(cfg: dict, r: dict, summary: dict, f32: dict | None = None) -> dict:
    """COMPLETE only for a fully priced family whose technical checks hold the pre-declared tolerances."""
    tol = cfg["joint"]["checks"]
    c = r["checks"]
    reasons = []
    if summary.get("pricing_failures", 0):
        reasons.append(f"pricing failures in the family: {summary['pricing_failures']} pairs / end factors "
                       "(unpriced funding, non-positive or non-finite multiplier) - the complete family cannot be priced")
    if not c.get("labels_finite", False) or c.get("labels_min", 0.0) < 0.0:
        reasons.append("labels not finite / negative")
    if c.get("labels_max_abs_mass_err", 0.0) > tol["label_mass_atol"]:
        reasons.append(f"label mass error {c['labels_max_abs_mass_err']:.3g} > {tol['label_mass_atol']}")
    if r["M"]:
        if not c.get("rho_finite", False) or c.get("rho_min", 0.0) < 0.0:
            reasons.append("marginals not finite / negative")
        if c["rho_max_abs_mass_err"] > tol["rho_mass_atol"]:
            reasons.append(f"marginal mass error {c['rho_max_abs_mass_err']:.3g} > {tol['rho_mass_atol']}")
        if c["logZ_fwd_bwd_abs_diff"] > tol["logZ_fwd_bwd_atol"]:
            reasons.append(f"log Z forward / backward differ by {c['logZ_fwd_bwd_abs_diff']:.3g}")
        for k in ("pair_marginal_row_vs_rho_max_abs", "pair_marginal_col_vs_rho_max_abs"):
            if c.get(k, 0.0) > tol["pair_marginal_vs_rho_atol"]:
                reasons.append(f"{k} {c[k]:.3g} > {tol['pair_marginal_vs_rho_atol']}")
        if c.get("rho_outside_domain_max", 0.0) != 0.0:
            reasons.append("mass outside the domains")
        if not (c.get("support_lo_increasing") and c.get("support_hi_increasing")):
            reasons.append("supports of the marginals not ordered")
    if f32 is not None:
        if f32["max_abs_conversion_err"] > tol["float32_conversion_atol"]:
            reasons.append(f"float32 conversion error {f32['max_abs_conversion_err']:.3g}")
        if f32["max_abs_mass_err"] > tol["float32_mass_atol"]:
            reasons.append(f"float32 mass error {f32['max_abs_mass_err']:.3g}")
        if f32["min"] < 0.0:
            reasons.append("float32 labels negative")
    return {"status": "COMPLETE" if not reasons else "INCOMPLETE", "reasons": reasons, "tolerances": tol}


def now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def profile_key(src: dict, ca: CV.CostArrays, d_min: int, d_max: int) -> tuple[str, dict]:
    k = {"data_key": ca.meta["data_key"], "source_sha256": src["source_sha256"], "range_ns": src["range_ns"],
         "terminal_minute": ca.L, "code_key": code_key(), "policy": CV.POLICY, "policy_hash": CV.policy_hash(),
         "terminal": CV.TERMINAL, "shift_range": [int(d_min), int(d_max)], "grid": "1 minute"}
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:16], k


def _peak_gb() -> float | None:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", getattr(mi, "rss", 0)) / 2 ** 30, 3)
    except Exception:
        return None


def _git() -> dict:
    import subprocess

    def g(*a):
        try:
            return subprocess.run(["git", *a], cwd=C.ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    return {"head": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain"))}


def env_info() -> dict:
    from importlib import metadata
    out = {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
           "processor": platform.processor(), "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS")}
    for d in ("numpy", "numba", "polars", "torch"):
        try:
            out[d] = metadata.version(d)
        except metadata.PackageNotFoundError:
            out[d] = None
    try:
        import numba
        out["numba_threads"] = int(numba.get_num_threads())
    except Exception:
        pass
    try:
        import psutil
        out["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    return out


# ------------------------------------------------------------------------------------------------ diagnostics
def diagnostics(prof: dict, ca: CV.CostArrays) -> dict:
    st, dG = prof["status"], prof["dG"]
    ev = prof["events"]
    d = np.arange(prof["d_min"], prof["d_max"] + 1)
    M, B = st.shape
    ok = st == SP.OK
    out = {"events": int(M), "candidates": int(M * B), "status": SP.status_counts(st),
           "events_by_kind": {SP.KIND_NAMES[i]: int((ev["kind"] == i).sum()) for i in range(3)},
           "coverage_ok": float(ok.mean()) if M else None,
           "events_all_scored": int(ok.all(axis=1).sum()) if M else 0,
           "events_with_pending_funding": int((st == SP.PENDING_FUNDING).any(axis=1).sum()) if M else 0}
    if not M:
        return out
    cand = ev["u"][:, None] + d[None, :]
    cc = np.clip(cand, 0, ca.n - 1)
    out["ok_at_settlement_minute"] = int((ok & ca.has_settle[cc]).sum())
    out["ok_at_fee_uncertain_minute"] = int((ok & ca.fee_uncertain[cc]).sum())
    out["pending_by_kind"] = {SP.KIND_NAMES[i]: int(((st == SP.PENDING_FUNDING) & (ev["kind"] == i)[:, None]).sum())
                              for i in range(3)}
    z = d == 0
    out["dG_at_zero_max_abs"] = float(np.nanmax(np.abs(dG[:, z]))) if ok[:, z].any() else None
    nz = ok & ~z[None, :]
    pos = nz & (dG > 0)
    out["ok_nonzero_shift_candidates"] = int(nz.sum())
    out["positive_dG_candidates"] = int(pos.sum())
    out["events_source_not_max"] = int(pos.any(axis=1).sum())
    best = np.where(ok, dG, -np.inf)
    arg = d[np.argmax(best, axis=1)]
    has = ok.any(axis=1)
    out["argmax_delta_hist"] = {int(k): int(v) for k, v in zip(*np.unique(arg[has], return_counts=True))}
    out["max_dG_quantiles"] = _q(np.max(best, axis=1)[has])
    rng = np.where(ok, dG, np.nan)
    with np.errstate(all="ignore"):
        span = np.nanmax(rng, axis=1) - np.nanmin(rng, axis=1)
    out["per_event_dG_span_quantiles"] = _q(span[has])
    out["dG_by_shift_quantiles"] = {int(x): _q(dG[ok[:, i], i]) for i, x in enumerate(d) if x in (-15, -5, -1, 1, 5, 15)}
    # asymmetry: dG(+k) - dG(-k) of events with both scored
    asym = {}
    for k_ in range(1, min(-prof["d_min"], prof["d_max"]) + 1):
        ip, im = int(np.flatnonzero(d == k_)[0]), int(np.flatnonzero(d == -k_)[0])
        both = ok[:, ip] & ok[:, im]
        diff = dG[both, ip] - dG[both, im]
        asym[k_] = {"n": int(both.sum()), "median": float(np.median(diff)) if both.any() else None,
                    "share_abs_gt_1e-6": float((np.abs(diff) > 1e-6).mean()) if both.any() else None}
    out["asymmetry_plus_minus"] = asym
    col = SL.collisions(prof)
    out["collisions"] = {k: col[k] for k in ("n_events", "n_pairs", "n_involved", "share_involved",
                                             "n_groups_colliding", "max_group", "median_group_of_involved")}
    gap = np.diff(ev["u"]) if M > 1 else np.zeros(0)
    out["neighbour_gap_minutes_quantiles"] = _q(gap)
    return out


def _q(x) -> dict | None:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    qs = np.quantile(x, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    return {"n": int(len(x)), **{k: float(v) for k, v in zip(("min", "q10", "q25", "median", "q75", "q90", "max"), qs)}}


def examples(prof: dict, ca: CV.CostArrays, n_col: int = 3, n_pend: int = 6) -> dict:
    """Small concrete cases for the decisions: colliding groups and funding-pending candidates."""
    st, dG = prof["status"], prof["dG"]
    ev = prof["events"]
    d = np.arange(prof["d_min"], prof["d_max"] + 1)
    col = SL.collisions(prof)
    out = {"collisions": [], "funding_pending": []}
    seen = set()
    for k in np.flatnonzero(col["involved"]):
        g = int(col["group"][k])
        if g in seen:
            continue
        seen.add(g)
        ks = np.flatnonzero(col["group"] == g)[:4]
        out["collisions"].append({"group_size": int(col["group_size"][g]), "events": [
            {"event": int(i), "kind": SP.KIND_NAMES[ev["kind"][i]], "from": int(ev["from_side"][i]),
             "to": int(ev["to_side"][i]), "u_iso": C.ns_iso(int(ca.t_ns[ev["u"][i]])), "u_row": int(ev["u"][i]),
             "cand_span_rows": [int(col["cmin"][i]), int(col["cmax"][i])],
             "statuses": {SP.STATUS_NAMES[s]: int(c) for s, c in zip(*np.unique(st[i], return_counts=True))}}
            for i in ks]})
        if len(out["collisions"]) >= n_col:
            break
    kk, bb = np.nonzero(st == SP.PENDING_FUNDING)
    for k, b in list(zip(kk, bb))[:n_pend]:
        c = int(ev["u"][k] + d[b])
        out["funding_pending"].append({
            "event": int(k), "kind": SP.KIND_NAMES[ev["kind"][k]], "from": int(ev["from_side"][k]),
            "to": int(ev["to_side"][k]), "delta": int(d[b]), "c_iso": C.ns_iso(int(ca.t_ns[c])),
            "F_ref_rate_sum": float(ca.Fm[c]),
            "diag": {nm: (None if not np.isfinite(prof["dG_diag"][k, b, i]) else float(prof["dG_diag"][k, b, i]))
                     for i, nm in enumerate(SP.DIAG_NAMES)}})
    return out


def shift_curve_table(prof: dict):
    """Per (kind, delta): number of scored candidates and quantiles of dG (for the report figures)."""
    import polars as pl
    st, dG = prof["status"], prof["dG"]
    ev = prof["events"]
    d = np.arange(prof["d_min"], prof["d_max"] + 1)
    rows = []
    for kind in (-1, 0, 1, 2):
        sel = np.ones(len(ev["u"]), bool) if kind < 0 else ev["kind"] == kind
        for i, x in enumerate(d):
            v = dG[sel & (st[:, i] == SP.OK), i]
            q = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(v) else [np.nan] * 5
            rows.append({"kind": "ALL" if kind < 0 else SP.KIND_NAMES[kind], "delta": int(x), "n_ok": int(len(v)),
                         "n_events": int(sel.sum()), "q10": q[0], "q25": q[1], "median": q[2], "q75": q[3],
                         "q90": q[4], "mean": float(v.mean()) if len(v) else np.nan})
    return pl.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ build / bench
def _jit_warm() -> float:
    """First call of the kernels on a tiny synthetic period (compile or numba-cache load), timed alone."""
    from ..market import Market
    t0 = time.perf_counter()
    n = 64
    t = np.datetime64("2026-01-01T00:00", "ns").astype(np.int64) + np.arange(n, dtype=np.int64) * 60_000_000_000
    px = np.full(n, 100.0)
    m = Market(t, px, px, px, px, np.ones(n, bool), px, px, px, np.array([t[10] + 1000], np.int64), np.array([1e-5]),
               np.array([100.0]), np.zeros(1, np.int8), np.zeros(1, bool))
    ca = CV.build_cost_arrays(m, n - 1)
    tr = np.array([(5, 20, 1, False), (20, 40, -1, False)], dtype=[("entry", np.int64), ("exit", np.int64),
                                                                    ("side", np.int8), ("terminal", np.bool_)])
    pr = SP.build_profiles(ca, tr, -3, 3, CV.SCORING_POLICY)
    SP.build_profiles(ca, tr, -3, 3, CV.SCORING_POLICY_V2)
    JS.joint_inference(ca, tr, -3, 3, 1.0, chunk_layers=1)          # compile only (tau value irrelevant here)
    # label kernel compiled on uniform weights (no tau is involved here)
    M, B = pr["status"].shape
    W = np.full((M, B), 1.0 / B)
    q, rs = np.empty((n - 1, 3)), np.zeros(n - 1, np.int8)
    col = SL.collisions(pr)
    sc = SL.side_class(SP.side_after(tr, n))
    SL._labels(n - 1, sc, pr["events"]["u"], SL.side_class(pr["events"]["from_side"]),
               SL.side_class(pr["events"]["to_side"]), col["cmin"], col["cmax"], W, pr["d_min"],
               np.zeros(M, np.int8), q, rs)
    return time.perf_counter() - t0


def build_one(cfg: dict, dm: DevMarket, oracle: str, force: bool = False, repeats: int = 0, log=print) -> dict:
    T = {}
    t = time.perf_counter()
    src = development_source(cfg, oracle)
    T["source_read_s"] = time.perf_counter() - t
    t = time.perf_counter()
    ca = CV.build_cost_arrays(dm.m, dm.L)
    T["cost_arrays_s"] = time.perf_counter() - t
    dmin, dmax = int(cfg["shift_range"]["d_min"]), int(cfg["shift_range"]["d_max"])
    key, kd = profile_key(src, ca, dmin, dmax)
    out = C.ROOT / cfg["run"]["root_v1"] / "raw_profiles" / f"{oracle}__{src['range']}__{key}"
    mf = out / "manifest.json"
    if mf.exists() and not force and not repeats:
        m = json.loads(mf.read_text())
        if m.get("complete") and m.get("key") == key:
            log(f"  {oracle}: cached {out.name}")
            return m
    t = time.perf_counter()
    ev = SP.events_of(src["trades"], ca.L)
    T["events_s"] = time.perf_counter() - t
    t = time.perf_counter()
    prof = SP.build_profiles(ca, src["trades"], dmin, dmax, CV.SCORING_POLICY)
    T["kernel_first_s"] = time.perf_counter() - t
    warm = []
    for _ in range(repeats):
        t = time.perf_counter()
        p2 = SP.build_profiles(ca, src["trades"], dmin, dmax, CV.SCORING_POLICY)
        warm.append(time.perf_counter() - t)
    if repeats:
        same = (np.array_equal(p2["status"], prof["status"]) and np.array_equal(p2["dG"], prof["dG"], equal_nan=True))
        if not same:
            raise RuntimeError("repeat of the kernel differs")
        T["kernel_warm_s"] = {"n": repeats, "median": float(np.median(warm)), "min": float(np.min(warm)),
                              "max": float(np.max(warm))}
    t = time.perf_counter()
    pf, ef = SP.profile_frame(prof, ca), SP.event_frame(prof, ca)
    T["tables_s"] = time.perf_counter() - t
    t = time.perf_counter()
    diag = diagnostics(prof, ca)
    exm = examples(prof, ca)
    curves = shift_curve_table(prof)
    T["diagnostics_s"] = time.perf_counter() - t
    # index alignment: side series of the events / trades == labels.reference_side of the existing pipeline
    t = time.perf_counter()
    sa = SP.side_after(src["trades"], ca.n)
    from .. import oracle_budget as ob
    from ..market import horizon
    from ..students.market_only.labels import reference_side
    g = ob.prepare(horizon(dm.m), terminal="mtm_v2")
    ref = reference_side(g, src["trades"])
    align_ok = bool(np.array_equal(sa, ref))
    del g
    T["alignment_check_s"] = time.perf_counter() - t
    if not align_ok:
        raise RuntimeError(f"{oracle}: side series differs from labels.reference_side")
    t = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(pf, out / "profiles.parquet")
    atomic_write_parquet(ef, out / "events.parquet")
    atomic_write_parquet(curves, out / "shift_curves.parquet")
    T["write_s"] = time.perf_counter() - t
    G_src = SP.source_log_growth(prof)
    man = {"t": now(), "kind": "raw_shift_profiles", "protocol_version": cfg["protocol_version"], "key": key,
           "key_fields": kd, "oracle_id": oracle, "oracle_id_role": "provenance / file addressing only",
           "source": {k: v for k, v in src.items() if k not in ("trades", "seconds")},
           "period": {"range": src["range"], "rows": [0, ca.n], "start": C.ns_iso(int(ca.t_ns[0])),
                      "end_exclusive": C.ns_iso(int(ca.t_ns[-1]) + 60_000_000_000), "terminal_minute": ca.L,
                      "terminal_iso": C.ns_iso(int(ca.t_ns[ca.L]))},
           "cost_arrays": ca.meta, "scoring_policy": CV.POLICY, "shift_range": cfg["shift_range"],
           "source_G_new_policy": G_src, "n_trades": src["n_trades"], "n_events": int(len(ev["u"])),
           "diagnostics": diag, "examples": exm, "alignment_with_reference_side": align_ok,
           "files": {"profiles": "profiles.parquet", "events": "events.parquet", "shift_curves": "shift_curves.parquet"},
           "labels_status": "NOT_EXPORTED: tau, collision policy and funding boundary semantics undecided",
           "timing": T, "peak_rss_gb": _peak_gb(), "git": _git(), "complete": True}
    atomic_write_json(man, mf)
    log(f"  {oracle}: {src['n_trades']} trades, {len(ev['u'])} events, kernel {T['kernel_first_s']:.3f}s, "
        f"OK {diag['status']['OK']}/{diag['candidates']}, pending {diag['status']['PENDING_FUNDING_SEMANTICS']} -> {out.name}")
    return man


def run_profiles(cfg: dict, oracles: list[str], force: bool, repeats: int) -> dict:
    t0 = time.perf_counter()
    jit = _jit_warm()
    t = time.perf_counter()
    dm = DevMarket(cfg)
    t_market = time.perf_counter() - t
    res = {}
    for o in oracles:
        res[o] = build_one(cfg, dm, o, force=force, repeats=repeats)
    out = {"t": now(), "kind": "bench" if repeats else "profiles", "env": env_info(), "git": _git(),
           "jit_first_call_s": jit, "market_load_s": t_market, "market_load_frozen_s": dm.t_load,
           "minutes": dm.n, "terminal_minute": dm.L, "data_hash": dm.data_hash,
           "sources": {o: {"dir": f"raw_profiles/{o}__development__{m['key']}", "timing": m["timing"],
                           "n_trades": m["n_trades"], "n_events": m["n_events"],
                           "candidates": m["diagnostics"]["candidates"], "status": m["diagnostics"]["status"]}
                       for o, m in res.items()},
           "total_s": time.perf_counter() - t0, "peak_rss_gb": _peak_gb()}
    if repeats:
        stamp = out["t"][:19].replace(":", "").replace("-", "")
        atomic_write_json(out, C.ROOT / cfg["run"]["root_v1"] / f"bench_{stamp}.json")
    return out


def status(cfg: dict) -> dict:
    r1 = C.ROOT / cfg["run"]["root_v1"] / "raw_profiles"
    r2 = C.ROOT / cfg["run"]["root"] / "joint_labels"
    done1 = sorted(p.name for p in r1.glob("*") if (p / "manifest.json").exists()) if r1.exists() else []
    done2 = {}
    if r2.exists():
        for p in sorted(r2.glob("*")):
            if (p / "manifest.json").exists():
                done2[p.name] = json.loads((p / "manifest.json").read_text())["export_status"]["status"]
    try:
        dec = validate_decisions(cfg)
    except DecisionError as e:
        dec = {"error": str(e)}
    return {"raw_profiles_v1_historical": done1, "joint_labels": done2, "approved_decisions": dec}


# ------------------------------------------------------------------------------------------------ joint (v2)
def joint_key(src: dict, ca: CV.CostArrays, dec: dict, cfg: dict) -> tuple[str, dict]:
    k = {"data_key": ca.meta["data_key"], "source_sha256": src["source_sha256"], "range_ns": src["range_ns"],
         "terminal_minute": ca.L, "terminal": CV.TERMINAL, "code_key": code_key(CODE_FILES_JOINT),
         "scoring_policy": CV.POLICY_V2, "policy_hash": CV.policy_hash(CV.POLICY_V2),
         "fee_policy": CV.FEE_POLICY, "funding_policy": CV.FUNDING_POLICY_V2,
         "shift_range": [dec["d_min"], dec["d_max"]], "domains": "full ±range from the data (exe_ok), no old ORDER_CONFLICT",
         "grid": "1 minute", "method": JS.METHOD, "labels": JS.LABELS,
         "tau": {"value": dec["tau"], "scope": cfg["tau"]["scope"]},
         "decisions_provenance": {"tau": cfg["tau"]["provenance"], "shift_range": cfg["shift_range"]["provenance"]}}
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:16], k


def to_float32(q: np.ndarray) -> tuple[np.ndarray, dict]:
    q32 = q.astype(np.float32)
    return q32, {"max_abs_conversion_err": float(np.abs(q32.astype(np.float64) - q).max()) if q.size else 0.0,
                 "max_abs_mass_err": float(np.abs(q32.astype(np.float64).sum(axis=1) - 1.0).max()) if q.size else 0.0,
                 "min": float(q32.min()) if q.size else 0.0}


def joint_diagnostics(r: dict, prof: dict, tau: float, warm: int) -> dict:
    """Diagnostics of the fixed approved tau (understanding only, never a choice of tau / range / method)."""
    out = {"pair_counts": JS.pair_count_summary(r), "logZ_rel_to_source": r["logZ"]}
    if not r["M"]:
        return out
    ed = JS.event_diagnostics(r)
    ev = r["events"]
    out["per_change_quantiles"] = {k: _q(v) for k, v in ed.items()}
    out["per_change_mean"] = {k: float(np.mean(v)) for k, v in ed.items()}
    out["by_kind_median"] = {SP.KIND_NAMES[i]: {k: float(np.median(v[ev["kind"] == i])) for k, v in ed.items()}
                             for i in range(3) if np.any(ev["kind"] == i)}
    d = np.arange(r["d_min"], r["d_max"] + 1)
    out["mean_marginal_by_shift"] = {int(x): float(r["rho"][:, i].mean()) for i, x in enumerate(d)}
    # local conditional profile (other moments frozen, v2) vs the joint marginal
    W, evs = SL.event_weights(prof, tau)
    tv = 0.5 * np.nansum(np.abs(np.nan_to_num(W) - r["rho"]), axis=1)
    out["local_vs_joint"] = {"total_variation_quantiles": _q(tv), "events_compared": int(len(tv)),
                             "local_mass_source_median": float(np.median(np.nan_to_num(W)[:, -r["d_min"]])),
                             "joint_mass_source_median": float(np.median(ed["mass_source"])),
                             "local_coverage_ok": float((prof["status"] == SP.OK).mean())}
    q = r["q"]
    sup = slice(warm, r["L"])
    qs = q[sup]
    mx = qs.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Hq = -np.sum(np.where(qs > 0, qs * np.log(np.where(qs > 0, qs, 1.0)), 0.0), axis=1)
    out["labels_support"] = {"rows": int(len(qs)), "soft_rows": int((mx < 1 - 1e-12).sum()),
                             "soft_share": float((mx < 1 - 1e-12).mean()),
                             "rows_max_q_lt_0.9": int((mx < 0.9).sum()), "rows_max_q_lt_0.6": int((mx < 0.6).sum()),
                             "mean_entropy_nats": float(Hq.mean()),
                             "class_mass_mean": {SL.CLASS_NAMES[c]: float(qs[:, c].mean()) for c in range(3)}}
    return out


def joint_examples(r: dict, prof: dict, tau: float, ca: CV.CostArrays, n: int = 6) -> list:
    M = r["M"]
    if not M:
        return []
    W, _ = SL.event_weights(prof, tau)
    ev = r["events"]
    out = []
    for k in np.unique(np.linspace(0, M - 1, n).astype(int)):
        u = int(ev["u"][k])
        out.append({"event": int(k), "kind": SP.KIND_NAMES[ev["kind"][k]], "from": int(ev["from_side"][k]),
                    "to": int(ev["to_side"][k]), "u_row": u, "u_iso": C.ns_iso(int(ca.t_ns[u])),
                    "rho_joint": [float(x) for x in r["rho"][k]],
                    "w_local_conditional": [None if not np.isfinite(x) else float(x) for x in W[k]],
                    "dom_status": [int(x) for x in r["dom_status"][k]]})
    return out


def joint_one(cfg: dict, dm: DevMarket, oracle: str, dec: dict, force: bool = False, repeats: int = 0,
              chunk: int | None = None, log=print) -> dict:
    T = {}
    t = time.perf_counter()
    src = development_source(cfg, oracle)
    T["source_read_s"] = time.perf_counter() - t
    t = time.perf_counter()
    ca = CV.build_cost_arrays(dm.m, dm.L)
    T["cost_arrays_s"] = time.perf_counter() - t
    key, kd = joint_key(src, ca, dec, cfg)
    out = C.ROOT / cfg["run"]["root"] / "joint_labels" / f"{oracle}__{src['range']}__{key}"
    mf = out / "manifest.json"
    if mf.exists() and not force and not repeats:
        m = json.loads(mf.read_text())
        if m.get("complete") and m.get("key") == key:
            log(f"  {oracle}: cached {out.name} ({m['export_status']['status']})")
            return m
    tau, dmin, dmax = dec["tau"], dec["d_min"], dec["d_max"]
    log(f"  {oracle}: {src['n_trades']} trades; joint inference ...")
    t = time.perf_counter()
    r = JS.joint_inference(ca, src["trades"], dmin, dmax, tau, chunk_layers=chunk)
    T["joint_first_s"] = time.perf_counter() - t
    T["joint_first_phases"] = r["timing"]
    if repeats:
        reps = []
        for i in range(repeats):
            r2 = JS.joint_inference(ca, src["trades"], dmin, dmax, tau, chunk_layers=chunk)
            reps.append(r2["timing"])
            if not (np.array_equal(r2["q"], r["q"]) and np.array_equal(r2["rho"], r["rho"]) and r2["logZ"] == r["logZ"]):
                raise RuntimeError("repeat of the joint inference differs")
            log(f"    warm repeat {i + 1}/{repeats}: {r2['timing']['total_s']:.3f}s")
        del r2
        T["joint_warm"] = {k: {"n": repeats, "median": float(np.median([x[k] for x in reps])),
                               "min": float(np.min([x[k] for x in reps])), "max": float(np.max([x[k] for x in reps]))}
                           for k in reps[0] if isinstance(reps[0][k], float)}
    t = time.perf_counter()
    prof = SP.build_profiles(ca, src["trades"], dmin, dmax, CV.SCORING_POLICY_V2)
    T["local_profiles_v2_s"] = time.perf_counter() - t
    summ = JS.pair_count_summary(r)
    t = time.perf_counter()
    q32, f32 = to_float32(r["q"])
    gate = export_gate(cfg, r, summ, f32)
    T["checks_float32_s"] = time.perf_counter() - t
    # index alignment: rows / minutes of the existing pipeline (labels.reference_side, support rows)
    t = time.perf_counter()
    from .. import oracle_budget as ob
    from ..market import horizon
    from ..students.market_only import labels as LB
    g = ob.prepare(horizon(dm.m), terminal="mtm_v2")
    sa = SP.side_after(src["trades"], ca.n)
    align_ok = bool(np.array_equal(sa, LB.reference_side(g, src["trades"])))
    warm = int(cfg["periods"]["warmup_minutes"])
    rows = LB.support_rows(g.n, g.L, warm)
    del g
    if not align_ok:
        raise RuntimeError(f"{oracle}: side series differs from labels.reference_side")
    if int(ca.t_ns[warm]) != C.iso_to_ns(cfg["periods"]["development_start"]) or ca.L != dm.L:
        raise RuntimeError("support start / terminal minute differ from the existing pipeline")
    T["alignment_check_s"] = time.perf_counter() - t
    t = time.perf_counter()
    diag = joint_diagnostics(r, prof, tau, warm)
    exm = joint_examples(r, prof, tau, ca)
    T["diagnostics_s"] = time.perf_counter() - t
    t = time.perf_counter()
    import polars as pl
    L = ca.L
    trow = np.arange(L, dtype=np.int64)
    lab = pl.DataFrame({"row": trow.astype(np.int32), "decision_ns": ca.t_ns[:L], "label_minute_ns": ca.t_ns[1:L + 1],
                        "in_support": trow >= warm, "q_flat": q32[:, 0], "q_long": q32[:, 1], "q_short": q32[:, 2],
                        "source_class": SL.side_class(sa[1:L + 1])})
    M, B = r["rho"].shape
    d = np.arange(dmin, dmax + 1, dtype=np.int64)
    ev = r["events"]
    c = (ev["u"][:, None] + d[None, :]).reshape(-1)
    cc = np.clip(c, 0, ca.n - 1)
    W, _ = SL.event_weights(prof, tau)
    em = pl.DataFrame({"event_id": np.repeat(np.arange(M, dtype=np.int32), B), "delta": np.tile(d, M).astype(np.int8),
                       "c_row": c.astype(np.int32), "c_ns": np.where((c >= 0) & (c < ca.n), ca.t_ns[cc], -1),
                       "domain_status": r["dom_status"].reshape(-1), "rho": r["rho"].reshape(-1),
                       "w_local_conditional": W.reshape(-1) if M else np.zeros(0),
                       "dG_single_v2": prof["dG"].reshape(-1), "single_status": prof["status"].reshape(-1)})
    ed = JS.event_diagnostics(r) if M else {}
    evf = pl.DataFrame({"event_id": np.arange(M, dtype=np.int32), "kind": ev["kind"], "from_side": ev["from_side"],
                        "to_side": ev["to_side"], "u_row": ev["u"].astype(np.int32), "u_ns": ca.t_ns[ev["u"]],
                        **{k: v for k, v in ed.items()}})
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(lab, out / "labels.parquet")
    atomic_write_parquet(em, out / "event_marginals.parquet")
    atomic_write_parquet(evf, out / "events.parquet")
    T["write_s"] = time.perf_counter() - t
    man = {"t": now(), "kind": "joint_soft_position_labels", "protocol_version": cfg["protocol_version"], "key": key,
           "key_fields": kd, "oracle_id": oracle, "oracle_id_role": "provenance / file addressing only",
           "planning_decisions": planning_decisions(cfg),
           "source": {k: v for k, v in src.items() if k not in ("trades", "seconds")},
           "period": {"range": src["range"], "rows": [0, ca.n], "start": C.ns_iso(int(ca.t_ns[0])),
                      "end_exclusive": C.ns_iso(int(ca.t_ns[-1]) + 60_000_000_000), "terminal_minute": L,
                      "terminal_iso": C.ns_iso(int(ca.t_ns[L])), "holdout": "not read"},
           "labels_alignment": {"rows": [0, L], "row_t": "decision after the close of minute t -> position after the "
                                "open of t + 1 (label_minute_ns)", "support_rows": [int(rows[0]), int(rows[-1]) + 1],
                                "support_count": int(len(rows)), "warmup_minutes": warm,
                                "classes": list(SL.CLASS_NAMES), "dtype": "float32 (computed in float64)"},
           "cost_arrays": ca.meta, "scoring_policy": CV.POLICY_V2, "scoring_policy_hash": CV.policy_hash(CV.POLICY_V2),
           "method": JS.METHOD, "labels_version": JS.LABELS, "chunk_layers": chunk,
           "source_G_v2": JS.source_log_growth(r), "logZ_rel_to_source": r["logZ"], "n_trades": src["n_trades"],
           "n_events": int(M), "checks": r["checks"], "float32": f32, "export_status": gate,
           "diagnostics": diag, "examples": exm, "alignment_with_reference_side": align_ok,
           "files": {"labels": "labels.parquet", "event_marginals": "event_marginals.parquet", "events": "events.parquet"},
           "pairs_stored": False, "pairs_note": "pair tensors are recomputed from the key fields (data, source, policy, "
           "range, tau); not stored", "timing": T, "peak_rss_gb": _peak_gb(), "git": _git(), "complete": True}
    atomic_write_json(man, mf)
    log(f"  {oracle}: {M} changes, pairs ok {summ['pairs_priced_ok']}/{summ['pairs_possible']}, joint "
        f"{T['joint_first_s']:.2f}s, export {gate['status']} -> {out.name}")
    return man


def run_joint(cfg: dict, oracles: list[str], force: bool, repeats: int, chunk) -> dict:
    dec = validate_decisions(cfg)
    t0 = time.perf_counter()
    jit = _jit_warm()
    t = time.perf_counter()
    dm = DevMarket(cfg)
    t_market = time.perf_counter() - t
    res = {o: joint_one(cfg, dm, o, dec, force=force, repeats=repeats, chunk=chunk) for o in oracles}
    out = {"t": now(), "kind": "bench_joint" if repeats else "export_joint", "env": env_info(), "git": _git(),
           "gpu": "not used, not tested (CPU Numba path)", "jit_first_call_s": jit, "market_load_s": t_market,
           "market_load_frozen_s": dm.t_load, "minutes": dm.n, "terminal_minute": dm.L, "data_hash": dm.data_hash,
           "chunk_layers": chunk, "tau": dec["tau"],
           "sources": {o: {"dir": f"joint_labels/{o}__development__{m['key']}", "timing": m["timing"],
                           "n_trades": m["n_trades"], "n_events": m["n_events"], "export_status": m["export_status"],
                           "pairs": m["diagnostics"]["pair_counts"]} for o, m in res.items()},
           "total_s": time.perf_counter() - t0, "peak_rss_gb": _peak_gb()}
    stamp = out["t"][:19].replace(":", "").replace("-", "")
    atomic_write_json(out, C.ROOT / cfg["run"]["root"] / f"{'bench' if repeats else 'export'}_{stamp}.json")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles-v1", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--export-labels", action="store_true")
    ap.add_argument("--oracles", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config) if a.config else None)
    oracles = a.oracles or list(cfg["benchmark"]["sources"])
    if a.export_labels or a.bench:
        try:
            validate_decisions(cfg)
        except DecisionError as e:
            print(f"REFUSED: {e}")
            return 2
        chunk = a.chunk if a.chunk is not None else cfg["joint"]["chunk_layers"]
        reps = (a.repeats or int(cfg["benchmark"]["warm_repeats"])) if a.bench else 0
        r = run_joint(cfg, oracles, force=a.force or a.bench, repeats=reps, chunk=chunk)
        print(json.dumps({"total_s": r["total_s"], "peak_rss_gb": r["peak_rss_gb"], "jit_first_call_s": r["jit_first_call_s"],
                          "export": {o: v["export_status"]["status"] for o, v in r["sources"].items()}}, indent=1))
        return 0 if all(v["export_status"]["status"] == "COMPLETE" for v in r["sources"].values()) else 3
    if a.profiles_v1:
        run_profiles(cfg, oracles, force=a.force, repeats=a.repeats or 0)
        return 0
    print(json.dumps(status(cfg), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
