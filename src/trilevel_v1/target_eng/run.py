"""CLI of the soft-position target engineering (configs/target_engineering_soft_position_v1.json).

    python -m trilevel_v1.target_eng.run                      status (nothing is computed)
    ... --profiles [--oracles A B] [--force]                  raw shift profiles of the development paths (cache by key)
    ... --bench [--oracles A B]                               profiles + timing (cold / JIT, warm repeats), RAM, checks
    ... --export-labels                                       REFUSED while tau / collision policy / funding boundary
                                                              semantics are undecided (config "undecided")

Outputs (atomic, new directory only): <run root>/raw_profiles/<oracle>__<range>__<key>/{profiles,events}.parquet +
manifest.json; <run root>/bench_<utc>.json. Nothing of the finished campaigns is read for writing or overwritten."""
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
from . import shift_profiles as SP
from . import soft_labels as SL
from .sources import DevMarket, development_source

CONFIG = Path(os.environ.get("TRILEVEL_TE_CONFIG", C.ROOT / "configs" / "target_engineering_soft_position_v1.json"))
HERE = Path(__file__).resolve().parent
CODE_FILES = ("costs_v1.py", "shift_profiles.py")


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


def code_key() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:16]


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
    pr = SP.build_profiles(ca, tr, -3, 3)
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
    out = C.ROOT / cfg["run"]["root"] / "raw_profiles" / f"{oracle}__{src['range']}__{key}"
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
    prof = SP.build_profiles(ca, src["trades"], dmin, dmax)
    T["kernel_first_s"] = time.perf_counter() - t
    warm = []
    for _ in range(repeats):
        t = time.perf_counter()
        p2 = SP.build_profiles(ca, src["trades"], dmin, dmax)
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
        atomic_write_json(out, C.ROOT / cfg["run"]["root"] / f"bench_{stamp}.json")
    return out


def status(cfg: dict) -> dict:
    root = C.ROOT / cfg["run"]["root"] / "raw_profiles"
    done = sorted(p.name for p in root.glob("*") if (p / "manifest.json").exists()) if root.exists() else []
    und = {k: v for k, v in cfg["undecided"].items() if k != "note"}
    return {"raw_profiles": done, "undecided": und,
            "final_labels": "PENDING_USER_DECISIONS" if any(v is None for v in und.values()) else "READY_TO_EXPORT"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--export-labels", action="store_true")
    ap.add_argument("--oracles", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config) if a.config else None)
    if a.export_labels:
        und = [k for k, v in cfg["undecided"].items() if k != "note" and v is None]
        if und:
            print(f"REFUSED: final soft labels need the user's decisions: {und} (contract §12)")
            return 2
        raise NotImplementedError("label export after the decisions is not implemented in this stage")
    oracles = a.oracles or list(cfg["benchmark"]["sources"])
    if a.bench:
        r = run_profiles(cfg, oracles, force=True, repeats=a.repeats or int(cfg["benchmark"]["warm_repeats"]))
        print(json.dumps({k: r[k] for k in ("jit_first_call_s", "market_load_s", "total_s", "peak_rss_gb")}, indent=1))
        return 0
    if a.profiles:
        run_profiles(cfg, oracles, force=a.force, repeats=0)
        return 0
    print(json.dumps(status(cfg), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
