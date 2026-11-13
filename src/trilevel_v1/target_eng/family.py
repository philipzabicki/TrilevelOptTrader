"""Soft teacher family: 24 sources x tau x W = 216 development exports (configs/soft_oracle_family_v1.json, protocol
soft_oracle_family_v1, docs/soft_oracle_family_contract.md).

    python -m trilevel_v1.target_eng.family            status (nothing is computed)
    ... --bench                                         dense W = 30 vs W = 15 (funl_h0, tau 0.001): JIT, warm
                                                        compute, checks, I/O, chunked variant, RAM
    ... --plan                                          sources (paths, hashes, K / h_min / mode, replay check),
                                                        216 ids, reuse, M / B / pairs, ETA, disk, RAM, resume
    ... --export [--sources A B]                        joint soft inference + checks + atomic export (resumable)
    ... --verify                                        registry, loader read of all 216, integrity, central reuse
                                                        comparison, historical hashes
    ... --report                                        table / figures / report (family_report)

The semantics are target engineering v2 unchanged (joint_shift, costs_v1): one call of JS.joint_inference per
configuration with explicit tau and d_min = -W, d_max = +W. The family mode has its own approved list of values and
sources (APPROVED_FAMILY); the historical single-point CLI (run.py, APPROVED_TAU / APPROVED_SHIFT) is untouched.
The source parameters (f, h_min, K) are provenance only: they select the stored path and never reach the kernel."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json, atomic_write_parquet

from ..students import common as C
from . import costs_v1 as CV
from . import joint_shift as JS
from . import run as R
from . import shift_profiles as SP
from . import soft_labels as SL
from . import soft_targets as ST

CONFIG = Path(os.environ.get("TRILEVEL_SOFT_FAMILY_CONFIG", C.ROOT / "configs" / "soft_oracle_family_v1.json"))
PROTOCOL = "soft_oracle_family_v1"
SOURCES_24 = ("f0.25_h0", "f0.5_h0", "f1_h0", "f1_h30", "f2_h0", "f2.37_h30", "f4_h0", "f4_h120", "f5.64_h30",
              "f6.01_h120", "f8_h0", "f13.4_h30", "f16_h0", "f32_h0", "f64_h0", "f97.4_h0", "funl_h0", "funl_h5",
              "funl_h12", "funl_h30", "funl_h60", "funl_h120", "funl_h240", "funl_h480")
# The approved family (user decision 2026-11-13). The config must state exactly these; anything else refuses.
APPROVED_FAMILY = {
    "approved_on": "2026-11-13", "provenance": "user_approved_planning_grid",
    "tau_values": ("0.0003", "0.001", "0.003"), "tau_units": "log_growth", "W_values": (5, 15, 30),
    "W_units": "minutes", "tuned": False, "selected_optimum": False, "sources": SOURCES_24,
    "default_target_kind": ST.TARGET_KIND, "downstream_intent": "feature_generation_then_student",
    "hard_role": "source_archive_and_diagnostics", "scope": "development_only",
}
SEMANTICS = {"version": ST.SEMANTICS, "method": JS.METHOD, "labels": JS.LABELS,
             "scoring_policy": CV.SCORING_POLICY_V2, "funding_policy": CV.FUNDING_POLICY_V2,
             "fee_policy": CV.FEE_POLICY, "terminal": CV.TERMINAL}
SOFT_ROW_EPS = 1e-12      # soft minute: support row with float64 max_c q < 1 - 1e-12 (definition of TE v2)
SOFT_ROW_EPS_ROBUST = 1e-6   # robust soft minute: max_c q < 1 - 1e-6. The TE v2 threshold 1e-12 lies below the mass
                             # tolerance (1e-9): rounding of certain rows (~1e-11) is counted as soft (measured 2026-11-14)


class FamilyDecisionError(ValueError):
    pass


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


def fam_dir(cfg: dict) -> Path:
    return C.ROOT / cfg["run"]["root"] / cfg["run"]["family_id"]


def rel(p: Path) -> str:
    """Repo-relative posix path (absolute posix path for a location outside the repo, e.g. a test directory)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(C.ROOT)).replace("\\", "/")
    except ValueError:
        return p.as_posix()


def _h16(d) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ decisions
def validate_family(cfg: dict) -> dict:
    """The approved family exactly as recorded (full cartesian product, no f0_h0, no W = 0). FamilyDecisionError
    otherwise - no default, no fallback to the single-point values."""
    if cfg.get("protocol_version") != PROTOCOL:
        raise FamilyDecisionError(f"protocol_version {cfg.get('protocol_version')!r}")
    g = cfg.get("decision_registry", {}).get("grid")
    if not isinstance(g, dict):
        raise FamilyDecisionError("config has no decision_registry.grid")
    taus = g.get("tau_values")
    if not isinstance(taus, list) or any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in taus):
        raise FamilyDecisionError("tau_values must be a list of numbers")
    if tuple(ST.canon_tau(t) for t in taus) != APPROVED_FAMILY["tau_values"]:
        raise FamilyDecisionError(f"tau_values {taus} differ from the approved {APPROVED_FAMILY['tau_values']}")
    Ws = g.get("W_values")
    if not isinstance(Ws, list) or any(isinstance(w, bool) or not isinstance(w, int) for w in Ws) \
            or tuple(Ws) != APPROVED_FAMILY["W_values"]:
        raise FamilyDecisionError(f"W_values {Ws} differ from the approved {APPROVED_FAMILY['W_values']}")
    for k in ("approved_on", "provenance", "tau_units", "W_units", "tuned", "selected_optimum"):
        if g.get(k) != APPROVED_FAMILY[k] or type(g.get(k)) is not type(APPROVED_FAMILY[k]):
            raise FamilyDecisionError(f"grid.{k} = {g.get(k)!r} differs from the approved {APPROVED_FAMILY[k]!r}")
    dr = cfg["decision_registry"]
    for k in ("default_target_kind", "downstream_intent", "hard_role", "scope"):
        if dr.get(k) != APPROVED_FAMILY[k]:
            raise FamilyDecisionError(f"decision_registry.{k} = {dr.get(k)!r}")
    src = cfg.get("sources", {}).get("oracles")
    if not isinstance(src, list) or tuple(src) != SOURCES_24 or len(set(src)) != 24:
        raise FamilyDecisionError("sources.oracles differ from the approved 24 source configurations")
    if "f0_h0" in src:
        raise FamilyDecisionError("f0_h0 (CONST_FLAT control) is not part of the family")
    sem = cfg.get("semantics", {})
    for k, v in SEMANTICS.items():
        if sem.get(k) != v:
            raise FamilyDecisionError(f"semantics.{k} = {sem.get(k)!r} differs from the implemented {v!r}")
    return {"sources": list(src), "taus": [float(t) for t in taus], "Ws": [int(w) for w in Ws]}


def grid_configs(dec: dict) -> list[dict]:
    """The 216 logical configurations (order: source, W, tau)."""
    out = []
    for o in dec["sources"]:
        for W in dec["Ws"]:
            if W <= 0:
                raise FamilyDecisionError("W = 0 is not an active configuration")
            for t in dec["taus"]:
                out.append({"source_oracle_id": o, "tau": float(t), "tau_str": ST.canon_tau(t), "W": int(W),
                            "d_min": -int(W), "d_max": int(W), "soft_teacher_id": ST.soft_teacher_id(o, t, W)})
    check_product(out, dec)
    return out


def check_product(cfgs: list[dict], dec: dict) -> None:
    want = {(o, ST.canon_tau(t), w) for o in dec["sources"] for t in dec["taus"] for w in dec["Ws"]}
    have = [(c["source_oracle_id"], c["tau_str"], c["W"]) for c in cfgs]
    if len(have) != len(set(have)) or set(have) != want:
        raise FamilyDecisionError(f"configurations are not the full cartesian product ({len(set(have))} / {len(want)})")
    ids = [c["soft_teacher_id"] for c in cfgs]
    if len(set(ids)) != len(ids):
        raise FamilyDecisionError("soft_teacher_id collision")


# ------------------------------------------------------------------------------------------------ sources
def registry_meta(cfg: dict) -> dict:
    plan1 = json.loads((C.ROOT / cfg["sources"]["registry"]).read_text(encoding="utf-8"))["oracles"]
    out = {}
    for o in cfg["sources"]["oracles"]:
        po = plan1[o]
        f = po["f"]
        out[o] = {"f": f, "mode": "unlimited" if f is None else "budget", "h_min": int(po["h_min"]),
                  "h_eff": max(1, int(po["h_min"])), "K_calibration": po.get("K_calibration"),
                  "role": po.get("role"), "registry": cfg["sources"]["registry"]}
        if po.get("role") != "oracle":
            raise RuntimeError(f"{o}: registry role {po.get('role')!r}")
    return out


def resolve_source(cfg: dict, o: str, meta: dict) -> dict:
    """Development reference of `o` as used by the finished refit: references.json -> stored path, or (source
    'computed') the expanding cache name ref_train_<history start>_<holdout start>_<o>. Checked: teacher key,
    complete, EXACT, mtm_v2, K / h_eff of the registry, stored objective / trade count equal to the refit record.
    Never solved here."""
    import polars as pl
    run = C.ROOT / cfg["sources"]["refit_run"]
    fr = run / "oracles" / o / "references.json"
    if not fr.exists():
        raise FileNotFoundError(f"{o}: {fr} missing")
    d = json.loads(fr.read_text())["development_reference"]
    key = cfg["sources"]["teacher_key"]
    if d.get("key") != key or d.get("status") != "EXACT":
        raise RuntimeError(f"{o}: refit development reference key / status {d.get('key')} / {d.get('status')}")
    if d["source"] == "computed":
        P = cfg["periods"]
        nm = (f"train_{C.ns_iso(C.iso_to_ns(P['history_start'])).replace(':', '').replace('-', '')}_"
              f"{C.ns_iso(C.iso_to_ns(P['holdout_start'])).replace(':', '').replace('-', '')}")
        fp = C.ROOT / cfg["sources"]["fold_cache"] / f"ref_{nm}_{o}.parquet"
        addressing = "refit record 'computed' -> expanding cache name of the full development (train_<start>_<end>)"
    else:
        fp = C.ROOT / d["source"]
        addressing = "refit record path"
    fj = fp.with_suffix(".json")
    if not (fp.exists() and fj.exists()):
        raise FileNotFoundError(f"{o}: reference files {fp} / {fj} missing")
    r = json.loads(fj.read_text())
    why = []
    if r.get("key") != key:
        why.append("key")
    if not r.get("complete"):
        why.append("complete")
    if r.get("status") != "EXACT":
        why.append("status")
    if r.get("terminal_semantics") != "mtm_v2":
        why.append("terminal")
    if r.get("K") != d.get("K") or r.get("K") != meta["K_calibration"]:
        why.append(f"K {r.get('K')} / refit {d.get('K')} / registry {meta['K_calibration']}")
    if int(r.get("h_eff")) != meta["h_eff"] or int(d.get("h_eff")) != meta["h_eff"]:
        why.append("h_eff")
    if r.get("objective") != d.get("objective") or r.get("n_trades") != d.get("n_trades"):
        why.append("objective / n_trades differ from the refit record")
    if why:
        raise RuntimeError(f"{o}: reference {fj.name} incompatible: {why}")
    from ..oracle_budget import _trades
    df = pl.read_parquet(fp)
    trades = _trades(list(zip(df["entry_idx"].to_list(), df["exit_idx"].to_list(), df["side"].to_list(),
                              df["terminal"].to_list())))
    if len(trades) != int(r["n_trades"]):
        raise RuntimeError(f"{o}: trade count")
    return {"source_oracle_id": o, "path": rel(fp), "json": rel(fj), "sha256": ST.sha256_file(fp),
            "json_sha256": ST.sha256_file(fj), "addressing": addressing, "teacher_code_key": r["key"],
            "status": r["status"], "terminal": r["terminal_semantics"], "K": r["K"], "h_eff": int(r["h_eff"]),
            "f": meta["f"], "mode": meta["mode"], "h_min": meta["h_min"], "objective": r["objective"],
            "log_opt": r["log_opt"], "n_trades": int(r["n_trades"]), "open_at_end": r.get("open_at_end"),
            "stored_replay_rel": r.get("replay_rel"), "period_name": r.get("period"),
            "historical_executor": dict(SP_SOURCE_POLICY), "trades": trades}


SP_SOURCE_POLICY = {
    "kind": "exact mtm_v2 optimum of the stored teacher (oracle_budget.solve_family via students/teacher.reference)",
    "arithmetic": "lot-rounded q, dated fee, settlement minutes and fee-uncertain minutes NOT executable "
                  "(market.horizon exe) - historical source executor metadata, separate from the soft policy",
    "role": "source of change moments only; its score is NOT reused (re-scored by continuous_shift_score_v2)",
}


def source_key(src: dict, ca: CV.CostArrays, range_ns) -> tuple[str, dict]:
    k = {"source_oracle_id": src["source_oracle_id"], "source_sha256": src["sha256"],
         "teacher_code_key": src["teacher_code_key"], "status": src["status"], "terminal": src["terminal"],
         "range_ns": [int(range_ns[0]), int(range_ns[1])], "data_key": ca.meta["data_key"],
         "terminal_minute": int(ca.L)}
    return _h16(k), k


def content_key(skey: str, ca: CV.CostArrays, c: dict, range_ns, warm: int) -> tuple[str, dict]:
    """Soft target key: data, source, horizon, tau, W, policies, algorithm, classes, indexing, code."""
    k = {"source_key": skey, "data_key": ca.meta["data_key"], "source_horizon_ns": [int(range_ns[0]), int(range_ns[1])],
         "label_dependency_end": C.ns_iso(int(range_ns[1])), "terminal_minute": int(ca.L),
         "tau": c["tau_str"], "W": c["W"], "shift_range": [c["d_min"], c["d_max"]], "grid": "1 minute",
         "scoring_policy_hash": CV.policy_hash(CV.POLICY_V2), **{k_: v for k_, v in SEMANTICS.items()},
         "classes": list(SL.CLASS_NAMES), "indexing": f"rows [0, L), q[t] -> position after open t + 1, support "
         f"rows >= {warm}", "code_key": R.code_key(R.CODE_FILES_JOINT), "chunk_independent": True}
    return _h16(k), k


# ------------------------------------------------------------------------------------------------ context
class Ctx:
    """Market, cost arrays, the existing-pipeline grid (alignment) and the source records - loaded once."""

    def __init__(self, cfg: dict, log=print):
        from .. import oracle_budget as ob
        from ..market import horizon
        from .sources import DevMarket
        t0 = time.perf_counter()
        self.cfg = cfg
        self.dec = validate_family(cfg)
        self.dm = DevMarket(cfg)
        if self.dm.n != int(cfg["periods"]["development_minutes"]):
            raise RuntimeError(f"development grid {self.dm.n} != {cfg['periods']['development_minutes']}")
        self.ca = CV.build_cost_arrays(self.dm.m, self.dm.L)
        self.hz = horizon(self.dm.m)
        self.g = ob.prepare(self.hz, terminal="mtm_v2")
        self.warm = int(cfg["periods"]["warmup_minutes"])
        P = cfg["periods"]
        self.range_ns = (C.iso_to_ns(P["history_start"]), C.iso_to_ns(P["holdout_start"]))
        if int(self.ca.t_ns[self.warm]) != C.iso_to_ns(P["development_start"]):
            raise RuntimeError("support start differs from the development start")
        self.meta = registry_meta(cfg)
        self.t_load = time.perf_counter() - t0
        log(f"context: {self.dm.n} minutes, L {self.dm.L}, data {self.dm.data_hash}, {self.t_load:.1f}s")

    def alignment(self, src: dict) -> dict:
        from ..students.market_only import labels as LB
        sa = SP.side_after(src["trades"], self.ca.n)
        ok = bool(np.array_equal(sa, LB.reference_side(self.g, src["trades"])))
        rows = LB.support_rows(self.g.n, self.g.L, self.warm)
        if not ok:
            raise RuntimeError(f"{src['source_oracle_id']}: side series differs from labels.reference_side")
        if self.ca.L != self.dm.L or int(rows[0]) != self.warm or int(rows[-1]) + 1 != self.ca.L:
            raise RuntimeError("support rows / terminal minute differ from the existing pipeline")
        return {"side_after": sa, "ok": ok, "support_rows": [int(rows[0]), int(rows[-1]) + 1]}

    def replay_check(self, src: dict) -> float:
        from ..replay import replay
        rep = replay(self.hz, src["trades"], self.g.equity0, run_id=f"soft_family_check_{src['source_oracle_id']}",
                     terminal="mtm_v2")
        return abs(rep.summary["equity_final"] / float(src["objective"]) - 1)


# ------------------------------------------------------------------------------------------------ diagnostics
def labels_support(q: np.ndarray, warm: int, L: int) -> dict:
    """Same definitions as run.joint_diagnostics (float64 q of the support rows)."""
    qs = q[warm:L]
    mx = qs.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Hq = -np.sum(np.where(qs > 0, qs * np.log(np.where(qs > 0, qs, 1.0)), 0.0), axis=1)
    return {"rows": int(len(qs)), "soft_rows": int((mx < 1 - SOFT_ROW_EPS).sum()),
            "soft_share": float((mx < 1 - SOFT_ROW_EPS).mean()),
            "rows_max_q_lt_0.9": int((mx < 0.9).sum()), "rows_max_q_lt_0.6": int((mx < 0.6).sum()),
            "mean_entropy_nats": float(Hq.mean()),
            "class_mass_mean": {SL.CLASS_NAMES[c]: float(qs[:, c].mean()) for c in range(3)}}


def event_summary(rho: np.ndarray, d_min: int, d_max: int, kind: np.ndarray | None = None) -> dict:
    if not len(rho):
        return {"events": 0}
    ed = JS.event_diagnostics({"rho": rho, "d_min": d_min, "d_max": d_max})
    out = {"events": int(len(rho)), **{f"mean_{k}": float(np.mean(v)) for k, v in ed.items()},
           "median_mass_source": float(np.median(ed["mass_source"])),
           "median_eff_moments": float(np.median(ed["eff_moments"])),
           "share_events_mass_source_ge_0.99": float(np.mean(ed["mass_source"] >= 0.99))}
    if kind is not None:
        out["by_kind_mean_mass_source"] = {SP.KIND_NAMES[i]: float(np.mean(ed["mass_source"][kind == i]))
                                           for i in range(3) if np.any(kind == i)}
    return out


def extra_checks(r: dict, src_events_u: np.ndarray) -> dict:
    M = r["M"]
    z = -r["d_min"]
    return {"source_zero_shift_in_domain_all": bool(r["dom"][:, z].all()) if M else True,
            "events_strictly_increasing": bool(np.all(np.diff(src_events_u) > 0)) if M > 1 else True,
            "terminal_minute": int(r["L"]), "pricing_failures": int(JS.pair_count_summary(r)["pricing_failures"])}


# ------------------------------------------------------------------------------------------------ export one
def _files_meta(d: Path, names: dict) -> dict:
    return {k: {"path": v, "sha256": ST.sha256_file(d / v), "bytes": (d / v).stat().st_size} for k, v in names.items()}


def cfg_dir(cfg: dict, c: dict, ckey: str) -> Path:
    return fam_dir(cfg) / "configs" / f"{c['soft_teacher_id']}__{ckey}"


def verified_complete(d: Path, ckey: str) -> dict | None:
    """A cache hit only with a complete manifest of the same content key, status COMPLETE and every file hash."""
    mf = d / "manifest.json"
    if not mf.exists():
        return None
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not (m.get("complete") and m.get("content_key") == ckey and m.get("export_status", {}).get("status") == "COMPLETE"):
        return None
    for f in m.get("files", {}).values():
        p = d / f["path"]
        if not p.exists() or p.stat().st_size != f["bytes"] or ST.sha256_file(p) != f["sha256"]:
            return None
    return m


def export_one(ctx: Ctx, src: dict, srec: dict, c: dict, log=print, chunk=None) -> dict:
    cfg, ca = ctx.cfg, ctx.ca
    ckey, ckf = content_key(srec["source_key"], ca, c, ctx.range_ns, ctx.warm)
    d = cfg_dir(cfg, c, ckey)
    hit = verified_complete(d, ckey)
    if hit is not None:
        return {"status": "COMPLETE", "origin": "computed", "cached": True, "dir": rel(d), "content_key": ckey,
                "manifest": hit}
    T = {}
    t = time.perf_counter()
    r = JS.joint_inference(ca, src["trades"], c["d_min"], c["d_max"], c["tau"], chunk_layers=chunk)
    T["joint_s"] = time.perf_counter() - t
    T["joint_phases"] = r["timing"]
    if r["tau"] != c["tau"] or r["d_min"] != c["d_min"] or r["d_max"] != c["d_max"]:
        raise RuntimeError("kernel parameters differ from the configuration")
    t = time.perf_counter()
    summ = JS.pair_count_summary(r)
    q32, f32 = R.to_float32(r["q"])
    gate = R.export_gate({"joint": {"checks": cfg["checks"]}}, r, summ, f32)
    xc = extra_checks(r, r["events"]["u"])
    if not xc["source_zero_shift_in_domain_all"]:
        gate["reasons"].append("source witness (zero shift) outside its domain")
    if not xc["events_strictly_increasing"]:
        gate["reasons"].append("source events not strictly increasing")
    if gate["reasons"]:
        gate["status"] = "INCOMPLETE"
    T["checks_s"] = time.perf_counter() - t
    t = time.perf_counter()
    lsup = labels_support(r["q"], ctx.warm, r["L"])
    M, B = r["rho"].shape
    ev = r["events"]
    esum = event_summary(r["rho"], c["d_min"], c["d_max"], ev["kind"] if M else None)
    T["diagnostics_s"] = time.perf_counter() - t
    t = time.perf_counter()
    import polars as pl
    L = ca.L
    trow = np.arange(L, dtype=np.int64)
    lab = pl.DataFrame({"row": trow.astype(np.int32), "decision_ns": ca.t_ns[:L], "label_minute_ns": ca.t_ns[1:L + 1],
                        "in_support": trow >= ctx.warm, "q_flat": q32[:, 0], "q_long": q32[:, 1],
                        "q_short": q32[:, 2]})
    dd = np.arange(c["d_min"], c["d_max"] + 1, dtype=np.int64)
    cr = (ev["u"][:, None] + dd[None, :]).reshape(-1)
    cc = np.clip(cr, 0, ca.n - 1)
    em = pl.DataFrame({"event_id": np.repeat(np.arange(M, dtype=np.int32), B), "delta": np.tile(dd, M).astype(np.int8),
                       "c_row": cr.astype(np.int32), "c_ns": np.where((cr >= 0) & (cr < ca.n), ca.t_ns[cc], -1),
                       "domain_status": r["dom_status"].reshape(-1), "rho": r["rho"].reshape(-1)})
    ed = JS.event_diagnostics(r) if M else {}
    evf = pl.DataFrame({"event_id": np.arange(M, dtype=np.int32), "kind": ev["kind"], "from_side": ev["from_side"],
                        "to_side": ev["to_side"], "u_row": ev["u"].astype(np.int32), "u_ns": ca.t_ns[ev["u"]],
                        **{k: v for k, v in ed.items()}})
    if d.exists():
        shutil.rmtree(d)                    # a partial / failed earlier attempt of the same key (never a hit)
    d.mkdir(parents=True)
    names = {"labels": "labels.parquet", "event_marginals": "event_marginals.parquet", "events": "events.parquet"}
    atomic_write_parquet(lab, d / names["labels"])
    atomic_write_parquet(em, d / names["event_marginals"])
    atomic_write_parquet(evf, d / names["events"])
    files = _files_meta(d, names)
    T["write_hash_s"] = time.perf_counter() - t
    man = {"t": R.now(), "kind": "soft_oracle_family_config", "protocol_version": PROTOCOL,
           "family_id": cfg["run"]["family_id"], "soft_teacher_id": c["soft_teacher_id"],
           "target_kind": ST.TARGET_KIND, "family_dims": {k: c[k] for k in ("source_oracle_id", "tau", "tau_str", "W",
                                                                            "d_min", "d_max")},
           "semantics_version": ST.SEMANTICS, "content_key": ckey, "content_key_fields": ckf,
           "decision_registry": cfg["decision_registry"],
           "source": {**{k: v for k, v in src.items() if k != "trades"}, "source_key": srec["source_key"],
                      "source_key_fields": srec["source_key_fields"], "replay_rel_check": srec["replay_rel_check"],
                      "role": "provenance / path selection only (f, h_min, K never reach the kernel)"},
           "horizon": {"range": "development", "source_horizon": [C.ns_iso(ctx.range_ns[0]), C.ns_iso(ctx.range_ns[1])],
                       "label_dependency_end": C.ns_iso(ctx.range_ns[1]), "terminal_minute": int(L),
                       "terminal_iso": C.ns_iso(int(ca.t_ns[L])), "holdout": "not read"},
           "labels_alignment": {"rows": [0, int(L)], "row_t": "decision after the close of minute t -> position after "
                                "the open of t + 1 (label_minute_ns)", "support_rows": srec["support_rows"],
                                "warmup_minutes": ctx.warm, "classes": list(SL.CLASS_NAMES),
                                "dtype": "float32 (computed in float64)"},
           "cost_arrays": ca.meta, "scoring_policy": CV.POLICY_V2, "scoring_policy_hash": CV.policy_hash(CV.POLICY_V2),
           "semantics": SEMANTICS, "chunk_layers": chunk, "source_G_v2": JS.source_log_growth(r),
           "logZ_rel_to_source": r["logZ"], "n_trades": src["n_trades"], "n_events": int(M), "B": int(B),
           "checks": r["checks"], "float32": f32, "extra_checks": xc, "export_status": gate,
           "diagnostics": {"pair_counts": summ, "labels_support": lsup, "events": esum,
                           "soft_row_definition": "support row with float64 max_c q < 1 - 1e-12"},
           "files": files, "pairs_stored": False,
           "pairs_note": "pair tensors are recomputed from the key fields; not stored",
           "timing": T, "peak_rss_gb": R._peak_gb(), "git": R._git(), "complete": True}
    atomic_write_json(man, d / "manifest.json")
    log(f"    {c['soft_teacher_id']}: M {M} B {B} joint {T['joint_s']:.2f}s soft {lsup['soft_share']:.4f} "
        f"{gate['status']}")
    return {"status": gate["status"], "origin": "computed", "cached": False, "dir": rel(d), "content_key": ckey,
            "manifest": man}


# ------------------------------------------------------------------------------------------------ reuse
def reuse_candidate(cfg: dict, c: dict) -> bool:
    return any(x["source"] == c["source_oracle_id"] and ST.canon_tau(x["tau"]) == c["tau_str"] and x["W"] == c["W"]
               for x in cfg["reuse"]["candidates"])


def reuse_one(ctx: Ctx, src: dict, srec: dict, c: dict, log=print) -> dict:
    """An existing TE v2 export (tau 0.001, W 15) included as 'reused' when its joint key recomputed now is equal
    and its manifest is complete with export status COMPLETE. Old files and manifests are never modified; the
    family records their hashes in its own reuse record."""
    te_cfg = R.load_config(C.ROOT / ctx.cfg["reuse"]["config"])
    dec_te = R.validate_decisions(te_cfg)
    if ST.canon_tau(dec_te["tau"]) != c["tau_str"] or (dec_te["d_min"], dec_te["d_max"]) != (c["d_min"], c["d_max"]):
        raise RuntimeError("reuse candidate does not match the old single-point decision")
    te_src = {"source_sha256": src["sha256"], "range_ns": [int(ctx.range_ns[0]), int(ctx.range_ns[1])]}
    jkey, _ = R.joint_key(te_src, ctx.ca, dec_te, te_cfg)
    old = C.ROOT / ctx.cfg["reuse"]["root"] / f"{c['source_oracle_id']}__development__{jkey}"
    mf = old / "manifest.json"
    if not mf.exists():
        return {"status": "NOT_REUSABLE", "reason": f"no old export with the current joint key {jkey}"}
    m = json.loads(mf.read_text(encoding="utf-8"))
    if not (m.get("complete") and m.get("key") == jkey and m["export_status"]["status"] == "COMPLETE"):
        return {"status": "NOT_REUSABLE", "reason": "old manifest incomplete / key / status"}
    if m["source"]["source_sha256"] != src["sha256"]:
        return {"status": "NOT_REUSABLE", "reason": "source sha256"}
    ckey, ckf = content_key(srec["source_key"], ctx.ca, c, ctx.range_ns, ctx.warm)
    names = {"labels": "labels.parquet", "event_marginals": "event_marginals.parquet", "events": "events.parquet"}
    files = _files_meta(old, names)
    rec = {"t": R.now(), "kind": "soft_oracle_family_reuse", "protocol_version": PROTOCOL,
           "soft_teacher_id": c["soft_teacher_id"], "target_kind": ST.TARGET_KIND, "content_key": ckey,
           "content_key_fields": ckf, "reused_from": {"dir": rel(old), "joint_key": jkey,
                                                    "manifest_sha256": ST.sha256_file(mf),
                                                    "protocol_version": m["protocol_version"],
                                                    "commit": "c8340eea27aeaf66d532bfb2beb2f27e7d99efdf"},
           "files": files, "export_status": m["export_status"], "checks": m["checks"], "float32": m["float32"],
           "n_events": m["n_events"], "n_trades": m["n_trades"], "labels_support": m["diagnostics"]["labels_support"],
           "pair_counts": m["diagnostics"]["pair_counts"], "timing_old": m["timing"],
           "note": "old files / manifest unchanged; old labels.parquet also carries source_class (diagnostic column, "
                   "not projected by the soft loader); old event_marginals also carry local single-event columns",
           "complete": True}
    d = fam_dir(ctx.cfg) / "reused" / c["soft_teacher_id"]
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_json(rec, d / "reuse.json")
    log(f"    {c['soft_teacher_id']}: REUSED {old.name}")
    return {"status": "COMPLETE", "origin": "reused", "cached": False, "dir": rel(old), "content_key": ckey,
            "reuse_record": rel(d / "reuse.json"), "manifest": m, "record": rec}


# ------------------------------------------------------------------------------------------------ plan / bench
def source_records(ctx: Ctx, check_replay: bool, log=print) -> dict:
    out = {}
    for o in ctx.dec["sources"]:
        t = time.perf_counter()
        src = resolve_source(ctx.cfg, o, ctx.meta[o])
        sk, skf = source_key(src, ctx.ca, ctx.range_ns)
        al = ctx.alignment(src)
        ev = SP.events_of(src["trades"], ctx.ca.L)
        rec = {k: v for k, v in src.items() if k != "trades"}
        rec.update(source_key=sk, source_key_fields=skf, support_rows=al["support_rows"], alignment_ok=al["ok"],
                   n_events=int(len(ev["u"])), events_by_kind={SP.KIND_NAMES[i]: int((ev["kind"] == i).sum())
                                                              for i in range(3)})
        if check_replay:
            rel_ = ctx.replay_check(src)
            if not rel_ <= 1e-9:
                raise RuntimeError(f"{o}: replay of the stored trades differs from the objective (rel {rel_:.2e})")
            rec["replay_rel_check"] = rel_
        rec["seconds"] = time.perf_counter() - t
        out[o] = rec
        log(f"  {o}: {rec['n_trades']} trades, M {rec['n_events']}, {rec['mode']} K {rec['K']} h_min {rec['h_min']}"
            + (f", replay rel {rec['replay_rel_check']:.1e}" if check_replay else ""))
    return out


def latest(d: Path, prefix: str) -> dict | None:
    fs = sorted(d.glob(f"{prefix}_*.json"))
    return json.loads(fs[-1].read_text(encoding="utf-8")) if fs else None


def eta_model(bench: dict | None) -> dict | None:
    """Linear model of the warm inference time / bytes in the pair count (M - 1) * B^2 and slots M * B, fitted on
    the two dense bench points (W = 15, W = 30). An estimate, not a limit."""
    if not bench:
        return None
    p = bench["points"]
    a, b = p["W15"], p["W30"]
    x = np.array([a["pairs"], b["pairs"]], float)
    y = np.array([a["warm_median_s"], b["warm_median_s"]])
    s = (y[1] - y[0]) / (x[1] - x[0])
    i = y[0] - s * x[0]
    xs = np.array([a["slots"], b["slots"]], float)
    wy = np.array([a["write_hash_s"], b["write_hash_s"]])
    by = np.array([a["bytes_total"], b["bytes_total"]], float)
    ws = (wy[1] - wy[0]) / (xs[1] - xs[0])
    bs = (by[1] - by[0]) / (xs[1] - xs[0])
    return {"s_per_pair": s, "s_fixed": max(i, 0.0), "write_s_per_slot": ws, "write_s_fixed": max(wy[0] - ws * xs[0], 0.2),
            "bytes_per_slot": bs, "bytes_fixed": by[0] - bs * xs[0], "fit": "two dense points (funl_h0 W 15 / 30)"}


def run_bench(cfg: dict, repeats: int = 3, log=print) -> dict:
    """Dense W = 30 vs W = 15 (funl_h0, tau 0.001): first call (Numba compile or cache load) timed alone, first and
    warm inference, checks, write + hash (temporary directory, removed), a chunked W = 30 variant (bitwise), RAM."""
    import polars as pl
    t0 = time.perf_counter()
    jit = R._jit_warm()
    ctx = Ctx(cfg, log)
    o = "funl_h0"
    src = resolve_source(cfg, o, ctx.meta[o])
    pts = {}
    tmp = fam_dir(cfg) / "_bench_tmp"
    for W in (15, 30):
        c = {"tau": 0.001, "d_min": -W, "d_max": W}
        t = time.perf_counter()
        r = JS.joint_inference(ctx.ca, src["trades"], -W, W, 0.001)
        first = time.perf_counter() - t
        warm = []
        for _ in range(repeats):
            t = time.perf_counter()
            r2 = JS.joint_inference(ctx.ca, src["trades"], -W, W, 0.001)
            warm.append(time.perf_counter() - t)
            if not (np.array_equal(r2["q"], r["q"]) and np.array_equal(r2["rho"], r["rho"])):
                raise RuntimeError("warm repeat differs")
            del r2
        t = time.perf_counter()
        summ = JS.pair_count_summary(r)
        q32, f32 = R.to_float32(r["q"])
        R.export_gate({"joint": {"checks": cfg["checks"]}}, r, summ, f32)
        labels_support(r["q"], ctx.warm, r["L"])
        event_summary(r["rho"], -W, W)
        t_chk = time.perf_counter() - t
        t = time.perf_counter()
        tmp.mkdir(parents=True, exist_ok=True)
        L = ctx.ca.L
        M, B = r["rho"].shape
        pl.DataFrame({"row": np.arange(L, dtype=np.int32), "decision_ns": ctx.ca.t_ns[:L],
                      "label_minute_ns": ctx.ca.t_ns[1:L + 1], "in_support": np.arange(L) >= ctx.warm,
                      "q_flat": q32[:, 0], "q_long": q32[:, 1], "q_short": q32[:, 2]}).write_parquet(tmp / "l.parquet")
        dd = np.arange(-W, W + 1)
        cr = (r["events"]["u"][:, None] + dd[None, :]).reshape(-1)
        pl.DataFrame({"event_id": np.repeat(np.arange(M, dtype=np.int32), B), "delta": np.tile(dd, M).astype(np.int8),
                      "c_row": cr.astype(np.int32), "c_ns": ctx.ca.t_ns[np.clip(cr, 0, ctx.ca.n - 1)],
                      "domain_status": r["dom_status"].reshape(-1), "rho": r["rho"].reshape(-1)}
                     ).write_parquet(tmp / "e.parquet")
        for f in tmp.glob("*.parquet"):
            ST.sha256_file(f)
        t_w = time.perf_counter() - t
        nbytes = sum(f.stat().st_size for f in tmp.glob("*.parquet"))
        shutil.rmtree(tmp)
        pts[f"W{W}"] = {"W": W, "M": int(M), "B": int(B), "pairs": int((M - 1) * B * B), "slots": int(M * B),
                        "first_s": first, "warm_s": warm, "warm_median_s": float(np.median(warm)),
                        "phases_last": {k: v for k, v in r["timing"].items() if isinstance(v, float)},
                        "checks_diag_s": t_chk, "write_hash_s": t_w, "bytes_total": int(nbytes),
                        "pair_tensor_gb": float((M - 1) * B * B * 8 / 2 ** 30), "peak_rss_gb_after": R._peak_gb()}
        log(f"  W {W}: first {first:.2f}s warm median {np.median(warm):.2f}s checks {t_chk:.2f}s write {t_w:.2f}s "
            f"{nbytes / 2 ** 20:.0f} MiB peak {R._peak_gb()} GB")
        if W == 30:
            t = time.perf_counter()
            rc = JS.joint_inference(ctx.ca, src["trades"], -W, W, 0.001, chunk_layers=8192)
            t_c = time.perf_counter() - t
            same = bool(np.array_equal(rc["q"], r["q"]) and np.array_equal(rc["rho"], r["rho"])
                        and rc["logZ"] == r["logZ"])
            pts["W30_chunk8192"] = {"seconds": t_c, "bitwise_equal": same, "pair_buffer_gb": 8192 * B * B * 8 / 2 ** 30}
            log(f"  W 30 chunk 8192: {t_c:.2f}s bitwise {same}")
            del rc
        del r
    out = {"t": R.now(), "kind": "soft_family_bench", "env": R.env_info(), "git": R._git(),
           "gpu": "not used, not tested (CPU Numba path; no GPU builder exists)", "first_call_s": jit,
           "first_call_note": "numba cache load when the cache is present (compile otherwise)",
           "context_load_s": ctx.t_load, "source": o, "tau": 0.001, "points": pts,
           "previous_te_v2_bench": "data/results/target_engineering/soft_position_v2/bench_20261113T145537.json",
           "total_s": time.perf_counter() - t0, "peak_rss_gb": R._peak_gb()}
    stamp = out["t"][:19].replace(":", "").replace("-", "")
    fam_dir(cfg).mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, fam_dir(cfg) / f"bench_{stamp}.json")
    return out


def run_plan(cfg: dict, log=print) -> dict:
    t0 = time.perf_counter()
    ctx = Ctx(cfg, log)
    cfgs = grid_configs(ctx.dec)
    srcs = source_records(ctx, check_replay=True, log=log)
    bench = latest(fam_dir(cfg), "bench")
    em = eta_model(bench)
    rows, eta_c, eta_w, disk = [], 0.0, 0.0, 0.0
    peak_pair_gb = 0.0
    for c in cfgs:
        s = srcs[c["source_oracle_id"]]
        M = s["n_events"]
        B = c["d_max"] - c["d_min"] + 1
        pairs = max(M - 1, 0) * B * B
        ckey, _ = content_key(s["source_key"], ctx.ca, c, ctx.range_ns, ctx.warm)
        reuse = reuse_candidate(cfg, c)
        done = verified_complete(cfg_dir(cfg, c, ckey), ckey) is not None
        e = {**c, "M": M, "B": B, "pairs": pairs, "content_key": ckey, "reuse_candidate": reuse,
             "already_complete": done}
        if em and not reuse and not done:
            e["eta_compute_s"] = em["s_fixed"] + em["s_per_pair"] * pairs
            e["eta_write_s"] = em["write_s_fixed"] + em["write_s_per_slot"] * M * B
            e["eta_bytes"] = em["bytes_fixed"] + em["bytes_per_slot"] * M * B
            eta_c += e["eta_compute_s"]
            eta_w += e["eta_write_s"]
            disk += e["eta_bytes"]
        peak_pair_gb = max(peak_pair_gb, pairs * 8 / 2 ** 30)
        rows.append(e)
    old = {}
    for x in cfg["reuse"]["candidates"]:
        for p in sorted((C.ROOT / cfg["reuse"]["root"]).glob(f"{x['source']}__development__*")):
            old[rel(p)] = {f.name: ST.sha256_file(f) for f in sorted(p.iterdir()) if f.is_file()}
    free = shutil.disk_usage(C.ROOT).free
    try:
        import psutil
        ram = {"total_gb": round(psutil.virtual_memory().total / 2 ** 30, 1),
               "available_gb": round(psutil.virtual_memory().available / 2 ** 30, 1)}
    except Exception:
        ram = None
    plan = {"t": R.now(), "kind": "soft_family_plan", "protocol_version": PROTOCOL, "family_id": cfg["run"]["family_id"],
            "decision_registry": cfg["decision_registry"], "semantics": SEMANTICS, "approved": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in APPROVED_FAMILY.items()},
            "n_sources": len(srcs), "n_configs": len(cfgs), "configs": rows, "sources": srcs,
            "data": {"data_hash": ctx.dm.data_hash, "data_key": ctx.ca.meta["data_key"], "minutes": ctx.dm.n,
                     "terminal_minute": ctx.dm.L, "warmup_minutes": ctx.warm, "range": [C.ns_iso(ctx.range_ns[0]),
                     C.ns_iso(ctx.range_ns[1])], "cost_arrays": ctx.ca.meta, "holdout": "not read"},
            "teacher_key": cfg["sources"]["teacher_key"],
            "reuse": {"candidates": cfg["reuse"]["candidates"], "old_export_hashes_before": old},
            "missing_sources": [], "regenerated_sources": [],
            "estimate": {"bench": None if not bench else bench["t"], "model": em,
                         "compute_s": eta_c, "write_hash_s": eta_w, "disk_bytes": disk,
                         "peak_pair_tensor_gb": peak_pair_gb,
                         "peak_ram_gb_estimate": None if not bench else
                         round(bench["points"]["W30"]["peak_rss_gb_after"] + 0.5, 1),
                         "note": "estimate only; never a stop limit"},
            "resources": {"disk_free_gb": round(free / 2 ** 30, 1), "ram": ram, "cpu_count": os.cpu_count()},
            "concurrency": {"processes": 1, "numba_threads": os.environ.get("NUMBA_NUM_THREADS"),
                            "layer": "Numba prange inside the pair kernel; forward / backward sequential per chain"},
            "resume": "per configuration: files first, sha256, manifest (complete) last; a hit needs the same content "
                      "key, status COMPLETE and every file hash; status.json per configuration; re-running --export "
                      "recomputes only missing / damaged configurations",
            "seconds": time.perf_counter() - t0}
    atomic_write_json(plan, fam_dir(cfg) / "plan.json")
    log(f"plan: {len(cfgs)} configs, {len(srcs)} sources, ETA compute {eta_c:.0f}s + write {eta_w:.0f}s, disk "
        f"{disk / 2 ** 30:.2f} GiB, free {free / 2 ** 30:.0f} GiB")
    return plan


# ------------------------------------------------------------------------------------------------ export
def write_source_files(ctx: Ctx, src: dict, srec: dict, sa: np.ndarray) -> dict:
    import polars as pl
    d = fam_dir(ctx.cfg) / "sources" / src["source_oracle_id"]
    d.mkdir(parents=True, exist_ok=True)
    L = ctx.ca.L
    p = d / "source_reference_only.parquet"
    df = pl.DataFrame({"row": np.arange(L, dtype=np.int32), "label_minute_ns": ctx.ca.t_ns[1:L + 1],
                       "source_class": SL.side_class(sa[1:L + 1])})
    atomic_write_parquet(df, p)
    sha = ST.sha256_file(p)
    rec = {**srec, "source_reference_only": {"path": rel(p), "sha256": sha,
                                             "role": "source_reference_only (hard source class at the label minute; "
                                                     "diagnostics only, never a default target)"}}
    atomic_write_json(rec, d / "source.json")
    return rec["source_reference_only"]


def run_export(cfg: dict, only: list[str] | None = None, log=print, chunk=None) -> dict:
    t0 = time.perf_counter()
    plan_p = fam_dir(cfg) / "plan.json"
    if not plan_p.exists():
        raise RuntimeError("no plan.json: run --plan first")
    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    jit = R._jit_warm()
    ctx = Ctx(cfg, log)
    cfgs = grid_configs(ctx.dec)
    if [c["soft_teacher_id"] for c in cfgs] != [c["soft_teacher_id"] for c in plan["configs"]]:
        raise RuntimeError("configurations differ from the plan")
    stp = fam_dir(cfg) / "status.json"
    status = json.loads(stp.read_text(encoding="utf-8")) if stp.exists() else {"configs": {}}
    by_src = {}
    for c in cfgs:
        by_src.setdefault(c["source_oracle_id"], []).append(c)
    for o, cs in by_src.items():
        if only and o not in only:
            continue
        t = time.perf_counter()
        meta = ctx.meta[o]
        try:
            src = resolve_source(cfg, o, meta)
        except Exception as e:                     # recorded, the other sources continue
            for c in cs:
                status["configs"][c["soft_teacher_id"]] = {"status": "BLOCKED", "reason": f"source: {e}"}
            atomic_write_json(status, stp)
            log(f"  {o}: BLOCKED ({e})")
            continue
        ps = plan["sources"][o]
        if src["sha256"] != ps["sha256"]:
            raise RuntimeError(f"{o}: source sha256 differs from the plan")
        sk, skf = source_key(src, ctx.ca, ctx.range_ns)
        al = ctx.alignment(src)
        srec = {"source_key": sk, "source_key_fields": skf, "support_rows": al["support_rows"],
                "replay_rel_check": ps["replay_rel_check"]}
        sro = write_source_files(ctx, src, {**ps, **srec}, al["side_after"])
        log(f"  {o}: {src['n_trades']} trades, M {ps['n_events']} (source prep {time.perf_counter() - t:.2f}s)")
        for c in cs:
            sid = c["soft_teacher_id"]
            try:
                if reuse_candidate(cfg, c):
                    res = reuse_one(ctx, src, srec, c, log)
                    if res["status"] != "COMPLETE":
                        log(f"    {sid}: not reusable ({res['reason']}) -> computed")
                        res = export_one(ctx, src, srec, c, log, chunk)
                else:
                    res = export_one(ctx, src, srec, c, log, chunk)
                m = res["manifest"]
                status["configs"][sid] = {"status": res["status"], "origin": res["origin"], "cached": res["cached"],
                                          "dir": res["dir"], "content_key": res["content_key"],
                                          "reuse_record": res.get("reuse_record"),
                                          "source_reference_only": sro,
                                          "reasons": m.get("export_status", {}).get("reasons", [])}
            except JS.JointFamilyError as e:
                status["configs"][sid] = {"status": "BLOCKED", "reason": f"family: {e}"}
                log(f"    {sid}: BLOCKED ({e})")
            except Exception as e:
                status["configs"][sid] = {"status": "FAILED", "reason": f"{type(e).__name__}: {e}"}
                log(f"    {sid}: FAILED ({type(e).__name__}: {e})")
            atomic_write_json(status, stp)
    vals = list(status["configs"].values())
    status.update(t=R.now(), n_configs=len(cfgs),
                  counts={k: sum(v["status"] == k for v in vals) for k in ("COMPLETE", "INCOMPLETE", "BLOCKED", "FAILED")},
                  computed=sum(v.get("origin") == "computed" for v in vals if v["status"] == "COMPLETE"),
                  reused=sum(v.get("origin") == "reused" for v in vals if v["status"] == "COMPLETE"),
                  last_run={"seconds": time.perf_counter() - t0, "jit_first_call_s": jit, "context_load_s": ctx.t_load,
                            "peak_rss_gb": R._peak_gb(), "env": R.env_info(), "git": R._git(), "chunk_layers": chunk})
    atomic_write_json(status, stp)
    log(f"export: {status['counts']} (computed {status['computed']}, reused {status['reused']}) in "
        f"{time.perf_counter() - t0:.1f}s, peak {R._peak_gb()} GB")
    return status


# ------------------------------------------------------------------------------------------------ registry / verify
def alias_groups(arts: list[dict]) -> list[list[str]]:
    """Groups of logical configurations whose labels files have identical content. Every logical entry is kept
    (no configuration is dropped for similarity / low entropy); the group is recorded on each member."""
    groups = {}
    for e in arts:
        if e["status"] == "COMPLETE":
            groups.setdefault(e["files"]["labels"]["sha256"], []).append(e["soft_teacher_id"])
    alias = [g for g in groups.values() if len(g) > 1]
    for e in arts:
        e["alias_group"] = next((g for g in alias if e["soft_teacher_id"] in g), None)
    return alias


def build_registry(cfg: dict) -> dict:
    """registry.json: one entry per logical configuration (216, also when two share identical q)."""
    dec = validate_family(cfg)
    cfgs = grid_configs(dec)
    st = json.loads((fam_dir(cfg) / "status.json").read_text(encoding="utf-8"))["configs"]
    plan = json.loads((fam_dir(cfg) / "plan.json").read_text(encoding="utf-8"))
    arts = []
    for c in cfgs:
        s = st.get(c["soft_teacher_id"], {"status": "MISSING"})
        e = {"soft_teacher_id": c["soft_teacher_id"], "source_oracle_id": c["source_oracle_id"], "tau": c["tau"],
             "tau_str": c["tau_str"], "W": c["W"], "d_min": c["d_min"], "d_max": c["d_max"],
             "semantics": ST.SEMANTICS, "target_kind": ST.TARGET_KIND, "status": s["status"],
             "label_dependency_end": C.ns_iso(C.iso_to_ns(cfg["periods"]["holdout_start"])),
             "source_horizon": [cfg["periods"]["history_start"], cfg["periods"]["holdout_start"]],
             "horizon_role": "full development supervision (never a cut for an earlier training end)"}
        src = plan["sources"][c["source_oracle_id"]]
        e["source"] = {k: src[k] for k in ("path", "sha256", "teacher_code_key", "status", "terminal", "f", "mode",
                                           "h_min", "K", "source_key")}
        if s["status"] == "COMPLETE":
            d = C.ROOT / s["dir"]
            e.update(origin=s["origin"], dir=s["dir"], content_key=s["content_key"],
                     source_reference_only=s["source_reference_only"],
                     manifest_sha256=ST.sha256_file(d / "manifest.json"))
            if s["origin"] == "reused":
                rr = json.loads((C.ROOT / s["reuse_record"]).read_text(encoding="utf-8"))
                e["files"] = rr["files"]
                e["reuse_record"] = s["reuse_record"]
                e["reuse_record_sha256"] = ST.sha256_file(C.ROOT / s["reuse_record"])
            else:
                e["files"] = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["files"]
        else:
            e["reason"] = s.get("reason") or s.get("reasons")
        arts.append(e)
    # logical duplicates (identical labels file content): all kept, alias groups recorded
    alias = alias_groups(arts)
    n_ok = sum(e["status"] == "COMPLETE" for e in arts)
    reg = {"t": R.now(), "kind": "soft_oracle_family_registry", "protocol_version": PROTOCOL,
           "family_id": cfg["run"]["family_id"], "target_kind": ST.TARGET_KIND, "semantics": ST.SEMANTICS,
           "semantics_fields": SEMANTICS, "decision_registry": cfg["decision_registry"],
           "periods": cfg["periods"], "classes": list(SL.CLASS_NAMES), "n_logical": len(arts),
           "counts": {"COMPLETE": n_ok, "computed": sum(e.get("origin") == "computed" for e in arts),
                      "reused": sum(e.get("origin") == "reused" for e in arts),
                      "blocked_or_failed": len(arts) - n_ok},
           "alias_groups": alias, "complete": n_ok == len(arts) == 216, "artifacts": arts,
           "relation": "configuration -> source -> period -> artefact -> checks -> hash"}
    atomic_write_json(reg, fam_dir(cfg) / "registry.json")
    return reg


def verify_entry(reg: dict, e: dict, cfg: dict, plan: dict) -> dict:
    """Read through the loader (hashes verified) and re-check integrity of the stored float32 q and float64 rho."""
    import polars as pl
    t = time.perf_counter()
    stg = ST.load(e["soft_teacher_id"], label_dependency_end=e["label_dependency_end"], registry=reg, verify=True)
    q = stg.q.astype(np.float64)
    L = int(plan["data"]["terminal_minute"])
    warm = int(cfg["periods"]["warmup_minutes"])
    hs = C.iso_to_ns(cfg["periods"]["history_start"])
    out = {"rows": int(len(q)), "rows_ok": bool(len(q) == L and np.array_equal(stg.decision_row, np.arange(L))),
           "support_ok": bool(np.array_equal(stg.in_support, np.arange(L) >= warm)),
           "time_ok": bool(int(stg.decision_ns[0]) == hs and np.all(np.diff(stg.decision_ns) > 0)),
           "q_dtype": str(stg.q.dtype), "q_finite": bool(np.isfinite(q).all()), "q_min": float(q.min()),
           "q_mass_err_f32": float(np.abs(q.sum(axis=1) - 1).max())}
    mx = q[stg.in_support].max(axis=1)
    out["soft_share_robust"] = float((mx < 1 - SOFT_ROW_EPS_ROBUST).mean())     # from the stored float32 q
    out["share_max_q_lt_0.9"] = float((mx < 0.9).mean())
    em, ev = ST.load_event_marginals(e["soft_teacher_id"], label_dependency_end=e["label_dependency_end"],
                                     registry=reg)
    em = em.sort(["event_id", "delta"])
    B = e["d_max"] - e["d_min"] + 1
    M = ev.height
    rho = em["rho"].to_numpy().reshape(M, B) if M else np.zeros((0, B))
    dst = em["domain_status"].to_numpy().reshape(M, B) if M else np.zeros((0, B), np.int8)
    dl = em["delta"].to_numpy().reshape(M, B) if M else np.zeros((0, B))
    u = ev["u_row"].to_numpy()
    out.update(M=int(M), delta_ok=bool(M == 0 or np.all(dl == np.arange(e["d_min"], e["d_max"] + 1)[None, :])),
               rho_mass_err=float(np.abs(rho.sum(axis=1) - 1).max()) if M else 0.0,
               rho_min=float(rho.min()) if M else 0.0,
               rho_outside_domain_max=float(np.abs(rho[dst != JS.D_IN]).max()) if (dst != JS.D_IN).any() else 0.0,
               source_zero_in_domain=bool(np.all(dst[:, -e["d_min"]] == JS.D_IN)) if M else True,
               events_increasing=bool(np.all(np.diff(u) > 0)) if M > 1 else True,
               M_equals_plan=bool(M == plan["sources"][e["source_oracle_id"]]["n_events"]))
    out["events"] = event_summary(rho, e["d_min"], e["d_max"], ev["kind"].to_numpy() if M else None)
    tol = cfg["checks"]
    out["ok"] = bool(out["rows_ok"] and out["support_ok"] and out["time_ok"] and out["q_finite"] and out["q_min"] >= 0
                     and out["q_mass_err_f32"] <= tol["float32_mass_atol"] and out["delta_ok"]
                     and out["rho_mass_err"] <= tol["rho_mass_atol"] and out["rho_min"] >= 0
                     and out["rho_outside_domain_max"] == 0.0 and out["source_zero_in_domain"]
                     and out["events_increasing"] and out["M_equals_plan"] and stg.q.dtype == np.float32)
    out["seconds"] = time.perf_counter() - t
    return out


def central_comparison(cfg: dict, reg: dict, log=print) -> dict:
    """Recompute the reused central variants (tau 0.001, W 15) now and compare with the reused files (bitwise)."""
    ctx = Ctx(cfg, log)
    out = {}
    for x in cfg["reuse"]["candidates"]:
        o = x["source"]
        sid = ST.soft_teacher_id(o, x["tau"], x["W"])
        e = next(a for a in reg["artifacts"] if a["soft_teacher_id"] == sid)
        src = resolve_source(cfg, o, ctx.meta[o])
        r = JS.joint_inference(ctx.ca, src["trades"], -x["W"], x["W"], float(x["tau"]))
        q32, _ = R.to_float32(r["q"])
        stg = ST.load(sid, label_dependency_end=e["label_dependency_end"], registry=reg)
        em, _ = ST.load_event_marginals(sid, label_dependency_end=e["label_dependency_end"], registry=reg)
        rho = em.sort(["event_id", "delta"])["rho"].to_numpy().reshape(r["rho"].shape)
        out[sid] = {"origin": e.get("origin"), "q_bitwise_equal": bool(np.array_equal(q32, stg.q)),
                    "q_max_abs_diff": float(np.abs(q32.astype(np.float64) - stg.q.astype(np.float64)).max()),
                    "rho_bitwise_equal": bool(np.array_equal(rho, r["rho"])),
                    "rho_max_abs_diff": float(np.abs(rho - r["rho"]).max())}
        log(f"  central {sid}: q bitwise {out[sid]['q_bitwise_equal']}, rho bitwise {out[sid]['rho_bitwise_equal']}")
    return out


def run_verify(cfg: dict, log=print) -> dict:
    t0 = time.perf_counter()
    reg = build_registry(cfg)
    plan = json.loads((fam_dir(cfg) / "plan.json").read_text(encoding="utf-8"))
    res = {}
    for e in reg["artifacts"]:
        if e["status"] != "COMPLETE":
            res[e["soft_teacher_id"]] = {"ok": False, "status": e["status"]}
            continue
        try:
            res[e["soft_teacher_id"]] = verify_entry(reg, e, cfg, plan)
        except ST.SoftTargetError as x:
            res[e["soft_teacher_id"]] = {"ok": False, "error": f"{type(x).__name__}: {x}"}
    cen = central_comparison(cfg, reg, log)
    old_after = {}
    for p in plan["reuse"]["old_export_hashes_before"]:
        old_after[p] = {f.name: ST.sha256_file(f) for f in sorted((C.ROOT / p).iterdir()) if f.is_file()}
    hist_ok = old_after == plan["reuse"]["old_export_hashes_before"]
    srcs_ok = {o: ST.sha256_file(C.ROOT / s["path"]) == s["sha256"] for o, s in plan["sources"].items()}
    n_ok = sum(v["ok"] for v in res.values())
    out = {"t": R.now(), "kind": "soft_family_verify", "registry_complete": reg["complete"], "n_verified_ok": n_ok,
           "n_logical": reg["n_logical"], "counts": reg["counts"], "alias_groups": reg["alias_groups"],
           "loader_read_all": n_ok == reg["n_logical"], "central_reuse_comparison": cen,
           "historical_reuse_hashes_unchanged": hist_ok, "source_hashes_unchanged": all(srcs_ok.values()),
           "source_hashes": srcs_ok, "entries": res, "seconds": time.perf_counter() - t0,
           "family_status": "COMPLETE" if (reg["complete"] and n_ok == 216 and hist_ok and all(srcs_ok.values())
                                           and all(v["q_bitwise_equal"] for v in cen.values())) else "INCOMPLETE"}
    atomic_write_json(out, fam_dir(cfg) / "verify.json")
    log(f"verify: {n_ok}/{reg['n_logical']} ok, registry complete {reg['complete']}, historical hashes {hist_ok}, "
        f"family {out['family_status']} ({out['seconds']:.1f}s)")
    return out


def status(cfg: dict) -> dict:
    d = fam_dir(cfg)
    try:
        dec = validate_family(cfg)
        n = len(grid_configs(dec))
    except FamilyDecisionError as e:
        return {"error": str(e)}
    out = {"family_dir": rel(d) if d.exists() else str(d), "n_configs": n,
           "plan": (d / "plan.json").exists(), "bench": [p.name for p in sorted(d.glob("bench_*.json"))]}
    if (d / "status.json").exists():
        s = json.loads((d / "status.json").read_text(encoding="utf-8"))
        out.update(counts=s.get("counts"), computed=s.get("computed"), reused=s.get("reused"))
    if (d / "verify.json").exists():
        v = json.loads((d / "verify.json").read_text(encoding="utf-8"))
        out["verify"] = {k: v[k] for k in ("family_status", "n_verified_ok", "n_logical", "loader_read_all")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("bench", "plan", "export", "verify", "report"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config) if a.config else None)
    try:
        validate_family(cfg)
    except FamilyDecisionError as e:
        print(f"REFUSED: {e}")
        return 2
    if any((a.bench, a.plan, a.export, a.verify)):
        from ..featgen.campaign4 import high_qos
        print("qos:", high_qos())
    if a.bench:
        run_bench(cfg, a.repeats)
    if a.plan:
        run_plan(cfg)
    if a.export:
        st = run_export(cfg, a.sources, chunk=cfg["joint"]["chunk_layers"])
        if st["counts"]["COMPLETE"] != st["n_configs"] and not a.sources:
            print("export not complete")
    if a.verify:
        v = run_verify(cfg)
        if v["family_status"] != "COMPLETE":
            return 3
    if a.report:
        from . import family_report
        family_report.build(cfg)
    if not any((a.bench, a.plan, a.export, a.verify, a.report)):
        print(json.dumps(status(cfg), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
