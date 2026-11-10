"""Feature-set campaign v4 for every Oracle of the frozen target registry (config `fit_v4.campaign`, contract §25).

    plan.json      immutable definition: 24 fitted Oracles + the f0_h0 control, order, FIXED budgets of unique valid
                   evaluations per generator, stage seeds, TPE settings, data / targets / BASE versions, metric,
                   working precision + float64 verification rule, score-code hash  ->  campaign_id = hash(plan)
    resources.json execution settings (pool threads, active Oracles, global bound of open configurations, parallel
                   stage preparations) - history of every session; never part of the fit definition
    status.json    rewritten about every 60 s: Oracles / stages done, valid evaluations / budget, throughput,
                   CPU / RAM / GPU, errors, forecast from the measured rate
    oracles/<id>/  state.json + stage studies (search4 / study4 checkpoints), and as soon as the Oracle is complete:
                   selected_features.json, stages.csv, features_development.parquet, generators_state/*.npz,
                   verification.json
    shared/        BASE reference (development rows of base-1.0) and the BASE state at the end of development
    manifest.json  all 25 Oracles: status, column counts, paths, sizes, sha256

Execution: ONE thread pool for every active Oracle (Numba evaluation kernels release the GIL; no nested pools), one
thread per active Oracle drives its sequential stages (TPE asks / tells in proposal order, batches of 8); while an
Oracle waits for the end of its batch, the pool works on the batches of the other Oracles. Stage preparation
(reference F0: parallel Numba kernels) runs under a small semaphore with a bounded Numba thread count. Development
data (OHLCV, BASE) are loaded once, read-only, shared by every Oracle. Changing the resources never changes proposals
or scores (deterministic seeds, ask / tell in proposal order, per-variant kernels sequential).

Holdout (2026-08-01 ..) is never read: SharedDev loads rows < 2026-08-01 only, targets only `calibration`
(data.load_targets refuses other periods); every loader call of the process is recorded in status / verification.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import common, data, gen3, metric4, opt4, search4, state as fstate

CAMPAIGN4_VERSION = "campaign4-1.0"
CONTROL = "f0_h0"
NS_MIN = 60_000_000_000


# ------------------------------------------------------------------------------------------------ plan
def _sha256(p: Path) -> str:
    return data._sha256(Path(p))


def oracle_list() -> tuple[list[str], str]:
    """24 registry points + the f0 control, cross-checked with the target manifest / checks (calibration)."""
    reg = json.loads((data.ROOT / "data/results/oracle_v1/family/registry.json").read_text())
    pts = [p["point_id"] for p in reg["points"]]
    ctl = reg["control"]["point_id"]
    man = json.loads(data.TARGETS_MANIFEST.read_text(encoding="utf-8"))
    parts = set(man["periods"]["calibration"]["partitions"])
    if len(pts) != 24 or ctl != CONTROL or set(pts) | {ctl} != parts:
        raise RuntimeError(f"registry ({len(pts)} points + {ctl}) != calibration partitions ({len(parts)})")
    return sorted(pts), ctl


def build_plan(cfg: dict) -> dict:
    f = cfg["fit_v4"]
    camp = f["campaign"]
    pts, ctl = oracle_list()
    man = json.loads(data.TARGETS_MANIFEST.read_text(encoding="utf-8"))
    chk = json.loads(data.TARGETS_CHECKS.read_text(encoding="utf-8"))
    tg = {}
    for o in pts + [ctl]:
        p = man["periods"]["calibration"]["partitions"][o]
        c = chk["calibration"]["partitions"][o]
        if not (c["ok"] and c["complete"] and c["rows"] == p["rows"]):
            raise RuntimeError(f"targets calibration/{o} not ok / complete")
        tg[o] = {"targets_sha256": p["targets_sha256"], "rows": int(p["rows"]), "checks_ok": True}
    order = list(camp["order"])
    if order != list(f["order"]):
        raise RuntimeError("campaign order != fit_v4.order")
    budgets = {k: int(v) for k, v in camp["budgets"].items()}
    seed = int(f["seed"])
    s, _, _ = data.grid_range()
    n_dev = data.dev_end_index()
    bman = json.loads((data.BASE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    plan = {
        "kind": "featgen-v4-campaign", "version": CAMPAIGN4_VERSION,
        "instruction": camp["instruction"],
        "oracles_fit": pts, "control": ctl,
        "order": order, "budgets_unique_valid": budgets, "budget_per_oracle": int(sum(budgets.values())),
        "method": "tpe", "tpe": {fam: opt4.settings("tpe", fam, cfg) for fam in order},
        "domains": {fam: cfg["domains"]["families"][fam] for fam in order},
        "domains_fixed": cfg["domains"].get("fixed", {}),
        "main_seed": seed,
        "stage_seeds": {o: {str(si): search4.stage_seed(seed, o, si, fam) for si, fam in enumerate(order)}
                        for o in pts},
        "stage_seed_rule": "sha256(json [main seed, oracle id, stage number, generator])[:4] little endian mod 2^31-1",
        "max_proposal_factor": float(camp["max_proposal_factor"]),
        "acceptance": "float64 ranking score_v4 > 0 and float64 confirmation score_v4 > 0 (whole output set)",
        "metric4": metric4.METRIC4_VERSION, "score_v4": "s0 - max(0, s1, s2, s3)",
        "metric_config": {k: cfg[k] for k in ("loss", "reference", "correction", "evaluation", "score", "context")},
        "semantics": {fam: gen3.SEMANTICS[fam] for fam in order},
        "precision": {"search_exec": camp["precision"], "verification_exec": "cpu-f64",
                      "tolerance": "1e-5 + 1e-3 |reference|", "fallback": "stage repeated once in cpu-f64 with "
                      "its full budget and a new history when the winner's verification fails",
                      "features": "float64", "generator_states": "float64", "targets": "float64",
                      "bin_codes": "uint8"},
        "data": {"grid_start": s.isoformat(), "dev_rows": n_dev, "dev_end_exclusive": cfg["data"]["dev_end"],
                 "targets_period": "calibration", "holdout": cfg["data"]["holdout"]["start"] + " .. now (closed)",
                 "base_schema": bman["schema_version"], "base_code_id": bman.get("code_id"),
                 "base_manifest_sha256": _sha256(data.BASE_ROOT / "manifest.json"),
                 "base_checks_sha256": _sha256(data.BASE_ROOT / "checks.json"),
                 "bars": json.loads((data.ROOT / "configs/base_features.json").read_text())["input"]["bar_version"],
                 "targets": tg, "targets_manifest_sha256": _sha256(data.TARGETS_MANIFEST),
                 "anchor": cfg["warmup"]["anchor"], "burn_in_minutes": int(cfg["warmup"]["burn_in_minutes"]),
                 "blocks": int(cfg["data"]["blocks"]), "embargo_minutes": int(cfg["data"]["embargo_minutes"])},
        "code": {"score_modules": list(common.V4_SCORE_MODULES),
                 "score_code_hash": common.module_hash(common.V4_SCORE_MODULES)},
    }
    plan["campaign_id"] = hashlib.sha1(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]
    return plan


def campaign_root(cfg, plan) -> Path:
    return data.ROOT / cfg["fit_v4"]["campaign"]["root"] / plan["campaign_id"]


def _definition(plan: dict) -> dict:
    """The fit definition without the code hash and the id (compared when an amended campaign is resumed)."""
    d = json.loads(json.dumps(plan))
    d.pop("campaign_id", None)
    d.get("code", {}).pop("score_code_hash", None)
    return d


def write_plan(cfg) -> tuple[dict, Path]:
    """New campaign: build + store plan.json. Resumed campaign (config fit_v4.campaign.campaign_id set): load its
    stored plan; the current definition must be identical, and a different score-code hash must be covered by a
    recorded amendment (amendments.json: from -> to hash, reason, effect) - the campaign id never changes."""
    plan = build_plan(cfg)
    cid = cfg["fit_v4"]["campaign"].get("campaign_id")
    if cid:
        root = data.ROOT / cfg["fit_v4"]["campaign"]["root"] / cid
        stored = json.loads((root / "plan.json").read_text())
        if _definition(stored) != _definition(plan):
            raise RuntimeError(f"campaign {cid}: the current definition differs from its plan.json: refusing to mix")
        cur = plan["code"]["score_code_hash"]
        if cur != stored["code"]["score_code_hash"]:
            am = _load_json(root / "amendments.json") or {"amendments": []}
            chain = {stored["code"]["score_code_hash"]}
            for a in am["amendments"]:
                if a["from_score_code_hash"] in chain:
                    chain.add(a["to_score_code_hash"])
            if cur not in chain:
                raise RuntimeError(f"campaign {cid}: score code {cur} not covered by a recorded amendment")
        return stored, root
    root = campaign_root(cfg, plan)
    root.mkdir(parents=True, exist_ok=True)
    p = root / "plan.json"
    if p.exists():
        old = json.loads(p.read_text())
        if old != json.loads(json.dumps(plan)):
            raise RuntimeError(f"{p} exists with other content: the plan is immutable")
    else:
        atomic_write_json(plan, p)
    return plan, root


def _load_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


# ------------------------------------------------------------------------------------------------ helpers
_READS: list = []
_READS_LOCK = threading.Lock()


def _install_read_spy():
    """Record every data loader call of the process (holdout evidence)."""
    if getattr(data, "_campaign_spy", False):
        return
    lt, lo, lb = data.load_targets, data.load_ohlcv, data.load_base

    def load_targets(period, oracle, *a, **k):
        with _READS_LOCK:
            _READS.append(["targets", period, oracle, bool(k.get("allow_holdout", False))])
        return lt(period, oracle, *a, **k)

    def load_ohlcv(dev_only=True):
        with _READS_LOCK:
            _READS.append(["ohlcv", "dev_only" if dev_only else "FULL"])
        return lo(dev_only=dev_only)

    def load_base(dev_only=True):
        with _READS_LOCK:
            _READS.append(["base", "dev_only" if dev_only else "FULL"])
        return lb(dev_only=dev_only)
    data.load_targets, data.load_ohlcv, data.load_base = load_targets, load_ohlcv, load_base
    data._campaign_spy = True


def reads_summary() -> dict:
    with _READS_LOCK:
        r = list(_READS)
    bad = [x for x in r if (x[0] == "targets" and (x[1] != "calibration" or x[3])) or
           (x[0] in ("ohlcv", "base") and x[1] != "dev_only")]
    return {"calls": len(r), "targets_periods": sorted({x[1] for x in r if x[0] == "targets"}),
            "ohlcv_base": sorted({x[1] for x in r if x[0] != "targets"}), "holdout_reads": bad,
            "holdout_read": bool(bad)}


def _gpu() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        u, m, t = [float(x) for x in out.stdout.strip().split(",")]
        return {"util_pct": u, "mem_used_mib": m, "mem_total_mib": t}
    except Exception:                                        # noqa: BLE001 - monitoring only
        return None


def _iso(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()


def high_qos() -> dict:
    """Opt the process out of Windows power throttling (EcoQoS / efficiency mode). Measured 2026-11-10: a process
    started from a background session had its threads confined to the 8 E-cores after ~5 s of load (P-cores ~30%);
    with EXECUTION_SPEED throttling disabled all 20 logical CPUs run at 100% (2.4x the work of a 30 s Numba burn).
    Execution only (no effect on any result)."""
    if os.name != "nt":
        return {"applied": False, "reason": "not Windows"}
    import ctypes
    from ctypes import wintypes

    class _PPTS(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.SetProcessInformation.restype = wintypes.BOOL
    st = _PPTS(1, 0x1 | 0x4, 0)                       # EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION -> never throttle
    ok = bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st)))
    return {"applied": ok, "error": ctypes.get_last_error() if not ok else 0,
            "setting": "ProcessPowerThrottling EXECUTION_SPEED off"}


QOS = {"applied": False, "reason": "not requested"}


# ------------------------------------------------------------------------------------------------ campaign
class Campaign:
    def __init__(self, cfg: dict | None = None, log=None):
        self.cfg = cfg or gen3.config()
        self.plan, self.root = write_plan(self.cfg)
        self.cid = self.plan["campaign_id"]
        self.log = log or (lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
        self.cost = self._cost_weights()
        self.progress: dict[str, dict] = {}
        self.errors: list = []
        self.oracle_status: dict[str, str] = {}
        self.shared = None
        self._stop = threading.Event()

    def _cost_weights(self) -> dict:
        """s per evaluation on 8 workers (fit_v4 budgets 10 min) - weights of the forecast only."""
        b = self.cfg["fit_v4"]["budgets"]["10min"]["unique_valid"]
        return {f: 600.0 * 8 / float(b[f]) for f in self.plan["order"]}

    def odir(self, o) -> Path:
        return self.root / "oracles" / o

    def _load_state(self, o):
        p = self.odir(o) / "state.json"
        return json.loads(p.read_text()) if p.exists() else None

    # ---- work units (forecast)
    def remaining_units(self) -> tuple[float, float]:
        tot = rem = 0.0
        for o in self.plan["oracles_fit"]:
            st = self._load_state_cached(o)
            pr = self.progress.get(o, {})
            for si, fam in enumerate(self.plan["order"]):
                b = self.plan["budgets_unique_valid"][fam]
                u = b * self.cost[fam]
                tot += u
                s = (st or {}).get("stages", {}).get(str(si), {})
                if s.get("status") in search4.DONE:
                    continue
                if pr.get("stage") == si:
                    rem += max(0, b - int(pr.get("n_valid", 0))) * self.cost[fam]
                else:
                    rem += u
        return tot, rem

    _sc: dict = {}

    def _load_state_cached(self, o):
        p = self.odir(o) / "state.json"
        if not p.exists():
            return None
        m = p.stat().st_mtime
        c = self._sc.get(o)
        if c is None or c[0] != m:
            try:
                self._sc[o] = (m, json.loads(p.read_text()))
            except Exception:                                # noqa: BLE001 - file replaced while reading
                return c[1] if c else None
        return self._sc[o][1]

    # ---- status
    def write_status(self, t_start, hist, res):
        import psutil
        tot, rem = self.remaining_units()
        now = time.time()
        hist.append((now, rem))
        while len(hist) > 2 and now - hist[0][0] > 1800:
            hist.pop(0)
        rate = None
        if len(hist) >= 2 and hist[-1][0] > hist[0][0]:
            rate = (hist[0][1] - hist[-1][1]) / (hist[-1][0] - hist[0][0])
        st_or = {}
        n_valid = n_budget = 0
        stages_done = 0
        for o in self.plan["oracles_fit"]:
            st = self._load_state_cached(o) or {}
            done = [k for k, s in st.get("stages", {}).items() if s.get("status") in search4.DONE]
            stages_done += len(done)
            pr = self.progress.get(o, {})
            nv = sum(int(s.get("n_valid", 0)) for k, s in st.get("stages", {}).items() if k in done)
            if pr.get("stage") is not None and str(pr["stage"]) not in done:
                nv += int(pr.get("n_valid", 0))
            n_valid += nv
            n_budget += self.plan["budget_per_oracle"]
            st_or[o] = {"status": self.oracle_status.get(o, st.get("status", "PENDING")),
                        "stages_done": len(done), "accepted": [a["family"] for a in st.get("accepted", [])],
                        "current": {k: pr.get(k) for k in ("stage", "family", "exec", "phase", "n_valid", "budget")}
                        if pr else None}
        p = psutil.Process()
        vm = psutil.virtual_memory()
        status = {
            "campaign_id": self.cid, "updated": datetime.now(timezone.utc).isoformat(),
            "session_elapsed_s": now - t_start, "resources": res,
            "oracles_complete": sum(1 for v in st_or.values() if v["status"] in ("COMPLETE", "EXPORTED")),
            "oracles_exported": sum(1 for v in st_or.values() if v["status"] == "EXPORTED"),
            "stages_done": stages_done, "stages_total": len(self.plan["oracles_fit"]) * len(self.plan["order"]),
            "valid_evaluations": n_valid, "budget_total": n_budget,
            "work_units_total": tot, "work_units_remaining": rem,
            "rate_units_per_s_30min": rate,
            "forecast_remaining_s": (rem / rate) if rate and rate > 0 else None,
            "cpu_pct_system": psutil.cpu_percent(interval=None), "rss_gb": p.memory_info().rss / 1e9,
            "ram_available_gb": vm.available / 1e9, "gpu": _gpu(),
            "errors": self.errors[-20:], "oracles": st_or, "reads": reads_summary(),
            "note": "forecast = remaining work units (budget x measured s/evaluation per generator) / units completed "
                    "per second over the last 30 minutes of THIS run; not a linear core extrapolation"}
        atomic_write_json(status, self.root / "status.json")
        return status

    # ---- shared pieces
    def ensure_shared(self):
        if self.shared is None:
            self.shared = common.SharedDev()
        return self.shared

    def base_reference(self) -> dict:
        """shared/base_development.json + BASE state at the end of development (computed from the dev bars by the
        batch kernel of BASE; checked against the stored BASE rows)."""
        sd = self.root / "shared"
        sd.mkdir(parents=True, exist_ok=True)
        ref = sd / "base_development.json"
        if ref.exists():
            return json.loads(ref.read_text())
        from trilevel_v1 import base_features as bf
        from trilevel_v1 import base_pipeline as bp
        sh = self.ensure_shared()
        s, _, _ = data.grid_range()
        n = data.dev_end_index()
        e = datetime.fromtimestamp(s.timestamp() + n * 60, tz=timezone.utc)
        bars = bp.load_bars_range(bp.bar_root(json.loads((data.ROOT / "configs/base_features.json").read_text())),
                                  s, e)
        if bars.height != n:
            raise RuntimeError("dev bars rows")
        core, st = bf.build_base(bars, bf.BaseState(code_id=bf.code_id()))
        core_cols = [c for c in sh.base_names if c in core.columns]
        stored = sh.base_x[:, [sh.base_names.index(c) for c in core_cols]]
        rebuilt = core.select([pl.col(c).cast(pl.Float64) for c in core_cols]).fill_null(np.nan).to_numpy()
        same = bool(np.array_equal(stored, rebuilt, equal_nan=True))
        if not same:
            raise RuntimeError("BASE rebuilt from development bars != stored BASE development rows")
        stj = st.to_json()
        atomic_write_json({"state": stj, "last_minute_start": _iso(int(sh.ohlcv["minute_start_ns"][-1])),
                           "dev_end_exclusive": self.plan["data"]["dev_end_exclusive"],
                           "kernel": "base_features._candle_kernel (build_base over the development bars)",
                           "extensions_state": {
                               "log_trade_count_1m, taker_imbalance_1m": "per-minute (no state)",
                               "time_to_next_funding_seconds": "calendar of the decision time (no state)",
                               "last_known_funding_rate": {
                                   "value_at_last_dev_minute": float(sh.base_x[-1, sh.base_names.index(
                                       "last_known_funding_rate")]),
                                   "rule": "last funding record available at the decision time"}},
                           "check": {"core_columns_equal_stored_rows": same, "columns": core_cols}},
                          sd / "base_state_dev_end.json")
        out = {"base": "data/results/base/base-1.0", "schema_version": sh.bmeta["schema_version"],
               "code_id": sh.bmeta["code_id"], "columns": list(sh.base_names), "rows": [0, n],
               "first_minute": _iso(int(sh.ohlcv["minute_start_ns"][0])),
               "last_minute": _iso(int(sh.ohlcv["minute_start_ns"][-1])),
               "dev_end_exclusive": self.plan["data"]["dev_end_exclusive"],
               "read_rule": "core + enabled extensions joined on minute_start, minute_start < dev end (data.load_base"
                            " dev_only=True)", "manifest_sha256": self.plan["data"]["base_manifest_sha256"],
               "values_sha1": common.array_hash(sh.base_x),
               "state_file": "shared/base_state_dev_end.json",
               "state_sha256": _sha256(sd / "base_state_dev_end.json")}
        atomic_write_json(out, ref)
        return out

    # ---- f0 control
    def control(self) -> dict:
        o = self.plan["control"]
        od = self.odir(o)
        od.mkdir(parents=True, exist_ok=True)
        p = od / "selected_features.json"
        if p.exists():
            return json.loads(p.read_text())
        t = data.load_targets("calibration", o)
        ref = np.unique(t["ref_action"]).tolist()
        legal = int(t["legal"].sum())
        ok = legal == 0 and t["K"] == 0
        if not ok:
            raise RuntimeError(f"{o}: control has legal non-KEEP actions ({legal}) or K={t['K']}")
        base = self.base_reference()
        spec = {"campaign_id": self.cid, "oracle": o, "status": "CONTROL_FLAT_BASE",
                "reason": "f = 0: budget K = 0, the Oracle stays FLAT; no legal non-KEEP action on any of the "
                          f"{t['n']} calibration rows -> nothing that needs a prediction; no parameter search",
                "control_check": {"rows": int(t["n"]), "legal_non_keep_actions": legal, "K": int(t["K"]),
                                  "ref_action_values": ref, "targets_sha256": t["targets_sha256"]},
                "base": base, "generators": [], "skipped": [],
                "columns": list(base["columns"]), "n_base": len(base["columns"]), "n_added": 0,
                "n_total": len(base["columns"]),
                "table": {"kind": "shared BASE (no physical copy)", "path": base["base"], "rows": base["rows"]},
                "base_state": base["state_file"]}
        atomic_write_json(spec, p)
        stp = od / "stages.csv"
        with open(stp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(STAGE_COLS)
            for si, fam in enumerate(self.plan["order"]):
                w.writerow([o, si, fam, "NOT_APPLICABLE_CONTROL", "f0 control: no legal alternative to KEEP"]
                           + [""] * (len(STAGE_COLS) - 5))
        return spec

    # ---- run
    def _claim(self, o) -> bool:
        """Atomic claim of an Oracle by one process (O_EXCL file); a claim of a dead process is taken over."""
        import psutil
        p = self.odir(o) / "claim.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    d = json.loads(p.read_text())
                except Exception:                            # noqa: BLE001 - being written right now
                    return False
                if d.get("pid") != os.getpid() and psutil.pid_exists(int(d.get("pid", -1))):
                    return False
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
                continue
            with os.fdopen(fd, "w") as fh:
                fh.write(json.dumps({"pid": os.getpid(), "t": datetime.now(timezone.utc).isoformat()}))
            return True
        return False

    def _release(self, o):
        try:
            (self.odir(o) / "claim.json").unlink()
        except FileNotFoundError:
            pass

    def _session_res(self, **kw):
        res = dict(kw, qos=QOS, exec_code_hash=common.module_hash(common.V4_EXEC_MODULES),
                   score_code_hash=common.module_hash(common.V4_SCORE_MODULES),
                   started=datetime.now(timezone.utc).isoformat())
        if res["score_code_hash"] != self.plan["code"]["score_code_hash"]:
            am = _load_json(self.root / "amendments.json") or {"amendments": []}
            ok = [a for a in am["amendments"] if a["to_score_code_hash"] == res["score_code_hash"]]
            if not ok:
                raise RuntimeError("score code changed since the plan was written (no recorded amendment): new plan "
                                   "/ campaign needed")
            res["amendment"] = ok[-1]["id"]
        return res

    def _append_session(self, res):
        rp = self.root / "resources.json"
        hist_r = json.loads(rp.read_text()) if rp.exists() else {"sessions": []}
        hist_r["sessions"].append(res)
        atomic_write_json(hist_r, rp)

    def _end_session(self, res):
        rp = self.root / "resources.json"
        hist_r = json.loads(rp.read_text())
        hist_r["sessions"][-1] = res
        atomic_write_json(hist_r, rp)

    def run(self, workers: int, active: int, gate: int, prep: int, minutes: float | None = None,
            oracles: list | None = None, child: int | None = None, deadline: float | None = None) -> dict:
        """One process: `active` Oracle threads on one pool of `workers` threads. child = index of a process started
        by run_multi (then the parent writes status / resources / manifest; this process writes progress/p<i>.json)."""
        _install_read_spy()
        res = self._session_res(workers=workers, active_oracles=active, gate_open_configs=gate, parallel_prep=prep,
                                prep_numba_threads=max(1, workers // max(1, prep)), inflight_per_oracle=8,
                                minutes_limit=minutes, child=child, pid=os.getpid())
        if child is None:
            self._append_session(dict(res, processes=1))
        if deadline is None and minutes:
            deadline = time.time() + 60 * minutes
        self.ensure_shared()
        self.base_reference()
        self.control()
        todo = [o for o in (oracles or self.plan["oracles_fit"])]
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="eval")
        gsem = threading.Semaphore(gate)
        psem = threading.Semaphore(prep)
        nthr = res["prep_numba_threads"]

        def prep_fn(build):
            import numba
            with psem:
                numba.set_num_threads(nthr)
                try:
                    return build()
                finally:
                    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
        q = list(todo)
        qlock = threading.Lock()
        t_start = time.time()
        sessions = {}

        def worker():
            while True:
                with qlock:
                    if deadline and time.time() >= deadline:
                        return
                    o = None
                    while q:
                        c = q.pop(0)
                        st_c = self._load_state(c)
                        if st_c is not None and st_c.get("status") == "COMPLETE" and \
                                (self.odir(c) / "verification.json").exists():
                            try:
                                self.check_exported(c, st_c)
                                self.oracle_status[c] = "EXPORTED"
                                continue
                            except Exception:                # noqa: BLE001 - re-export below
                                pass
                        if self._claim(c):
                            o = c
                            break
                    if o is None:
                        return
                pr = self.progress.setdefault(o, {})
                try:
                    self.oracle_status[o] = "RUNNING"
                    ctx = common.DevContext(o, self.cfg, shared=self.shared)
                    s4 = search4.Search4(o, self.cfg, self.odir(o), self.plan["order"],
                                         self.plan["budgets_unique_valid"], self.plan["main_seed"],
                                         precision=self.plan["precision"]["search_exec"], workers=workers,
                                         pool=pool, gate=gsem, shared=self.shared, prep=prep_fn,
                                         plan_id=self.cid, log=self.log,
                                         cache_dir=data.ROOT / self.cfg["output"]["reference_cache"],
                                         max_proposal_factor=self.plan["max_proposal_factor"], progress=pr,
                                         inflight=8)
                    t0 = time.time()
                    st = s4.run(deadline=deadline, ctx=ctx)
                    sessions[o] = time.time() - t0
                    self.oracle_status[o] = st["status"]
                    if st["status"] == "COMPLETE":
                        pr["phase"] = "export"
                        self.export_oracle(o, st, ctx)
                        self.oracle_status[o] = "EXPORTED"
                        self.log(f"[{o}] EXPORTED: {[a['family'] for a in st['accepted']]}")
                    del ctx
                except Exception as e:                       # one Oracle never destroys the others
                    self.oracle_status[o] = "ERROR"
                    self.errors.append({"oracle": o, "pid": os.getpid(), "t": datetime.now(timezone.utc).isoformat(),
                                        "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
                    self.log(f"[{o}] ERROR {type(e).__name__}: {e}")
                finally:
                    self._release(o)

        ths = [threading.Thread(target=worker, name=f"oracle{i}", daemon=True) for i in range(active)]
        for t in ths:
            t.start()
        hist = []
        while any(t.is_alive() for t in ths):
            try:
                if child is None:
                    self.write_status(t_start, hist, res)
                else:
                    self.write_progress(child)
            except Exception as e:                           # noqa: BLE001 - status must not stop the work
                self.log(f"status error {e}")
            for _ in range(20 if child is not None else 60):
                if not any(t.is_alive() for t in ths):
                    break
                time.sleep(1)
        pool.shutdown(wait=True)
        res["ended"] = datetime.now(timezone.utc).isoformat()
        res["wall_s"] = time.time() - t_start
        res["oracle_session_s"] = sessions
        if child is not None:
            self.write_progress(child, final=res)
            return {}
        status = self.write_status(t_start, hist, res)
        self._end_session(dict(res, processes=1))
        self.write_manifest()
        return status

    def write_progress(self, child, final=None):
        pd = self.root / "progress"
        pd.mkdir(exist_ok=True)
        atomic_write_json({"pid": os.getpid(), "t": time.time(), "progress": self.progress,
                           "oracle_status": self.oracle_status, "errors": self.errors, "reads": reads_summary(),
                           "final": final}, pd / f"p{child}.json")

    def run_multi(self, procs: int, workers: int, active: int, gate: int, prep: int,
                  minutes: float | None = None, oracles: list | None = None) -> dict:
        """`procs` processes (own GIL each: the Python / numpy parts of the evaluation and the TPE asks of different
        Oracles no longer serialise), each `active` Oracle threads on `workers` pool threads; Oracles are taken
        dynamically through atomic claim files. The parent prepares the shared pieces, aggregates the status every
        60 s and writes resources / manifest."""
        import sys
        _install_read_spy()
        res = self._session_res(processes=procs, workers_per_process=workers, active_per_process=active,
                                gate_per_process=gate, prep_per_process=prep, minutes_limit=minutes,
                                total_pool_threads=procs * workers, total_active_oracles=procs * active)
        self._append_session(res)
        self.ensure_shared()
        self.base_reference()
        self.control()
        import psutil
        for o in self.plan["oracles_fit"]:                   # stale claims (dead processes) of an earlier session
            c = _load_json(self.odir(o) / "claim.json") if (self.odir(o) / "claim.json").exists() else None
            if c is not None and not psutil.pid_exists(int(c.get("pid", -1))):
                self._release(o)
        pd = self.root / "progress"
        if pd.exists():
            for f in pd.glob("p*.json"):
                d = _load_json(f) or {}
                if not psutil.pid_exists(int(d.get("pid", -1))):
                    f.unlink()
        ld = self.root / "logs"
        ld.mkdir(exist_ok=True)
        deadline = time.time() + 60 * minutes if minutes else None
        env = dict(os.environ, PYTHONPATH=str(data.ROOT / "src"))
        kids = []
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for i in range(procs):
            cmd = [sys.executable, "-m", "trilevel_v1.featgen.campaign4", "--child", f"{stamp}_{i}", "--workers",
                   str(workers), "--active", str(active), "--gate", str(gate), "--prep", str(prep)]
            if deadline:
                cmd += ["--deadline", str(deadline)]
            if oracles:
                cmd += ["--oracles", ",".join(oracles)]
            fh = open(ld / f"{stamp}_p{i}.log", "w", encoding="utf-8")
            kids.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(data.ROOT)), fh))
            time.sleep(2)
        t_start = time.time()
        hist = []
        while True:
            alive = [k for k, _ in kids if k.poll() is None]
            self._merge_progress()
            try:
                self.write_status(t_start, hist, res)
            except Exception as e:                           # noqa: BLE001
                self.log(f"status error {e}")
            if not alive:
                break
            for _ in range(60):
                if all(k.poll() is not None for k, _ in kids):
                    break
                time.sleep(1)
        for k, fh in kids:
            fh.close()
        self._merge_progress()
        res["exit_codes"] = [k.returncode for k, _ in kids]
        res["ended"] = datetime.now(timezone.utc).isoformat()
        res["wall_s"] = time.time() - t_start
        status = self.write_status(t_start, hist, res)
        self._end_session(res)
        self.write_manifest()
        return status

    def _merge_progress(self):
        pd = self.root / "progress"
        reads_bad = []
        for f in sorted(pd.glob("p*.json")) if pd.exists() else []:
            try:
                d = json.loads(f.read_text())
            except Exception:                                # noqa: BLE001 - replaced while reading
                continue
            self.progress.update(d["progress"])
            self.oracle_status.update(d["oracle_status"])
            for e in d["errors"]:
                if e not in self.errors:
                    self.errors.append(e)
            reads_bad += d["reads"]["holdout_reads"]
        if reads_bad:
            with _READS_LOCK:
                _READS.extend(x for x in reads_bad if x not in _READS)

    # ---- export of one finished Oracle
    def export_oracle(self, o: str, st: dict, ctx) -> dict:
        od = self.odir(o)
        base = self.base_reference()
        sh = self.ensure_shared()
        n = int(ctx.n)
        names = list(sh.base_names)
        mats = [sh.base_x]
        gens = []
        ms = sh.ohlcv["minute_start_ns"]
        for a in st["accepted"]:
            g = gen3.make(a["family"], a["params"])
            Z = g.run(ctx.cols)
            if Z.shape != (n, len(a["columns"])) or gen3.column_names(a["family"], a["params"]) != a["columns"]:
                raise RuntimeError(f"{o}: accepted {a['key']} output does not match its column list")
            sp = od / "generators_state" / f"stage{a['stage']}_{a['family']}_{a['key']}.npz"
            gen3.save_state(g, a["family"], a["params"], sp, meta={
                "campaign_id": self.cid, "oracle": o, "anchor": self.plan["data"]["anchor"], "anchor_row": 0,
                "candles_processed": n, "last_minute_start": _iso(int(ms[-1])),
                "dev_end_exclusive": self.plan["data"]["dev_end_exclusive"]})
            mats.append(Z)
            names += a["columns"]
            gens.append({"position": len(gens), "stage": a["stage"], "family": a["family"], "key": a["key"],
                         "semantics": gen3.SEMANTICS[a["family"]], "params": a["params"],
                         "canonical": gen3.canonical(a["family"], a["params"]), "columns": a["columns"],
                         "n_columns": len(a["columns"]), "score_v4_f64": a["score_v4_f64"],
                         "confirm_score_v4_f64": a["confirm_score_v4_f64"], "search_exec": a["exec"],
                         "state_file": str(sp.relative_to(od)).replace("\\", "/"), "state_sha256": _sha256(sp),
                         "state_bytes": int(fstate.nbytes(g))})
        if len(set(names)) != len(names):
            raise RuntimeError(f"{o}: duplicate column names")
        X = np.column_stack(mats) if len(mats) > 1 else sh.base_x
        cols = {"row": np.arange(n, dtype=np.int64),
                "minute_start": pl.Series(ms).cast(pl.Datetime("ns", "UTC"))}
        df = pl.DataFrame(cols).with_columns([pl.Series(nm, np.ascontiguousarray(X[:, j])) for j, nm in
                                              enumerate(names)])
        tp = od / "features_development.parquet"
        atomic_write_parquet(df, tp)
        del df, X, mats
        stages = self.write_stages_csv(o, st)
        skipped = [{"stage": int(k), "family": s["family"], "status": s["status"], "reason": s.get("reason")}
                   for k, s in sorted(st["stages"].items(), key=lambda kv: int(kv[0])) if s["status"] != "ACCEPTED_V4"]
        spec = {"campaign_id": self.cid, "oracle": o,
                "status": "FITTED" if gens else "FITTED_BASE_ONLY",
                "status_note": None if gens else "no generator passed the rule (float64 ranking and confirmation "
                                                 "score_v4 > 0): the set is BASE",
                "base": base, "generators": gens, "skipped": skipped,
                "columns": names, "n_base": len(sh.base_names), "n_added": len(names) - len(sh.base_names),
                "n_total": len(names),
                "missing_rule": "NaN = generator warm-up, source gap or undefined value of the formula; rows are never "
                                "dropped per configuration and never filled with zeros",
                "key": {"row": "development grid row 0..n-1", "minute_start": "UTC minute start (decision at bar end)"},
                "anchor": self.plan["data"]["anchor"],
                "precision": {"features": "float64", "generator_states": "float64",
                              "search_exec": self.plan["precision"]["search_exec"], "decision_exec": "cpu-f64"},
                "data_range": {"rows": [0, n], "first_minute": _iso(int(ms[0])), "last_minute": _iso(int(ms[-1])),
                               "dev_end_exclusive": self.plan["data"]["dev_end_exclusive"], "holdout_read": False,
                               "targets_period": "calibration"},
                "hashes": {"targets_sha256": ctx.dev["targets_sha256"], "plan_id": self.cid,
                           "score_code_hash": self.plan["code"]["score_code_hash"],
                           "base_manifest_sha256": self.plan["data"]["base_manifest_sha256"],
                           "mask_hash": ctx.mask_hash},
                "files": {"table": tp.name, "table_sha256": _sha256(tp), "table_rows": n,
                          "stages": "stages.csv", "generators_state": "generators_state/",
                          "base_state": "../../" + base["state_file"]},
                "context_not_exported": "state_side, state_hold_left, budget_rate (Oracle context of the metric) are "
                                        "metric inputs, not causal market features: not in the table",
                "reproduce": f"PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4 "
                             f"--reproduce {o}",
                "stages_summary": stages}
        atomic_write_json(spec, od / "selected_features.json")
        ver = self.verify_oracle(o, spec, ctx)
        if not ver["ok"]:
            raise RuntimeError(f"{o}: verification failed: {ver}")
        return spec

    def write_stages_csv(self, o, st) -> list:
        rows = []
        for si, fam in enumerate(self.plan["order"]):
            s = st["stages"][str(si)]
            exe = s.get("exec")
            run = s.get("runs", {}).get(exe, {})
            b = s.get("best") or {}
            v = b.get("verification") or {}
            tr, ct = b.get("told") or {}, b.get("confirm_told") or {}
            r64, c64 = v.get("ranking") or {}, v.get("confirm") or {}
            nz = sorted(set((v.get("check_ranking") or {}).get("near_zero", []) +
                            ["confirm_" + x for x in (v.get("check_confirm") or {}).get("near_zero", [])]))
            runs_all = s.get("runs", {})
            rows.append({
                "oracle": o, "stage": si, "family": fam, "status": s["status"], "reason": s.get("reason"),
                "budget": s.get("budget"), "n_valid": run.get("n_valid"), "proposals": run.get("proposals"),
                "duplicates": run.get("duplicates"), "rejected": run.get("rejected"),
                "failed_generator": run.get("failed"), "exec": exe,
                "exec_fallback": json.dumps(s.get("exec_fallback")) if s.get("exec_fallback") else "",
                "valid_all_runs": sum(int(r.get("n_valid") or 0) for r in runs_all.values()),
                "seed": s.get("seed"), "winner_key": b.get("key"),
                "winner_params": json.dumps(b.get("params"), sort_keys=True) if b else "",
                **{f"s{i}_told": (tr.get("s") or [None] * 4)[i] for i in range(4)},
                "score_v4_told": tr.get("score_v4"), "confirm_score_v4_told": ct.get("score_v4"),
                **{f"s{i}_f64": (r64.get("s") or [None] * 4)[i] for i in range(4)},
                "score_v4_f64": r64.get("score_v4"),
                **{f"confirm_s{i}_f64": (c64.get("s") or [None] * 4)[i] for i in range(4)},
                "confirm_score_v4_f64": c64.get("score_v4"),
                "verify_pass": v.get("pass", True if exe == "cpu-f64" and b else None),
                "verify_max_abs_err": max([x for x in [(v.get("check_ranking") or {}).get("max_abs_err"),
                                                      (v.get("check_confirm") or {}).get("max_abs_err")]
                                           if x is not None], default=None),
                "near_zero": ";".join(nz), "columns_added": s.get("columns_added", 0),
                "base_plus_columns": s.get("base_plus_columns"), "stage_s": s.get("stage_s"),
                "search_wall_s": run.get("wall_s"), "prepare_s": sum(run.get("prepare_s", [])),
                "propose_s": run.get("propose_s"), "sessions": run.get("sessions")})
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=STAGE_COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
        p = self.odir(o) / "stages.csv"
        tmp = p.with_suffix(".csv.tmp")
        tmp.write_text(buf.getvalue(), encoding="utf-8")
        os.replace(tmp, p)
        return [{k: r[k] for k in ("stage", "family", "status", "n_valid", "budget", "score_v4_f64",
                                   "confirm_score_v4_f64", "columns_added")} for r in rows]

    # ---- verification of one exported set
    def verify_oracle(self, o: str, spec: dict, ctx, seg: int = 10080) -> dict:
        od = self.odir(o)
        sh = self.ensure_shared()
        n = int(ctx.n)
        out = {"oracle": o, "checks": {}}
        df = pl.read_parquet(od / spec["files"]["table"])
        c = out["checks"]
        c["schema"] = df.columns == ["row", "minute_start"] + spec["columns"]
        c["rows"] = df.height == n
        c["unique_names"] = len(set(spec["columns"])) == len(spec["columns"])
        c["row_key"] = bool(np.array_equal(df["row"].to_numpy(), np.arange(n)))
        msn = df["minute_start"].dt.epoch("ns").to_numpy()
        c["time_grid"] = bool(np.array_equal(msn, sh.ohlcv["minute_start_ns"]))
        dev_end = int(datetime.fromisoformat(self.plan["data"]["dev_end_exclusive"].replace("Z", "+00:00"))
                      .timestamp() * 1e9)
        c["no_holdout_rows"] = bool(msn.max() < dev_end)
        c["base_equal"] = bool(np.array_equal(df.select(sh.base_names).to_numpy(), sh.base_x, equal_nan=True))
        c["float64"] = all(df.schema[nm] == pl.Float64 for nm in spec["columns"])
        rep, cont, fin = [], [], []
        a0, b0 = n - 2 * seg, n - seg
        cols = ctx.cols
        for g in spec["generators"]:
            fam, prm = g["family"], g["params"]
            gen = gen3.make(fam, prm)
            Z = gen.run(cols)
            T = df.select(g["columns"]).to_numpy()
            rep.append(bool(np.array_equal(Z, T, equal_nan=True)))
            # final state: saved file == state of an uninterrupted run over all development rows
            lg, head = gen3.load_state(od / g["state_file"], fam, prm)
            A, Bst = fstate._arrays(lg), fstate._arrays(gen)
            fin.append(bool(sorted(A) == sorted(Bst) and all(np.array_equal(A[k], Bst[k], equal_nan=True)
                                                             for k in A))
                       and head.get("candles_processed") == n and _sha256(od / g["state_file"]) == g["state_sha256"])
            # continuation inside development: state saved BEFORE the segment, loaded, segment continued
            g1 = gen3.make(fam, prm)
            g1.run({k: v[:a0] for k, v in cols.items()})
            tmp = od / "verify_tmp" / f"{g['key']}.npz"
            gen3.save_state(g1, fam, prm, tmp, meta={"candles_processed": a0})
            g2, _ = gen3.load_state(tmp, fam, prm)
            zc = g2.run({k: v[a0:b0] for k, v in cols.items()})
            cont.append(bool(np.array_equal(zc, Z[a0:b0], equal_nan=True)))
            tmp.unlink()
        if (od / "verify_tmp").exists():
            (od / "verify_tmp").rmdir()
        c["reproduce_columns"] = all(rep)
        c["final_states"] = all(fin)
        c["state_continuation"] = all(cont)
        c["continuation_segment"] = {"rows": [a0, b0], "from": _iso(int(sh.ohlcv["minute_start_ns"][a0])),
                                     "to_exclusive": _iso(int(sh.ohlcv["minute_start_ns"][b0])),
                                     "state_saved_before_segment": True}
        c["spec_table_sha256"] = _sha256(od / spec["files"]["table"]) == spec["files"]["table_sha256"]
        rs = reads_summary()
        c["holdout_reads"] = rs["holdout_reads"]
        out["ok"] = all(v for k, v in c.items() if isinstance(v, bool)) and not rs["holdout_read"]
        out["per_generator"] = {g["key"]: {"reproduce": r, "final_state": f, "continuation": k}
                                for g, r, f, k in zip(spec["generators"], rep, fin, cont)}
        out["reads"] = rs
        out["t"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(out, od / "verification.json")
        return out

    def check_exported(self, o, st):
        spec = json.loads((self.odir(o) / "selected_features.json").read_text())
        ver = json.loads((self.odir(o) / "verification.json").read_text())
        if spec["campaign_id"] != self.cid or not ver["ok"]:
            raise RuntimeError(f"{o}: exported set of another campaign or not verified")

    # ---- manifest
    def write_manifest(self) -> dict:
        ors = {}
        for o in self.plan["oracles_fit"] + [self.plan["control"]]:
            od = self.odir(o)
            sp = od / "selected_features.json"
            st = self._load_state(o)
            ent = {"status": "PENDING" if st is None else st["status"]}
            if sp.exists():
                spec = json.loads(sp.read_text())
                ver = od / "verification.json"
                ent.update(status=spec["status"], n_base=spec["n_base"], n_added=spec["n_added"],
                           n_total=spec["n_total"], generators=[g["family"] for g in spec["generators"]],
                           verified=(json.loads(ver.read_text())["ok"] if ver.exists() else
                                     (True if o == self.plan["control"] else False)))
                files = {}
                for f in sorted(od.rglob("*")):
                    if not f.is_file() or ".tmp" in f.name or f.parent.name == "verify_tmp":
                        continue
                    files[str(f.relative_to(self.root)).replace("\\", "/")] = {"bytes": f.stat().st_size,
                                                                              "sha256": _sha256(f)}
                ent["files"] = files
            ors[o] = ent
        shared = {str(f.relative_to(self.root)).replace("\\", "/"): {"bytes": f.stat().st_size, "sha256": _sha256(f)}
                  for f in sorted((self.root / "shared").glob("*")) if f.is_file()}
        man = {"campaign_id": self.cid, "updated": datetime.now(timezone.utc).isoformat(), "oracles": ors,
               "shared": shared, "complete": all(v.get("verified") for v in ors.values()),
               "n_oracles": len(ors)}
        atomic_write_json(man, self.root / "manifest.json")
        return man

    def reproduce(self, o: str, out: Path | None = None) -> dict:
        """Rebuild the table of a finished Oracle from its selected_features.json alone (no search) and compare it
        with the stored table."""
        _install_read_spy()
        od = self.odir(o)
        spec = json.loads((od / "selected_features.json").read_text())
        sh = self.ensure_shared()
        cols = {k: sh.ohlcv[k] for k in ("open", "high", "low", "close", "volume")}
        mats, names = [sh.base_x], list(sh.base_names)
        for g in spec["generators"]:
            mats.append(gen3.make(g["family"], g["params"]).run(cols))
            names += g["columns"]
        X = np.column_stack(mats)
        T = pl.read_parquet(od / spec["files"]["table"]) if spec.get("files", {}).get("table") else None
        same = None
        if T is not None:
            same = bool(names == spec["columns"] and np.array_equal(T.select(names).to_numpy(), X, equal_nan=True))
        if out is not None:
            n = X.shape[0]
            df = pl.DataFrame({"row": np.arange(n, dtype=np.int64),
                               "minute_start": pl.Series(sh.ohlcv["minute_start_ns"]).cast(pl.Datetime("ns", "UTC"))}
                              ).with_columns([pl.Series(nm, X[:, j]) for j, nm in enumerate(names)])
            atomic_write_parquet(df, Path(out))
        return {"oracle": o, "columns": len(names), "equal_to_stored_table": same, "reads": reads_summary()}


STAGE_COLS = ["oracle", "stage", "family", "status", "reason", "budget", "n_valid", "proposals", "duplicates",
              "rejected", "failed_generator", "exec", "exec_fallback", "valid_all_runs", "seed", "winner_key",
              "winner_params", "s0_told", "s1_told", "s2_told", "s3_told", "score_v4_told", "confirm_score_v4_told",
              "s0_f64", "s1_f64", "s2_f64", "s3_f64", "score_v4_f64", "confirm_s0_f64", "confirm_s1_f64",
              "confirm_s2_f64", "confirm_s3_f64", "confirm_score_v4_f64", "verify_pass", "verify_max_abs_err",
              "near_zero", "columns_added", "base_plus_columns", "stage_s", "search_wall_s", "prepare_s",
              "propose_s", "sessions"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="v4 feature-set campaign (no arguments: status only)")
    ap.add_argument("--plan", action="store_true", help="write / check plan.json and print the campaign id")
    ap.add_argument("--run", action="store_true", help="run / resume the campaign")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--active", type=int, default=None)
    ap.add_argument("--gate", type=int, default=None)
    ap.add_argument("--prep", type=int, default=None)
    ap.add_argument("--minutes", type=float, default=None, help="stop starting new work after this many minutes")
    ap.add_argument("--oracles", default=None, help="comma list (default: all 24)")
    ap.add_argument("--procs", type=int, default=None, help="processes (each: --active Oracles on --workers threads)")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--deadline", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--reproduce", default=None, metavar="ORACLE")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    global QOS
    QOS = high_qos()
    cfg = gen3.config()
    if a.reproduce:
        print(json.dumps(Campaign(cfg).reproduce(a.reproduce, Path(a.out) if a.out else None), indent=1))
        return
    if a.plan:
        plan, root = write_plan(cfg)
        print(plan["campaign_id"], root)
        return
    if a.manifest:
        print(json.dumps(Campaign(cfg).write_manifest()["complete"]))
        return
    if a.child is not None:
        c = Campaign(cfg)
        c.run(workers=a.workers, active=a.active, gate=a.gate, prep=a.prep, child=a.child, deadline=a.deadline,
              oracles=a.oracles.split(",") if a.oracles else None)
        return
    if a.run:
        r = cfg["fit_v4"]["campaign"]["resources"]
        c = Campaign(cfg)
        procs = a.procs or r.get("processes", 1)
        if procs > 1:
            st = c.run_multi(procs, workers=a.workers or r["workers"], active=a.active or r["active_oracles"],
                             gate=a.gate or r["gate_open_configs"], prep=a.prep or r["parallel_prep"],
                             minutes=a.minutes, oracles=a.oracles.split(",") if a.oracles else None)
            print(json.dumps({k: st[k] for k in ("campaign_id", "oracles_complete", "stages_done", "stages_total",
                                                 "valid_evaluations", "budget_total")}, indent=1))
            return
        st = c.run(workers=a.workers or r["workers"], active=a.active or r["active_oracles"],
                   gate=a.gate or r["gate_open_configs"], prep=a.prep or r["parallel_prep"], minutes=a.minutes,
                   oracles=a.oracles.split(",") if a.oracles else None)
        print(json.dumps({k: st[k] for k in ("campaign_id", "oracles_complete", "stages_done", "stages_total",
                                             "valid_evaluations", "budget_total")}, indent=1))
        return
    plan, root = write_plan(cfg)
    sp = root / "status.json"
    print(f"campaign {plan['campaign_id']}: " + (sp.read_text()[:3000] if sp.exists() else "no status yet"))
    print("run / resume: PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4 --run")


if __name__ == "__main__":
    main()
