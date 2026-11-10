"""Paths, config, version keys and the persistent budget clock of the Students v2 MTM pilot
(docs/simple_students_v2_contract.md)."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from hlhist.io import atomic_write_json

from . import common as C

CONFIG = C.ROOT / "configs" / "simple_students_v2_pilot.json"
TERMINAL = "mtm_v2"
# modules whose code determines the numbers of each stage (a change = a different key; never mixed)
MOD_SHARED = ("replay.py", "oracle_budget.py", "oracle_solver.py", "market.py", "sizing.py", "costs.py", "sim.py",
              "config.py", "oracle_action_targets.py", "students/common.py", "students/models.py",
              "students/policy.py", "students/pipeline.py", "students/v2common.py", "featgen/gen3.py",
              "featgen/indicators.py", "featgen/profiles.py", "featgen/ma.py", "featgen/registry.py",
              "featgen/state.py", "featgen/data.py")
MOD_A = MOD_SHARED + ("students/revalue.py",)
MOD_TEACHER = ("replay.py", "oracle_budget.py", "oracle_solver.py", "market.py", "sizing.py", "costs.py", "sim.py",
               "config.py", "oracle_action_targets.py", "oracle_relaxed.py", "oracle_bnb.py", "students/teacher.py")
MOD_PILOT = MOD_SHARED + MOD_TEACHER + ("students/soft.py", "students/pilot.py")


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def code_hash(mods) -> str:
    h = hashlib.sha1()
    base = C.STUDENTS_DIR.parent
    for m in mods:
        h.update(m.encode())
        h.update((base / m).read_bytes().replace(b"\r\n", b"\n"))
    from hlhist.fees import SCHEDULE_PATH
    h.update(SCHEDULE_PATH.read_bytes())
    return h.hexdigest()[:16]


def run_id(cfg: dict) -> str:
    """The run directory: config + the v1 run it revalues / continues (code keys are per stage, inside)."""
    key = {"config": C.sha(CONFIG), "v1_run": cfg["inputs"]["v1_run"]}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def run_dir(cfg: dict) -> Path:
    d = C.ROOT / cfg["run"]["root"] / run_id(cfg)
    d.mkdir(parents=True, exist_ok=True)
    return d


def v1_dir(cfg: dict) -> Path:
    return C.ROOT / cfg["inputs"]["v1_run"]


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')}] {msg}", flush=True)


class Clock:
    """Persistent cumulative wall clock of a budgeted stage (never reset by a resume): spent seconds are written
    to `path` while running; `remaining()` is limit - spent."""

    def __init__(self, path: Path, limit_s: float, ram_gb: float, scope: str):
        self.path = Path(path)
        self.limit = float(limit_s)
        self.ram_gb = float(ram_gb)
        self.scope = scope
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {
            "limit_seconds": self.limit, "ram_gb_limit": self.ram_gb, "spent_seconds": 0.0, "sessions": [],
            "peak_tree_rss_gb": 0.0, "scope": scope, "status": "NOT_STARTED"}
        if self.d["limit_seconds"] != self.limit or self.d["ram_gb_limit"] != self.ram_gb:
            raise RuntimeError("budget limits differ from the stored clock (a limit is never reopened)")
        self._t0 = None
        self._base = self.d["spent_seconds"]

    @property
    def spent(self) -> float:
        return self._base + (time.monotonic() - self._t0 if self._t0 is not None else 0.0)

    def remaining(self) -> float:
        return self.limit - self.spent

    def start(self):
        self._t0 = time.monotonic()
        self.d["sessions"].append({"start": now(), "spent_before": self._base})
        self.save()

    def save(self, **kw):
        self.d.update(kw)
        self.d["spent_seconds"] = self.spent
        if self.d["sessions"]:
            self.d["sessions"][-1]["last"] = now()
        atomic_write_json(self.d, self.path)

    def stop(self, status: str, **kw):
        self.save(status=status, **kw)
        self._base = self.d["spent_seconds"]
        self._t0 = None


def tree_rss_gb(proc) -> float:
    """Sum of the resident memory of a process and all its children (GB = 1e9 bytes)."""
    import psutil
    try:
        ps = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return 0.0
    tot = 0
    for p in ps:
        try:
            tot += p.memory_info().rss
        except psutil.Error:
            pass
    return tot / 1e9


def run_budgeted(cmd, env, cwd, clk: "Clock", logf, poll_s: float = 2.0, report_s: float = 60.0, label: str = ""):
    """Run `cmd` as a child process under the cumulative clock and the process-tree RAM limit of `clk`; the tree is
    killed when either is exceeded (checked every poll_s while the child runs, not after it). Returns
    (reason or None, returncode, peak tree RSS GB). The caller records the status."""
    import subprocess
    import psutil
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    pp = psutil.Process(proc.pid)
    peak = float(clk.d.get("peak_tree_rss_gb", 0.0))
    reason, last = None, time.monotonic()
    while proc.poll() is None:
        time.sleep(poll_s)
        rss = tree_rss_gb(pp)
        peak = max(peak, rss)
        if clk.remaining() <= 0:
            reason = "wall_clock"
        elif rss > clk.ram_gb:
            reason = "ram"
        if reason:
            log(f"{label} budget limit reached ({reason}): terminating the worker tree")
            try:
                for c in pp.children(recursive=True):
                    c.kill()
                pp.kill()
            except psutil.Error:
                pass
            proc.wait()
            break
        if time.monotonic() - last >= report_s:
            last = time.monotonic()
            clk.save(peak_tree_rss_gb=peak, status="RUNNING")
            log(f"{label}: spent {clk.spent:.0f}s / {clk.limit:.0f}s, tree RSS {rss:.1f} GB (peak {peak:.1f})")
    return reason, proc.returncode, peak
