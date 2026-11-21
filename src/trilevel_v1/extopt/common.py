"""Shared paths, config, calendar and small helpers of the external optimiser (no Optuna, no torch)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = Path(os.environ.get("TRILEVEL_EXTOPT_CONFIG", ROOT / "configs" / "oracle_external_opt_v1_1.json"))
HERE = Path(__file__).resolve().parent
NS_MIN = 60_000_000_000
CODE_FILES = ("space.py", "common.py", "market.py", "teacher.py", "features.py", "student.py", "run.py")
STAGES = ("refs", "labels", "features", "student")


def load_config(path: Path | None = None) -> dict:
    """The frozen config; its `execution` block (resources only) may be overridden by <run>/execution.json, which is
    recorded with every session and never enters a key, a proposal or a result."""
    cfg = json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))
    ov = ROOT / cfg["run"]["root"] / cfg["run"]["run_label"] / "execution.json"
    if ov.exists():
        o = json.loads(ov.read_text(encoding="utf-8"))
        bad = set(o) - (set(cfg["execution"]) | {"student_cpu_threads"})
        if bad:
            raise ValueError(f"execution.json: unknown resource settings {sorted(bad)}")
        cfg["execution"] = dict(cfg["execution"], **o)
    return cfg


def run_dir(cfg: dict) -> Path:
    d = ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def shared_dir(cfg: dict, name: str) -> Path:
    """Artefacts shared by the trials of every run under the root (exact references, generated columns)."""
    run = cfg["run"]
    d = ROOT / run["root"] / run.get("shared_subdir", "") / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def trial_dir(cfg: dict, tid: str) -> Path:
    return run_dir(cfg) / "teachers" / tid


def fold_dir(cfg: dict, tid: str, k: int) -> Path:
    return trial_dir(cfg, tid) / f"fold{int(k)}"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')}] {msg}", flush=True)


def jread(p: Path):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def jwrite(obj, p: Path) -> None:
    from hlhist.io import atomic_write_json
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(obj, Path(p))


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def rel(p: Path) -> str:
    p = Path(p)
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def code_hash() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode())
        h.update((HERE / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def git() -> dict:
    def g(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"head": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_tracked": [l for l in g("status", "--porcelain", "--untracked-files=no").splitlines() if l]}


@contextmanager
def file_lock(path, wait=False):
    """OS lock released on process death. Workers wait for an orphaned predecessor to finish."""
    import time
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        f.seek(0, 2)
        if f.tell() == 0:
            f.write(b" ")
            f.flush()
        f.seek(0)
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if not wait:
                    raise RuntimeError("another coordinator holds this run; use status instead") from e
                time.sleep(2)
                f.seek(0)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def coordinator_lock(cfg):
    return file_lock(run_dir(cfg) / "coordinator.lock")


def exit_worker(rc=0):
    """Exit after durable outputs, before Windows/CUDA object destruction; OS releases worker locks."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.TerminateProcess.restype = wintypes.BOOL
        if not k.TerminateProcess(k.GetCurrentProcess(), int(rc)):
            raise ctypes.WinError(ctypes.get_last_error())
    os._exit(rc)


def expanding_config(cfg: dict) -> dict:
    return json.loads((ROOT / cfg["calendar"]["expanding_config"]).read_text(encoding="utf-8"))


def folds(cfg: dict) -> list[dict]:
    """The nine existing Student folds (boundaries from the existing generator; nothing read from data)."""
    from ..students.market_only import expanding as EX
    fo = EX.folds_of(expanding_config(cfg))
    if len(fo) != int(cfg["calendar"]["n_folds"]):
        raise RuntimeError(f"{len(fo)} folds from the rule != {cfg['calendar']['n_folds']}")
    if fo[-1]["valid_utc"][1] != cfg["calendar"]["development_end"]:
        raise RuntimeError("the last validation does not end at the development end")
    return fo


def high_qos() -> None:
    try:
        from ..featgen.campaign4 import high_qos as hq
        hq()
    except Exception:
        pass


class Peak:
    """Peak RSS of this process (GiB), sampled in a daemon thread."""

    def __init__(self, every: float = 0.5):
        import threading
        import time

        import psutil
        self.p = psutil.Process()
        self.peak = self.p.memory_info().rss
        self._stop = False

        def loop():
            while not self._stop:
                self.peak = max(self.peak, self.p.memory_info().rss)
                time.sleep(every)
        threading.Thread(target=loop, daemon=True).start()

    def gib(self) -> float:
        self.peak = max(self.peak, self.p.memory_info().rss)
        return self.peak / 2 ** 30
