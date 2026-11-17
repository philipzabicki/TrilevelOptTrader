"""Independent sampled resource monitor; survives coordinator restarts, no computation or proposals."""
from __future__ import annotations

import subprocess
import time

import psutil

from . import common as C


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ninefold", action="store_true")
    args = parser.parse_args()
    if args.ninefold:
        from .ninefold import config
        cfg = config()
    else:
        cfg = C.load_config()
    path = C.run_dir(cfg) / "resource_monitor.json"
    r = C.jread(path) or {"started_at": C.now(), "peak_worker_rss_gib": 0.0, "peak_device_used_mib": 0.0,
                         "min_host_available_gib": psutil.virtual_memory().available / 2**30, "samples": [],
                         "scope": "sum RSS of extopt processes in this repo; device VRAM includes desktop/other apps",
                         "sampling_seconds": 2, "gpu_sampling_seconds": 10,
                         "limitation": "monitor starts during the run; earlier peaks are not reconstructed"}
    last_save = last_gpu = 0.0
    last_gpu_value = None
    while True:
        total, pids = 0, []
        for p in psutil.process_iter(["pid", "name"]):
            if p.info["name"] not in ("python.exe", "python", "python3"):
                continue
            try:
                cmd = p.cmdline()
                if not any(x in cmd for x in ("trilevel_v1.extopt.run", "trilevel_v1.extopt.verify_model",
                                              "trilevel_v1.extopt.ninefold")):
                    continue
                if p.cwd().casefold() != str(C.ROOT).casefold():
                    continue
                total += p.memory_info().rss
                pids.append(p.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        rss = total / 2**30
        available = psutil.virtual_memory().available / 2**30
        r["peak_worker_rss_gib"] = max(r["peak_worker_rss_gib"], rss)
        r["min_host_available_gib"] = min(r["min_host_available_gib"], available)
        if time.monotonic() - last_gpu >= 10:
            last_gpu = time.monotonic()
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if out.returncode == 0:
                    last_gpu_value = float(out.stdout.splitlines()[0])
                    r["peak_device_used_mib"] = max(r["peak_device_used_mib"], last_gpu_value)
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
        s = C.jread(C.run_dir(cfg) / "status.json") or {}
        done = s.get("phase") in ("budget_complete", "interrupted")
        if time.monotonic() - last_save >= 30 or done:
            last_save = time.monotonic()
            sample = {"t": C.now(), "worker_rss_gib": rss, "host_available_gib": available,
                      "device_used_mib": last_gpu_value, "worker_processes": len(pids)}
            r["samples"].append(sample)
            r.update(updated_at=C.now(), last=sample, complete=done)
            C.jwrite(r, path)
        if done:
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
