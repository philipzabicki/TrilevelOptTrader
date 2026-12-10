"""Selection-throughput benchmark (outside the study): one v5 selection of a trial with the CURRENT plan settings
(1 pass x 1024) in a separate run root, with a given number of selector threads. Prints wall time, CPU time and the
sequence decisions (to check that the thread count does not change the result)."""
import json, shutil, sys, time
from pathlib import Path
import psutil
from trilevel_v1.extopt import meta5 as M, market5, common as C
variant, workers, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = M.config()
src = M.directory(cfg)
led = json.load(open(src / "trials.json")); tr = next(t for t in led["trials"] if t["name"] == name)
cfg["run"] = {"root": f"data/results/trilevel/bench_meta5_threads/{variant}", "run_label": "trilevel_meta_v5",
              "shared_subdir": "trilevel_meta_v5"}
cfg["execution"]["feature_workers_per_process"] = workers
dst = M.directory(cfg); tid = tr["teacher_id"]
if not (dst / "references").exists():
    shutil.copytree(src / "references", dst / "references")
lab = dst / "teachers" / tid / "fold0" / "labels"
if not lab.exists():
    shutil.copytree(src / "teachers" / tid / "fold0" / "labels", lab)
grid, data, gc = market5.Grid(), M.ExtDev5(cfg), M.generator_config(cfg)
proc = psutil.Process(); c0 = sum(proc.cpu_times()[:2]); t0 = time.perf_counter()
sel, _ = M.build_inputs(cfg, grid, data, tr, M.calendar(cfg), gc)
wall = time.perf_counter() - t0; cpu = sum(proc.cpu_times()[:2]) - c0
seq = json.load(open(dst / "teachers" / tid / "fold0" / "features" / "sequence.json"))
dec = [(s["generator"], s["decision"], s.get("best_score"), s.get("study_wall_s")) for s in seq["steps"]]
out = {"variant": variant, "workers": workers, "trial": name, "wall_s": wall, "cpu_s": cpu, "cores": cpu / wall,
       "peak_rss_gb": proc.memory_info().peak_wset / 1e9 if hasattr(proc.memory_info(), "peak_wset") else None,
       "steps": dec, "columns": len(sel["columns"]) if "columns" in sel else None}
json.dump(out, open(dst / f"bench_{name}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "steps"}), flush=True)
for d in dec: print("  ", d, flush=True)
