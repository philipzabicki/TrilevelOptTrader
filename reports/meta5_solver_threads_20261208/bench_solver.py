"""Exact Oracle path of t29 (K 4824, h_min 75) on the meta5 grid with a given number of solver threads; writes into
a separate directory; prints timings and the trade-file hash (to compare thread counts)."""
import hashlib, json, sys, time
from pathlib import Path
import numba
from trilevel_v1.extopt import market5, teacher as XT
from trilevel_v1.students import teacher as T
threads, out = int(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
print("numba threads available", numba.config.NUMBA_NUM_THREADS, flush=True)
grid = market5.Grid()
key = XT.ref_key(grid)
t0 = time.perf_counter()
r = T.reference("eval", XT.ref_tag(4824, 75), grid.g, grid.hz, 4824, 75, out, threads, key)
wall = time.perf_counter() - t0
h = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(out.glob("ref_eval_*.parquet"))}
st = r.get("solver_stats", {})
print(json.dumps({"threads": threads, "wall_s": wall, "n_trades": r["n_trades"], "status": r["status"],
                  "forward_s": st.get("forward_seconds"), "reconstruct_s": st.get("reconstruct_seconds"),
                  "files": h}), flush=True)
