#!/usr/bin/env bash
# After the SQN seed check (user 2026-12-11): leader = highest mean SQN over seeds 37-41 among trials without an
# inadmissible seed -> richer feature fit (meta5_leader_fit_sqn_v1) -> stage 2 network search with SQN
# (netsearch5_sqn_v1: prepare, parity, run 200 trials).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1
export TRILEVEL_META5_SELECTOR_THREADS=12 TRILEVEL_META5_PARALLEL_TRIALS=1 TRILEVEL_META5_SOLVER_THREADS=14
export TRILEVEL_META5_PNL_CFG=configs/meta5_pnl_v2.json
PY=../TrilevelOptTrader/.venv/Scripts/python.exe
PYRL=.venv-rl/Scripts/python.exe
# keep the machine awake while the chain runs
"$PYRL" -c "import ctypes,time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000|0x00000001)
while True: time.sleep(60)" &
KA=$!
trap 'kill $KA 2>/dev/null' EXIT
until grep -q "ALL DONE" data/results/trilevel/meta5_sqn_seeds_v1/run.log; do
  grep -q "PnL rescoring failed\|Traceback" <(tail -n 5 data/results/trilevel/meta5_sqn_seeds_v1/run.log) && { echo "seed check failed"; exit 1; }
  sleep 60
done
"$PYRL" -m trilevel_v1.extopt.meta5_pnl_measures --seeds || exit 1
L=$("$PYRL" - <<'PY'
import json
d = json.load(open("reports/meta5_pnl_v2/seeds.json"))
ok = {t: v for t, v in d.items() if not v["excluded"] and v["n"] == 5}
best = max(ok, key=lambda t: ok[t]["mean_admissible"])
c = json.load(open("configs/netsearch5_sqn_v1.json", encoding="utf-8"))
c["source"]["trial"] = best
c["source"]["leader_by_seeds"] = {t: v["mean_admissible"] for t, v in ok.items()}
json.dump(c, open("configs/netsearch5_sqn_v1.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(best)
PY
) || exit 1
echo "SQN seed leader: $L"
"$PY" -m trilevel_v1.extopt.leaderfit5 --config configs/meta5_leader_fit_sqn_v1.json --trial "$L" --run || exit 1
echo "leader fit done"
"$PYRL" -m trilevel_v1.extopt.netsearch5_sqn --prepare || exit 1
"$PYRL" -m trilevel_v1.extopt.netsearch5_sqn --parity || exit 1
"$PYRL" -c "import json,sys; sys.exit(0 if json.load(open('data/results/trilevel/netsearch5_sqn_v1/parity/parity.json'))['identical'] else 1)" || { echo "parity failed"; exit 1; }
echo "parity identical; stage 2 starts"
"$PYRL" -m trilevel_v1.extopt.netsearch5_sqn --run || exit 1
echo "STAGE 2 DONE"
