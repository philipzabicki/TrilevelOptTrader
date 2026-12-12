#!/usr/bin/env bash
# As run_meta5_sqn_seeds.sh, but a trial already excluded (a seed without an SQN value, user rule 2026-12-11)
# gets no further seed runs.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1
export TRILEVEL_META5_SELECTOR_THREADS=12 TRILEVEL_META5_PARALLEL_TRIALS=1 TRILEVEL_META5_SOLVER_THREADS=14
export TRILEVEL_META5_PNL_CFG=configs/meta5_pnl_v2.json
CFG=configs/meta5_sqn_seeds_v1.json
PY=../TrilevelOptTrader/.venv/Scripts/python.exe
PYRL=.venv-rl/Scripts/python.exe
excluded() {
  "$PYRL" -m trilevel_v1.extopt.meta5_pnl_measures --seeds > /dev/null 2>&1
  "$PYRL" -c "import json,sys; d=json.load(open('reports/meta5_pnl_v2/seeds.json')); sys.exit(0 if d['$1']['excluded'] else 1)"
}
for s in 38 39 40 41; do
  for t in t70 t09 t57 t20 t55; do
    if excluded "$t"; then echo "skip $t s$s: trial excluded"; continue; fi
    if [ ! -f "data/results/trilevel/meta5_sqn_seeds_v1/$t/s$s/result.json" ]; then
      "$PY" -m trilevel_v1.extopt.leaderfit5 --config "$CFG" --trial "$t" --seed "$s" --run || exit 1
    fi
    if [ ! -f "data/results/trilevel/meta5_pnl_v2/meta5_sqn_seeds_v1/$t/s$s/result.json" ]; then
      "$PYRL" -m trilevel_v1.extopt.meta5_pnl --trial "$t" --lf-config "$CFG" --seed "$s" || true
      [ -f "data/results/trilevel/meta5_pnl_v2/meta5_sqn_seeds_v1/$t/s$s/result.json" ] || { echo "PnL rescoring failed: $t s$s"; exit 1; }
    fi
  done
done
echo "ALL DONE"
