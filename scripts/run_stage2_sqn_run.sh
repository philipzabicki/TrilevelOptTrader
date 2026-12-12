#!/usr/bin/env bash
# Stage 2 SQN network search run (the chain stopped after a parity process crashed in interpreter teardown
# with parity.json already identical); keeps the machine awake.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 TRILEVEL_META5_PNL_CFG=configs/meta5_pnl_v2.json
PYRL=.venv-rl/Scripts/python.exe
"$PYRL" -c "import json,sys; sys.exit(0 if json.load(open('data/results/trilevel/netsearch5_sqn_v1/parity/parity.json'))['identical'] else 1)" || { echo "parity failed"; exit 1; }
"$PYRL" -m trilevel_v1.extopt.netsearch5_sqn --run
echo "STAGE 2 EXIT $?"
