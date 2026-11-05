# Oracle action-value targets for every minute (docs/oracle_action_targets_contract.md).
# Generates only the targets (both periods, the whole frozen registry), the all-row checks and the report.
# Resumable: finished partitions and query chunks are read back. Results under data/results/oracle_targets/.
param([int]$Threads = 14)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
& $py -m pytest tests/test_oracle_targets.py -q
if ($LASTEXITCODE -ne 0) { throw "tests failed" }
& $py -u -m hlhist oracle-targets --stage run --threads $Threads
if ($LASTEXITCODE -ne 0) { throw "run failed" }
& $py -u -m hlhist oracle-targets --stage check --threads $Threads
& $py -u -m hlhist oracle-targets --stage report
