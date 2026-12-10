# Stage 2: signal-network search on t77 features (configs/netsearch5_v1.json)
#   -Plan | -Status | -Prepare | -Parity | (none = run up to the granted budget) [-TotalEvaluations N]
param([switch]$Plan, [switch]$Status, [switch]$Prepare, [switch]$Parity, [int]$TotalEvaluations = 0)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"; $env:OMP_NUM_THREADS = "4"; $env:POLARS_MAX_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "1"
$main = Join-Path (Split-Path (Get-Location) -Parent) "TrilevelOptTrader"
$coord = Join-Path $main ".venv\Scripts\python.exe"      # Optuna (coordinator, replay of side metrics)
$gpu = Join-Path $main ".venv-nn\Scripts\python.exe"     # PyTorch (inputs, parity, trial workers)
$a = @('-m', 'trilevel_v1.extopt.netsearch5')
$py = $coord
if ($Plan) { $a += '--plan' }
elseif ($Status) { $a += '--status' }
elseif ($Prepare) { $a += '--prepare'; $py = $gpu }
elseif ($Parity) { $a += '--parity'; $py = $gpu }
else { $a += '--run'; if ($TotalEvaluations -gt 0) { $a += @('--total-evaluations', "$TotalEvaluations") } }
$ErrorActionPreference = "Continue"   # Python stderr (tracebacks) must reach the log
& $py @a
exit $LASTEXITCODE
