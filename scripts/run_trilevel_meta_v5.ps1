# Meta-study trilevel_meta_v5 (configs/pipeline_redesign_v1.json): -Plan | -Status | -Start | -TotalEvaluations N | (none = resume)
# -Until 'ISO time with zone' (with -Start / -TotalEvaluations / resume): no trial starts after it, the running one finishes
[CmdletBinding(DefaultParameterSetName="Run")]
param(
    [Parameter(ParameterSetName="Plan")][switch]$Plan,
    [Parameter(ParameterSetName="Status")][switch]$Status,
    [Parameter(ParameterSetName="Start")][switch]$Start,
    [Parameter(ParameterSetName="Total")][int]$TotalEvaluations,
    [Parameter(ParameterSetName="Start")][Parameter(ParameterSetName="Total")][Parameter(ParameterSetName="Run")][string]$Until
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"; $env:OMP_NUM_THREADS = "4"; $env:POLARS_MAX_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "1"
# resources (not in the plan, results unchanged; measured 2026-12-08: 5 selections at once x 12 threads = 35 selections/h vs 12.8/h alone)
$env:TRILEVEL_META5_PARALLEL_TRIALS = "5"; $env:TRILEVEL_META5_SELECTOR_THREADS = "12"
# exact Oracle path in a child process with its own 14-thread Numba pool (measured 2026-12-08: 1.78x, files bit-identical)
$env:TRILEVEL_META5_SOLVER_THREADS = "14"
$py = Join-Path (Split-Path (Get-Location) -Parent) "TrilevelOptTrader\.venv\Scripts\python.exe"
$a = @('-m', 'trilevel_v1.extopt.meta5')
if ($Plan) { $a += '--plan' } elseif ($Status) { $a += '--status' } elseif ($Start) { $a += '--start' }
elseif ($TotalEvaluations) { $a += @('--total-evaluations', [string]$TotalEvaluations) } else { $a += '--run' }
if ($Until) { $a += @('--until', $Until) }
$ErrorActionPreference = "Continue"   # Python stderr (tracebacks) must reach the log, not stop this script
& $py @a
exit $LASTEXITCODE
