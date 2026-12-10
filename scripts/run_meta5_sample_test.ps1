# Selector-sample test (configs/meta5_sample_test_v1.json, user 2026-12-09): study settings, only the selector sample 4x,
# on the study top 3 one after another; Student on the 3 folds. -Plan prints the plan of each trial without running.
param([switch]$Plan)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"; $env:OMP_NUM_THREADS = "4"; $env:POLARS_MAX_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "1"
$cfg = "configs\meta5_sample_test_v1.json"
$c = Get-Content $cfg -Raw | ConvertFrom-Json
$env:TRILEVEL_META5_SELECTOR_THREADS = [string]$c.selector_threads
$env:TRILEVEL_META5_PARALLEL_TRIALS = "1"; $env:TRILEVEL_META5_SOLVER_THREADS = "14"
$py = Join-Path (Split-Path (Get-Location) -Parent) "TrilevelOptTrader\.venv\Scripts\python.exe"
$ErrorActionPreference = "Continue"   # Python stderr (tracebacks) must reach the log
foreach ($t in $c.trials) {
    $a = @('-m', 'trilevel_v1.extopt.leaderfit5', '--config', $cfg, '--trial', $t)
    if ($Plan) { $a += '--plan' } else { $a += '--run' }
    & $py @a
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
exit 0
