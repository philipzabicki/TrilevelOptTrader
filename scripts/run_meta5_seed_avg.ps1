# Seed averaging of the study top 5 (configs/meta5_seed_avg_v1.json, user 2026-12-09): study settings, selector sample 2x,
# every seed of an evaluation replaced by the run's seed; seeds outer, trials inner (a partial run already covers all 5
# trials evenly). Finished runs are skipped. -Plan prints the plan of every run without running.
param([switch]$Plan)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"; $env:OMP_NUM_THREADS = "4"; $env:POLARS_MAX_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "1"
$cfg = "configs\meta5_seed_avg_v1.json"
$c = Get-Content $cfg -Raw | ConvertFrom-Json
$env:TRILEVEL_META5_SELECTOR_THREADS = [string]$c.selector_threads
$env:TRILEVEL_META5_PARALLEL_TRIALS = "1"; $env:TRILEVEL_META5_SOLVER_THREADS = "14"
$py = Join-Path (Split-Path (Get-Location) -Parent) "TrilevelOptTrader\.venv\Scripts\python.exe"
$ErrorActionPreference = "Continue"   # Python stderr (tracebacks) must reach the log
foreach ($s in $c.seeds) {
    foreach ($t in $c.trials) {
        $res = "data\results\trilevel\$($c.protocol_version)\$t\s$s\result.json"
        if (-not $Plan -and (Test-Path $res)) { continue }
        $a = @('-m', 'trilevel_v1.extopt.leaderfit5', '--config', $cfg, '--trial', $t, '--seed', [string]$s)
        if ($Plan) { $a += '--plan' } else { $a += '--run' }
        & $py @a
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
exit 0
