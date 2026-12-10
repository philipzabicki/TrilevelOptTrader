# Richer feature fit on the meta-study leader (configs/meta5_leader_fit_v1.json): -Plan | (none = run) [-Trial tNN] [-Config path]
param([switch]$Plan, [string]$Trial, [string]$Config)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"; $env:OMP_NUM_THREADS = "4"; $env:POLARS_MAX_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "1"
# one selection alone on the machine: 20 selector threads (measured 2026-12-08: 266 s vs 282 s with 12, same decisions)
$env:TRILEVEL_META5_SELECTOR_THREADS = "20"; $env:TRILEVEL_META5_PARALLEL_TRIALS = "1"; $env:TRILEVEL_META5_SOLVER_THREADS = "14"
$py = Join-Path (Split-Path (Get-Location) -Parent) "TrilevelOptTrader\.venv\Scripts\python.exe"
$a = @('-m', 'trilevel_v1.extopt.leaderfit5')
if ($Config) { $a += @('--config', $Config) }
if ($Plan) { $a += '--plan' } else { $a += '--run' }
if ($Trial) { $a += @('--trial', $Trial) }
$ErrorActionPreference = "Continue"   # Python stderr (tracebacks) must reach the log
& $py @a
exit $LASTEXITCODE
