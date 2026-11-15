# A small correction to the frozen BASE+ forecast (F0 + D_X) vs the unchanged v5, known-answer cases.
# Instruction TRILEVELOPTTRADER_TEST_ZAMROZONEJ_PROGNOZY_BASE.md; contract docs/v5_frozen_forecast_contract.md;
# config configs/v5_frozen_forecast_v1.json. A trial only: no Students, no new Oracle targets, no TPE, no
# 216-teacher campaign, the production v5 driver is not replaced.
#
#   (no switch)  Plan, Checks, Stage1, Verify, Transfer, Stage2 (only if the rule is met), Real, Costs, Summary;
#                finished units are skipped, F0 is read from the cache
#   -Plan        freeze the plan (config sha, code, realisation ids, seeds, no repeated feature paths, rule)
#   -Checks      reproduction of stored v5 records, frozen reference, validation-target swap, empty / constant block
#   -Stage1      192 paired realisations on f0.25_h0
#   -Verify      selected units recomputed from the cache and without cache, compared with the bank
#   -Transfer    the frozen rule on f0.25_h0 (transfer.json)
#   -Stage2      192 paired realisations on funl_h0 (no-op unless transfer.json is open)
#   -Real        one stored MA, ADX and RP block on the original target (function and cost)
#   -Costs       common preparation / evaluation times on one fixed target
#   -Summary     tables in reports/v5_frozen_forecast
#   -One R       one evaluation: realisation R of stage 1, printed and compared with the bank
#   -Tests       tests of this scope + previous trial + performance policy guard
#   -Status      status (nothing computed)
# Logs: logs\v5_frozen_forecast_<step>.utf8.log; data: data\results\featgen\v5_frozen_forecast (git-ignored).
param([switch]$Plan, [switch]$Checks, [switch]$Stage1, [switch]$Verify, [switch]$Transfer, [switch]$Stage2,
      [switch]$Real, [switch]$Costs, [switch]$Summary, [switch]$Tests, [switch]$Status, [int]$One = -1,
      [int]$BlasThreads = 4)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = "src"
$env:NUMBA_NUM_THREADS = "8"
$env:OMP_NUM_THREADS = "$BlasThreads"
$env:OPENBLAS_NUM_THREADS = "$BlasThreads"
$env:MKL_NUM_THREADS = "$BlasThreads"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$mod = "trilevel_v1.featgen.v5fz_run"
function Invoke-Logged([string]$name, [string[]]$pyargs) {
    $log = "logs\v5_frozen_forecast_$name.utf8.log"
    $enc = New-Object System.Text.UTF8Encoding($false)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "step $name failed (exit $code), see $log" }
}
if ($Status) { & $py -m $mod --status; exit $LASTEXITCODE }
if ($One -ge 0) { & $py -m $mod --one $One; exit $LASTEXITCODE }
if ($Tests) {
    Invoke-Logged "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_v5_frozen_forecast.py",
                            "tests/test_v5_prefix_forecast.py", "tests/test_feature_metric_choice.py",
                            "tests/test_perf_policy.py")
    exit 0
}
$steps = @()
if ($Plan) { $steps += "plan" }
if ($Checks) { $steps += "checks" }
if ($Stage1) { $steps += "stage1" }
if ($Verify) { $steps += "verify" }
if ($Transfer) { $steps += "transfer" }
if ($Stage2) { $steps += "stage2" }
if ($Real) { $steps += "real" }
if ($Costs) { $steps += "costs" }
if ($Summary) { $steps += "summary" }
if ($steps.Count -eq 0) { $steps = @("plan", "checks", "stage1", "verify", "transfer", "stage2", "real", "costs", "summary") }
foreach ($s in $steps) { Invoke-Logged $s @("-m", $mod, "--$s") }
