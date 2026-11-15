# v5 with the correction learned on forecasts of earlier minutes (prefix forecasts) vs the existing v5 and the
# 6144-row control. Instruction TRILEVELOPTTRADER_V5_PROGNOZY_Z_WCZESNIEJSZYCH_MINUT.md; contract
# docs/v5_prefix_forecast_contract.md; config configs/v5_prefix_forecast_v1.json. A trial of the metric mechanism
# only: no TPE, no selection, no Students, no new Oracle targets, no 216-teacher campaign.
#
#   (no switch)  Plan, Checks, Stage1, Gate, Stage2 (only if the gate opens), Costs, Summary; finished units skipped
#   -Plan        freeze the plan (config sha, code, realisation ids, seeds, no repeated feature paths, gate rule)
#   -Checks      reproduction of stored v5 records, leak check of the prefix forecasts, base CE on original targets
#   -Stage1      96 paired realisations on f0.25_h0
#   -Gate        the frozen rule on Ps of f0.25_h0 (gate.json)
#   -Stage2      96 paired realisations on funl_h0 (no-op unless gate.json is open)
#   -Costs       preparation / evaluation times on one fixed target
#   -Summary     tables in reports/v5_prefix_forecast
#   -Tests       tests of this scope + previous trial + performance policy guard
#   -Status      status (nothing computed)
# Logs: logs\v5_prefix_forecast_<step>.utf8.log; data: data\results\featgen\v5_prefix_forecast (git-ignored).
param([switch]$Plan, [switch]$Checks, [switch]$Stage1, [switch]$Gate, [switch]$Stage2, [switch]$Costs, [switch]$Summary,
      [switch]$Tests, [switch]$Status, [int]$BlasThreads = 4)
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
$mod = "trilevel_v1.featgen.v5pf_run"
function Invoke-Logged([string]$name, [string[]]$pyargs) {
    $log = "logs\v5_prefix_forecast_$name.utf8.log"
    $enc = New-Object System.Text.UTF8Encoding($false)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "step $name failed (exit $code), see $log" }
}
if ($Status) { & $py -m $mod --status; exit $LASTEXITCODE }
if ($Tests) {
    Invoke-Logged "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_v5_prefix_forecast.py",
                            "tests/test_feature_metric_choice.py", "tests/test_perf_policy.py")
    exit 0
}
$steps = @()
if ($Plan) { $steps += "plan" }
if ($Checks) { $steps += "checks" }
if ($Stage1) { $steps += "stage1" }
if ($Gate) { $steps += "gate" }
if ($Stage2) { $steps += "stage2" }
if ($Costs) { $steps += "costs" }
if ($Summary) { $steps += "summary" }
if ($steps.Count -eq 0) { $steps = @("plan", "checks", "stage1", "gate", "stage2", "costs", "summary") }
foreach ($s in $steps) { Invoke-Logged $s @("-m", $mod, "--$s") }
