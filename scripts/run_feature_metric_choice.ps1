# Choice of the metric for generators: rule_witness_gain_v1 (RWG) vs the tree metric v5 on the stored samples, with
# the frequency of helping / harming periods and the total balance.
# Instruction TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md; contract docs/feature_metric_choice_contract.md;
# config configs/feature_metric_choice_v1.json. A choice of the measuring tool only: no selection pilot, no TPE,
# no Students, no 216-teacher campaign; no acceptance gate is added to any driver.
#
#   (no switch)  Plan, Controls, Market, Costs, Report (finished units are skipped; a resume never changes draws)
#   -Plan        freeze the plan and check the known-answer construction numerically (before any method is run)
#   -Controls    known-answer scenarios: 24 realisations on BASE25 + the first 6 on the 149-column contexts
#   -Market      original targets on BASE25: 18 subset configurations + previous family winners + slow noise,
#                sampled minutes and all allowed validation minutes; agreement with the old RWG / v5 banks
#   -Costs       measured preparation / evaluation times of both methods
#   -DenseControls  supplement added after the sampled control results (not in the frozen plan): first 6
#                realisations on BASE25 with contributions on all allowed validation minutes
#   -Report      small tables + figure (reports/metric_choice, reports/feature_metric_choice_20261115_figs)
#   -Tests       tests of this scope, of the previous trial and the performance policy guard
#   -Status      status (nothing computed)
# Logs: logs\metric_choice_<step>.utf8.log; data: data\results\featgen\metric_choice (git-ignored).
param([switch]$Plan, [switch]$Controls, [switch]$Market, [switch]$Costs, [switch]$Report, [switch]$DenseControls, [switch]$Tests,
      [switch]$Status, [int]$BlasThreads = 4)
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
$mod = "trilevel_v1.featgen.run_mch"
function Invoke-Logged([string]$name, [string[]]$pyargs) {
    $log = "logs\metric_choice_$name.utf8.log"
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
    Invoke-Logged "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_feature_metric_choice.py",
                            "tests/test_feature_rule_gain_trial.py", "tests/test_gap_repair_metric_comparison.py",
                            "tests/test_perf_policy.py")
    exit 0
}
$steps = @()
if ($Plan) { $steps += "plan" }
if ($Controls) { $steps += "controls" }
if ($Market) { $steps += "market" }
if ($Costs) { $steps += "costs" }
if ($DenseControls) { $steps += "dense_controls" }
if ($Report) { $steps += "report" }
if ($steps.Count -eq 0) { $steps = @("plan", "controls", "market", "costs", "report") }
foreach ($s in $steps) { Invoke-Logged $s @("-m", $mod, "--$s") }
