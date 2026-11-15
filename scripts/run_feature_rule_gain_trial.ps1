# Trial of the rule-witness gain (rule_witness_gain_v1) on the frozen pool of 72 generator configurations.
# Instruction TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md; contract docs/feature_rule_gain_trial_contract.md;
# config configs/feature_rule_gain_trial_v1.json. A trial of a measuring tool: no TPE, no sequential selection,
# no Students, no 216-teacher campaign; the v5 driver and its artefacts are untouched.
#
#   (no switch)  Reference, Plan, Main, Controls, Repeat, Costs, Report (each step resumes / skips finished work;
#                a resume never changes draws or parameters)
#   -Reference   delivered prototype vs the port on the same synthetic arrays (required before the market steps)
#   -Plan        plan with identifiers of inputs / samples / controls (written before the first evaluation)
#   -Main        72 configurations x 2 teachers x 3 contexts = 432 evaluations (5 folds, true + 3 shifts)
#   -Controls    functions of BASE+, noise / block width, context members (reported separately)
#   -Repeat      18-configuration subset: sampling seeds 38 / 39 and the larger stored sample
#   -Costs       measured times + the main bank repeated with an interruption and compared with the bank
#   -Report      small tables (reports/rule_gain_trial)
#   -One         one evaluation from scratch: -One <teacher id> <ctx25|ctx75|ctx150> <configuration key>
#   -Tests       tests of this scope + the performance policy guard
#   -Status      status (nothing computed)
# Logs: logs\rule_gain_<step>.utf8.log; data: data\results\featgen\rule_gain_trial (git-ignored).
param([switch]$Reference, [switch]$Plan, [switch]$Main, [switch]$Controls, [switch]$Repeat, [switch]$Costs,
      [switch]$Report, [switch]$Tests, [switch]$Status, [string[]]$One = @(), [int]$BlasThreads = 4)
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
$mod = "trilevel_v1.featgen.run_rwg"
function Invoke-Logged([string]$name, [string[]]$pyargs) {
    $log = "logs\rule_gain_$name.utf8.log"
    $enc = New-Object System.Text.UTF8Encoding($false)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "step $name failed (exit $code), see $log" }
}
if ($Status) { & $py -m $mod --status; exit $LASTEXITCODE }
if ($One.Count -eq 3) { & $py -m $mod --one $One[0] $One[1] $One[2]; exit $LASTEXITCODE }
if ($Tests) {
    Invoke-Logged "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_feature_rule_gain_trial.py",
                            "tests/test_gap_repair_metric_comparison.py", "tests/test_perf_policy.py")
    exit 0
}
$steps = @()
if ($Reference) { $steps += "reference" }
if ($Plan) { $steps += "plan" }
if ($Main) { $steps += "main" }
if ($Controls) { $steps += "controls" }
if ($Repeat) { $steps += "repeat" }
if ($Costs) { $steps += "costs" }
if ($Report) { $steps += "report" }
if ($steps.Count -eq 0) { $steps = @("reference", "plan", "main", "controls", "repeat", "costs", "report") }
foreach ($s in $steps) { Invoke-Logged $s @("-m", $mod, "--$s") }
