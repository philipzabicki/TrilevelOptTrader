# External optimiser of the Oracle (teacher) parameters f, h_min, tau, W (protocol oracle_external_opt_v1,
# docs/oracle_external_opt_contract.md, configs/oracle_external_opt_v1.json; instruction
# TRILEVELOPTTRADER_ZEWNETRZNA_OPTYMALIZACJA_ORACLE.md). The coordinator runs in .venv (Optuna, v5 selection); it
# starts the Student / replay workers in .venv-nn (PyTorch / CUDA). Development range only (< 2026-08-01).
#   (no switch)     status (nothing is computed)
#   -Tests          tests of this scope + the performance policy guard
#   -Plan           freeze the plan before any result (config sha, calendar, the eight start proposals)
#   -Checks         checks without a market result (start plan, ids outside the 216 archive, TPE phase and
#                   continuation cycle on a cheap controlled objective)
#   -FirstFold      trial 0, fold 0 through every stage, each measured separately (part of the final result)
#   -Run            execute / resume until the authorised budget is told; the next proposal is stored as PENDING
#   -Continue N     authorise N more full evaluations (the pending proposal is taken first) and run
#   -Fold T,K       re-derive both accounts of trial number T, fold K from the saved artefacts
#   -CheckWinner    Pareto selection + recomputation of the nine fold accounts of the selected trial
#   -Report         tables, figures and the report (reads saved artefacts only)
# Logs: logs\oracle_external_opt_<mode>.utf8.log, workers: logs\extopt\<run>_<stage>_<trial>_f<fold>.utf8.log;
# data: data\results\extopt (git-ignored). Resources: <run>\execution.json overrides the config block `execution`.
param([switch]$Tests, [switch]$Plan, [switch]$Checks, [switch]$FirstFold, [switch]$Run, [int]$Continue = 0,
      [int[]]$Fold, [switch]$CheckWinner, [switch]$Report)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$mod = "trilevel_v1.extopt.run"
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$code = 0
function Invoke-Logged([string]$name, [string[]]$pyargs) {
    $log = "logs\oracle_external_opt_$name.utf8.log"
    $enc = New-Object System.Text.UTF8Encoding($false)
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $script:code = $LASTEXITCODE
    if ($script:code -ne 0) { throw "$name failed (exit $script:code); see $log" }
}
if ($Tests) {
    Invoke-Logged "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests\test_oracle_external_opt.py",
        "tests\test_perf_policy.py")
    if ($code -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Plan) { Invoke-Logged "plan" @("-m", $mod, "--plan") }
if ($Checks) { Invoke-Logged "checks" @("-m", $mod, "--checks") }
if ($FirstFold) { Invoke-Logged "run" @("-m", $mod, "--first-fold") }
if ($Run) { Invoke-Logged "run" @("-m", $mod, "--run") }
if ($Continue -gt 0) { Invoke-Logged "run" @("-m", $mod, "--continue", "$Continue") }
if ($Fold) { Invoke-Logged "fold" @("-m", $mod, "--fold", "$($Fold[0])", "$($Fold[1])") }
if ($CheckWinner) { Invoke-Logged "winner" @("-m", $mod, "--check-winner") }
if ($Report) { Invoke-Logged "report" @("-m", $mod, "--report") }
if (-not ($Tests -or $Plan -or $Checks -or $FirstFold -or $Run -or $Continue -gt 0 -or $Fold -or $CheckWinner -or $Report)) {
    & $py -m $mod; $code = $LASTEXITCODE
}
$ErrorActionPreference = $prev
exit $code
