# Students per Oracle: epoch calibration (common 9-fold stopping), refit on the whole development, holdout
# evaluation (protocol student_family_refit_v1, docs/student_family_refit_contract.md,
# configs/student_family_refit_v1.json). PyTorch/CUDA env .venv-nn.
#   (no switch)  status (nothing is computed)
#   -Tests       tests of the refit + the expanding / market-only separation tests
#   -Plan        registry, own feature sets, reference cache / reuse, calibration reuse, cost estimate
#                -> reports/students_per_oracle_refit_plan_20261112.md (nothing is trained)
#   -Fit         PHASE A only (development): missing references on the CPU -> calibration -> final fits -> frozen
#                manifest; resumable (fold checkpoints, common stopping state)
#   -Evaluate    PHASE B only: refused until phase A is frozen; holdout references, saved predictions, J, PnL
#   -Run         the approved chain: -Fit then -Evaluate
# Logs: logs\student_family_refit_<mode>.utf8.log (UTF-8, unbuffered).
param([switch]$Tests, [switch]$Plan, [switch]$Fit, [switch]$Evaluate, [switch]$Run, [int]$Threads = 16)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = "src"
$env:NUMBA_NUM_THREADS = "$Threads"
$env:OMP_NUM_THREADS = "$Threads"
$env:POLARS_MAX_THREADS = "$Threads"
$py = ".venv-nn\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$mod = "trilevel_v1.students.market_only.family_refit"
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$code = 0
function Invoke-Logged([string]$log, [string[]]$pyargs) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $script:code = $LASTEXITCODE
}
if ($Tests) {
    Invoke-Logged "logs\student_family_refit_tests.utf8.log" @("-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests\test_student_family_refit.py", "tests\test_student_expanding.py", "tests\test_student_market_only.py")
    if ($code -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Plan) { Invoke-Logged "logs\student_family_refit_plan.utf8.log" @("-m", $mod, "--plan") }
elseif ($Fit) { Invoke-Logged "logs\student_family_refit_run.utf8.log" @("-m", $mod, "--fit", "--threads", "$Threads") }
elseif ($Evaluate) { Invoke-Logged "logs\student_family_refit_run.utf8.log" @("-m", $mod, "--evaluate", "--threads", "$Threads") }
elseif ($Run) { Invoke-Logged "logs\student_family_refit_run.utf8.log" @("-m", $mod, "--run", "--threads", "$Threads") }
elseif (-not $Tests) { & $py -m $mod; $code = $LASTEXITCODE }
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "student_family_refit failed (exit $code)" }
