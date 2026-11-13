# Soft-target Student pilot: hard vs soft position target (protocol student_soft_target_pilot_v1,
# docs/student_soft_target_pilot_contract.md, configs/student_soft_target_pilot_v1.json). PyTorch/CUDA env .venv-nn.
# Approved scope only: f0.25_h0 and funl_h0 x 9 expanding folds = 18 soft fold models; no hard fit, no final refit,
# no holdout.
#   (no switch)  status (nothing is computed)
#   -Tests       tests of the pilot + the refit / expanding / market-only / target-engineering tests
#   -Plan        inputs, hard-baseline audit, label status, cost -> <run>/plan.json (CPU only, nothing trained)
#   -Labels      the 18 fold soft-label sets (joint v2 builder on each fold's own training reference; CPU)
#   -Fit         the 18 soft fold models (GPU, common 9-fold epoch calibration per Oracle; resumable)
#   -Evaluate    predictions of the selected common epoch (sha256 before execution), validation J, economics
#   -Report      machine table, tables markdown, figures (reads saved artefacts only)
#   -Run         -Labels -> -Fit -> -Evaluate -> -Report
# Logs: logs\student_soft_target_pilot_<mode>.utf8.log (UTF-8, unbuffered).
param([switch]$Tests, [switch]$Plan, [switch]$Labels, [switch]$Fit, [switch]$Evaluate, [switch]$Report, [switch]$Run,
      [int]$Threads = 16)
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
$mod = "trilevel_v1.students.market_only.soft_pilot"
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$code = 0
function Invoke-Logged([string]$log, [string[]]$pyargs) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $script:code = $LASTEXITCODE
}
if ($Tests) {
    Invoke-Logged "logs\student_soft_target_pilot_tests.utf8.log" @("-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests\test_student_soft_target_pilot.py", "tests\test_student_family_refit.py", "tests\test_student_expanding.py",
        "tests\test_student_market_only.py", "tests\test_target_engineering_joint.py",
        "tests\test_target_engineering_soft_position.py", "tests\test_perf_policy.py")
    if ($code -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Plan) { Invoke-Logged "logs\student_soft_target_pilot_plan.utf8.log" @("-m", $mod, "--plan") }
if ($Labels) { Invoke-Logged "logs\student_soft_target_pilot_labels.utf8.log" @("-m", $mod, "--labels") }
if ($Fit) { Invoke-Logged "logs\student_soft_target_pilot_run.utf8.log" @("-m", $mod, "--fit") }
if ($Evaluate) { Invoke-Logged "logs\student_soft_target_pilot_run.utf8.log" @("-m", $mod, "--evaluate") }
if ($Report) { Invoke-Logged "logs\student_soft_target_pilot_report.utf8.log" @("-m", $mod, "--report") }
if ($Run) { Invoke-Logged "logs\student_soft_target_pilot_run.utf8.log" @("-m", $mod, "--run") }
if (-not ($Tests -or $Plan -or $Labels -or $Fit -or $Evaluate -or $Report -or $Run)) { & $py -m $mod; $code = $LASTEXITCODE }
$ErrorActionPreference = $prev
exit $code
