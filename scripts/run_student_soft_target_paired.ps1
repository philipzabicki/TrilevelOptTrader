# Hard reconstruction + paired hard vs soft comparison (protocol student_soft_target_paired_v2,
# docs/student_soft_target_pilot_contract.md §10-§16, configs/student_soft_target_paired_v2.json). Env .venv-nn.
# Approved scope only: 18 hard fold models (f0.25_h0 x 9 to epoch 2, funl_h0 x 9 to epoch 3 = 45 fold epochs, LR
# horizon 15), 0 soft fits, no final refit, no holdout, no solver / Q tables.
#   (no switch)    status (nothing is computed)
#   -Tests         tests of the paired comparison + pilot / refit / expanding / market-only / target-engineering tests
#   -Plan          frozen plan + analysis spec (expected old records, hashes; CPU, nothing trained)
#   -ReconstructHard  the 18 hard fold models from scratch (GPU, resumable) + reconstruction audit
#   -Predict       predictions of every needed (arm, epoch), sha256 before execution, execution, frozen manifest
#   -QVal          evaluation-only q_val of the 18 validation blocks (after the predictions are frozen; CPU)
#   -Compare       paired diagnostics A / B (saved artefacts only)
#   -Report        tables, figures, report (saved artefacts only; never trains or predicts)
# Logs: logs\student_soft_target_paired_<mode>.utf8.log (UTF-8, unbuffered).
param([switch]$Tests, [switch]$Plan, [switch]$ReconstructHard, [switch]$Predict, [switch]$QVal, [switch]$Compare,
      [switch]$Report, [int]$Threads = 16)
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
$mod = "trilevel_v1.students.market_only.soft_paired"
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$code = 0
function Invoke-Logged([string]$log, [string[]]$pyargs) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $script:code = $LASTEXITCODE
}
if ($Tests) {
    Invoke-Logged "logs\student_soft_target_paired_tests.utf8.log" @("-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests\test_student_soft_target_paired.py", "tests\test_student_soft_target_pilot.py",
        "tests\test_student_family_refit.py", "tests\test_student_expanding.py", "tests\test_student_market_only.py",
        "tests\test_target_engineering_joint.py", "tests\test_target_engineering_soft_position.py",
        "tests\test_perf_policy.py")
    if ($code -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Plan) { Invoke-Logged "logs\student_soft_target_paired_plan.utf8.log" @("-m", $mod, "--plan") }
if ($ReconstructHard) { Invoke-Logged "logs\student_soft_target_paired_reconstruct.utf8.log" @("-m", $mod, "--reconstruct") }
if ($Predict) { Invoke-Logged "logs\student_soft_target_paired_predict.utf8.log" @("-m", $mod, "--predict") }
if ($QVal) { Invoke-Logged "logs\student_soft_target_paired_qval.utf8.log" @("-m", $mod, "--qval") }
if ($Compare) { Invoke-Logged "logs\student_soft_target_paired_compare.utf8.log" @("-m", $mod, "--compare") }
if ($Report) { Invoke-Logged "logs\student_soft_target_paired_report.utf8.log" @("-m", $mod, "--report") }
if (-not ($Tests -or $Plan -or $ReconstructHard -or $Predict -or $QVal -or $Compare -or $Report)) { & $py -m $mod; $code = $LASTEXITCODE }
$ErrorActionPreference = $prev
exit $code
