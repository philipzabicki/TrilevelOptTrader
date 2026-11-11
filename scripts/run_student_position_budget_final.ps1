# Last M1 test: M1_POSITION vs the identical model + one column ctx_budget_rate
# (docs/student_position_budget_final_contract.md, configs/student_position_budget_final_20261111.json).
#   (no switch)  print the status (nothing is computed)
#   -Tests       run the targeted tests first
#   -Run         compute the missing parts; complete parts (source checks, replays, the two fitted models) are skipped,
#                models are never refitted. No time limits (user decision); a real error stops the run.
#   -Report      rebuild reports/student_position_budget_final_20261111.md and the CSV table from the artefacts
param([switch]$Run, [switch]$Report, [switch]$Tests, [int]$Threads = 16)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$env:NUMBA_NUM_THREADS = "$Threads"
$env:OMP_NUM_THREADS = "$Threads"
$env:POLARS_MAX_THREADS = "$Threads"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
if ($Tests) {
    & $py -m pytest -q -p no:cacheprovider tests\test_position_budget_final.py tests\test_student_target_pilot.py *>&1 |
        Tee-Object -Append logs\student_position_budget_final_tests.log
    if ($LASTEXITCODE -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Run) {
    & $py -u -m trilevel_v1.students.pb_final --run --threads $Threads *>&1 | Tee-Object -Append logs\student_position_budget_final_run.log
} elseif ($Report) {
    & $py -m trilevel_v1.students.pb_final --report | Out-Null
    Write-Output "reports\student_position_budget_final_20261111.md"
} elseif (-not $Tests) {
    & $py -m trilevel_v1.students.pb_final
}
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "position budget final test failed (exit $code)" }
