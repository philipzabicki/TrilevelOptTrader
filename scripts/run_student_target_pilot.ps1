# Target pilot: five ways of learning from the Oracle's result, imitation as the criterion
# (docs/student_target_pilot_contract.md, configs/student_target_pilot_20261111.json).
#   (no switch)  print the status (nothing is computed)
#   -Tests       run the targeted tests first
#   -Run         supervised production run; resume = the same command, only for a non-exhausted plan (the 2700 s
#                clock is cumulative and never reopened: after the limit or completion it prints
#                "budget not reopened" and computes nothing)
#   -Report      rebuild reports/student_target_pilot_20261111.md and the CSV table from the artefacts
param([switch]$Run, [switch]$Report, [switch]$Tests, [int]$Threads = 16)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
if ($Tests) {
    & $py -m pytest -q -p no:cacheprovider tests\test_student_target_pilot.py tests\test_mtm_terminal.py *>&1 |
        Tee-Object -Append logs\student_target_pilot_tests.log
    if ($LASTEXITCODE -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Run) {
    & $py -u -m trilevel_v1.students.tp_run --run --threads $Threads *>&1 | Tee-Object -Append logs\student_target_pilot_run.log
} elseif ($Report) {
    & $py -m trilevel_v1.students.tp_run --report | Out-Null
    Write-Output "reports\student_target_pilot_20261111.md"
} elseif (-not $Tests) {
    & $py -m trilevel_v1.students.tp_run
}
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "target pilot failed (exit $code)" }
