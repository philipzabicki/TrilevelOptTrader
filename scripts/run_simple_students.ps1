# Simple Students v1 (docs/simple_students_contract.md, configs/simple_students_v1.json).
# Without arguments: tests of the Student path, then the whole run (plan -> period Oracle references + controls ->
# 24 Oracles x 3 models x 2 arms + f0 control -> report). Resumes: complete results of the same run id are skipped.
#   -Reproduce <variant_id>   refit one variant into a scratch directory and compare decisions / trades / equity
#   -Status                   print status.json of the current run
param([string]$Reproduce = "", [switch]$Status, [int]$Procs = 4, [int]$Threads = 5)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
if ($Status) {
    & $py -m trilevel_v1.students.run
} elseif ($Reproduce -ne "") {
    & $py -u -m trilevel_v1.students.run --reproduce $Reproduce *>&1 | Tee-Object -Append logs\students_reproduce.log
} else {
    & $py -m pytest -q tests\test_simple_students.py *>&1 | Tee-Object -Append logs\students_tests.log
    if ($LASTEXITCODE -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
    & $py -u -m trilevel_v1.students.run --all --procs $Procs --threads $Threads --ref-procs 4 --ref-threads 5 *>&1 |
        Tee-Object -Append logs\students_full.log
}
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "simple students failed (exit $code)" }
