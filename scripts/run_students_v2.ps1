# Students v2 MTM pilot (docs/simple_students_v2_contract.md, configs/simple_students_v2_pilot.json).
#   -Stage A        revalue the 144 v1 models + f0 with mtm_v2 (no refit)
#   -Stage B        teacher (budget 2 h / 32 GB, cumulative) + L2 / pi0 + evaluation + frozen C rule
#   -Stage C        own Student states (only if the B rule allows it; otherwise records the SKIPPED status)
#   -Stage report   rebuild reports/simple_students_v2_pilot_20261110.md
#   -Status         print the status (nothing is computed)
#   -Tests          run the v2 / MTM tests first
# Resume = the same command; a reached B / C budget is never reopened (the command then only rebuilds status / report).
param([ValidateSet("A", "B", "C", "report", "")][string]$Stage = "", [switch]$Status, [switch]$Tests,
      [int]$Procs = 5, [int]$Threads = 16)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
if ($Tests) {
    & $py -m pytest -q tests\test_mtm_terminal.py tests\test_students_v2.py *>&1 | Tee-Object -Append logs\students_v2_tests.log
    if ($LASTEXITCODE -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Status -or $Stage -eq "") {
    & $py -m trilevel_v1.students.v2run
} else {
    $t = if ($Stage -eq "A") { 3 } else { $Threads }
    & $py -u -m trilevel_v1.students.v2run --stage $Stage --procs $Procs --threads $t *>&1 |
        Tee-Object -Append "logs\students_v2_$Stage.log"
}
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "students v2 failed (exit $code)" }
