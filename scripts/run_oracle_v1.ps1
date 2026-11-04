# Oracle V1: solver audit + reference run, then the family experiment (validation -> frozen selection -> test).
# Local data only (frozen stage-4 inputs); no AWS access, no trading. Re-running resumes finished tasks.
#   .\scripts\run_oracle_v1.ps1            # everything
#   .\scripts\run_oracle_v1.ps1 -Stage validate
param([ValidateSet("all", "reference", "validate", "test", "report")] [string]$Stage = "all",
      [int]$Workers = 6)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "$PWD\src"
$py = ".\.venv\Scripts\python.exe"

if ($Stage -in @("all", "reference")) {
    & $py -m pytest -q tests\test_oracle_v1.py
    if ($LASTEXITCODE -ne 0) { throw "Oracle V1 control tests failed" }
    & $py -m hlhist oracle-reference          # reports\oracle_v1_solver_audit.md, data\results\oracle_v1\reference\
    if ($LASTEXITCODE -ne 0) { throw "solver/replay audit failed: the population is not run" }
}
if ($Stage -in @("all", "validate")) { & $py -m hlhist oracle-population --stage validate --workers $Workers }
if ($Stage -in @("all", "test"))     { & $py -m hlhist oracle-population --stage test }
if ($Stage -in @("all", "report"))   { & $py -m hlhist oracle-population --stage report }
