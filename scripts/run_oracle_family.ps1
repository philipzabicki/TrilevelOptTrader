# Oracle family (f, h_min, epsilon) ONLY: tests -> calibration (adaptive grid) -> full-range diagnostic ->
# Q / epsilon audit -> report. No Students, features, BASE or model tests; local frozen data only (no AWS, no
# trading). Re-running resumes: finished points and audits are read back from data\results\oracle_v1\family\.
#   .\scripts\run_oracle_family.ps1                 # everything
#   .\scripts\run_oracle_family.ps1 -Stage full -Threads 14
param([ValidateSet("all", "test", "calibrate", "full", "audit", "report")] [string]$Stage = "all",
      [int]$Threads = 14)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "$PWD\src"
$py = ".\.venv\Scripts\python.exe"

if ($Stage -in @("all", "test")) {
    & $py -m pytest -q tests\test_oracle_family.py tests\test_oracle_v1.py
    if ($LASTEXITCODE -ne 0) { throw "Oracle family control tests failed: nothing is run" }
}
foreach ($s in @("calibrate", "full", "audit", "report")) {
    if ($Stage -in @("all", $s)) {
        & $py -m hlhist oracle-family --stage $s --threads $Threads
        if ($LASTEXITCODE -ne 0) { throw "oracle-family stage $s failed" }
    }
}
