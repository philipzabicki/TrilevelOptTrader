# Oracle family epsilon correction ONLY (relative_log_growth_v2, configs/oracle_epsilon_v2.json): tests ->
# new masks / thresholds / witnesses from the finished full-range family run (no re-solve of the family) ->
# report. Reads data\results\oracle_v1\family\full\<key>\, writes only its epsilon_relative_log_growth_v2\ subdir.
# No Students, features, BASE or model tests; local frozen data only (no AWS, no trading).
#   .\scripts\run_oracle_epsilon_v2.ps1
#   .\scripts\run_oracle_epsilon_v2.ps1 -Stage report
param([ValidateSet("all", "test", "run", "report")] [string]$Stage = "all",
      [int]$Threads = 14)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "$PWD\src"
$py = ".\.venv\Scripts\python.exe"

if ($Stage -in @("all", "test")) {
    & $py -m pytest -q tests\test_oracle_epsilon.py tests\test_oracle_family.py
    if ($LASTEXITCODE -ne 0) { throw "epsilon / family control tests failed: nothing is run" }
}
foreach ($s in @("run", "report")) {
    if ($Stage -in @("all", $s)) {
        & $py -m hlhist oracle-epsilon --stage $s --threads $Threads
        if ($LASTEXITCODE -ne 0) { throw "oracle-epsilon stage $s failed" }
    }
}
