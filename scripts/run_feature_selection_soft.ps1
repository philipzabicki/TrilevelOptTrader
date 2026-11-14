# Soft feature selection v5 (docs/feature_generators_soft_v5_contract.md, configs/feature_generators_soft_v5.json) and
# BASE25 (docs/base_features_v2_contract.md, configs/base_features_v2.json). Development data only (< 2026-08-01).
# No Students, no strategy replays, no trading; the v4 path (run_feature_selection.ps1) stays historical.
#
#   (no switch)   the finite flow of this task: Tests, Base, Sensitivity, Pilot, Verify, Plan, Report (each step
#                 resumes / skips finished work; the full family campaign is NOT part of it)
#   -Tests        BASE25 + v5 tests and the related existing tests (perf policy, soft family loader, v4 boundary)
#   -Base         BASE25 build (day partitions, resumable) + checks + RAW summary
#   -Sensitivity  correction depth 2 / 3 / 4 on 2 teachers x MA / ADX / RP x 24 configurations
#   -Pilot        2 teachers x 2 generations x 9 generators x 64 (two processes, resumable) + finalisation
#   -Verify       addressing of the 216 teachers, pilot outputs, historical hashes, legacy boundary
#   -Plan         budgets / cost of the full family from the pilot (status PREPARED_NOT_RUN)
#   -Report       reports and small tables / figures
#   -Status       status (nothing is computed)
#   -Teacher <id> -PlanFile <plan.json>   one teacher of the family with a prepared plan (explicit future decision)
#   -Family -PlanFile <plan.json>         the full family from a prepared plan (explicit future decision)
# Logs: logs\soft_v5_<step>.utf8.log; data: data\results\featgen\soft_v5 (git-ignored).
param([switch]$Tests, [switch]$Base, [switch]$Sensitivity, [switch]$Pilot, [switch]$Verify, [switch]$Plan,
      [switch]$Report, [switch]$Status, [switch]$Family, [string]$Teacher = "", [string]$PlanFile = "",
      [int]$Workers = 10, [int]$NumbaThreads = 10, [int]$Processes = 2)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = "src"
$env:OMP_NUM_THREADS = "1"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$mod = "trilevel_v1.featgen.run5"
$code = 0
function Invoke-Logged([string]$name, [string[]]$pyargs) {
    $log = "logs\soft_v5_$name.utf8.log"
    $enc = New-Object System.Text.UTF8Encoding($false)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $script:code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($script:code -ne 0) { throw "step $name failed (exit $script:code), see $log" }
}
$any = $Tests -or $Base -or $Sensitivity -or $Pilot -or $Verify -or $Plan -or $Report -or $Status -or $Family -or ($Teacher -ne "")
if (-not $any) { $Tests = $true; $Base = $true; $Sensitivity = $true; $Pilot = $true; $Verify = $true; $Plan = $true; $Report = $true }
if ($Status) { Invoke-Logged "status" @("-m", $mod, "--status") }
if ($Tests) {
    Invoke-Logged "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests\test_base25.py",
        "tests\test_feature_generators_soft_v5.py", "tests\test_base_features.py", "tests\test_soft_oracle_family.py",
        "tests\test_featgen_v4.py", "tests\test_featgen_state.py", "tests\test_featgen_indicators.py",
        "tests\test_perf_policy.py")
}
if ($Base) { Invoke-Logged "base" @("-m", $mod, "--base") }
if ($Sensitivity) {
    $env:NUMBA_NUM_THREADS = "18"
    Invoke-Logged "sensitivity" @("-m", $mod, "--sensitivity", "--workers", "18")
}
if ($Pilot) { Invoke-Logged "pilot" @("-m", $mod, "--pilot", "--workers", "$Workers", "--numba-threads", "$NumbaThreads") }
if ($Teacher -ne "") {
    if ($PlanFile -eq "") { throw "-Teacher needs -PlanFile (pilot teachers run through -Pilot)" }
    $env:NUMBA_NUM_THREADS = "$NumbaThreads"
    Invoke-Logged "teacher" @("-m", $mod, "--teacher", $Teacher, "--plan", $PlanFile, "--workers", "$Workers")
}
if ($Family) {
    if ($PlanFile -eq "") { throw "-Family needs -PlanFile of a PREPARED_NOT_RUN plan (explicit future decision)" }
    Invoke-Logged "family" @("-m", $mod, "--family", "--plan", $PlanFile, "--processes", "$Processes", "--workers",
        "$Workers", "--numba-threads", "$NumbaThreads")
}
if ($Verify) { Invoke-Logged "verify" @("-m", $mod, "--verify") }
if ($Plan) { Invoke-Logged "plan" @("-m", $mod, "--plan-family") }
if ($Report) { Invoke-Logged "report" @("-m", $mod, "--report") }
