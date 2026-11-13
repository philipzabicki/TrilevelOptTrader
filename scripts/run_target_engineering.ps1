# Soft-position target engineering (protocol target_engineering_soft_position_v2,
# docs/target_engineering_soft_position_contract.md, configs/target_engineering_soft_position_v1.json). Env .venv-nn.
#   (no switch)    status (nothing is computed): exported joint labels, historical v1 profiles, approved decisions
#   -Tests         tests of the layer (v1 + v2 joint) + the perf-policy guard + the market-only separation tests
#   -ExportLabels  joint shift distribution (approved tau = 0.001, policy v2) + complete minute labels of the
#                  configured development sources (cache by key; -Force recomputes); refuses on a config mismatch
#   -Bench         the same + timing per phase (JIT, warm repeats), RAM -> bench_<utc>.json (-Chunk N: pair chunks)
#   -ColdJit       with -Bench / -ExportLabels: delete the Numba cache of this layer first (real compilation)
#   -Report        figures + tables of reports/target_engineering_soft_position_joint_20261113.md
#   -ReportV1      figures of the historical stage-v1 report from the saved raw profiles
#   -ProfilesV1    historical raw single-event profiles of stage v1 (policy continuous_shift_score_v1)
# Logs: logs\target_engineering_<mode>.utf8.log (UTF-8, unbuffered).
param([switch]$Tests, [switch]$ExportLabels, [switch]$Bench, [switch]$ColdJit, [switch]$Report, [switch]$ReportV1,
      [switch]$ProfilesV1, [switch]$Force, [string[]]$Oracles, [int]$Chunk = 0, [int]$Threads = 16)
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
$mod = "trilevel_v1.target_eng.run"
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$code = 0
function Invoke-Logged([string]$log, [string[]]$pyargs) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $script:code = $LASTEXITCODE
}
$oa = @()
if ($Oracles) { $oa = @("--oracles") + $Oracles }
$ca = @()
if ($Chunk -gt 0) { $ca = @("--chunk", "$Chunk") }
$fa = @()
if ($Force) { $fa = @("--force") }
if ($Tests) {
    Invoke-Logged "logs\target_engineering_tests.utf8.log" @("-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests\test_target_engineering_joint.py", "tests\test_target_engineering_soft_position.py",
        "tests\test_perf_policy.py", "tests\test_student_market_only.py")
    if ($code -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($ColdJit) { Get-ChildItem "src\trilevel_v1\target_eng\__pycache__" -Include *.nbi, *.nbc -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force }
if ($Bench) { Invoke-Logged "logs\target_engineering_bench.utf8.log" (@("-m", $mod, "--bench") + $oa + $ca) }
elseif ($ExportLabels) { Invoke-Logged "logs\target_engineering_export.utf8.log" (@("-m", $mod, "--export-labels") + $oa + $ca + $fa) }
elseif ($ProfilesV1) { Invoke-Logged "logs\target_engineering_profiles_v1.utf8.log" (@("-m", $mod, "--profiles-v1") + $oa + $fa) }
elseif ($Report) { Invoke-Logged "logs\target_engineering_report.utf8.log" @("-m", "trilevel_v1.target_eng.report", "--joint") }
elseif ($ReportV1) { Invoke-Logged "logs\target_engineering_report_v1.utf8.log" @("-m", "trilevel_v1.target_eng.report") }
elseif (-not $Tests) { & $py -m $mod }
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "exit code $code" }
