# Soft-position target engineering (protocol target_engineering_soft_position_v1,
# docs/target_engineering_soft_position_contract.md, configs/target_engineering_soft_position_v1.json). Env .venv-nn.
#   (no switch)    status (nothing is computed): raw profiles on disk, undecided settings
#   -Tests         tests of the layer + the perf-policy guard + the market-only separation tests
#   -Profiles      raw shift profiles of the configured development paths (cache by key; -Force recomputes)
#   -Bench         profiles + timing (cold / JIT, warm repeats), RAM, index-alignment check -> bench_<utc>.json
#   -ColdJit       with -Bench: delete the Numba cache of this layer first (measures a real compilation)
#   -Report        figures + tables of reports/target_engineering_soft_position_20261113.md from the saved profiles
#   -ExportLabels  final soft labels: REFUSED while tau / collision policy / boundary funding are undecided
# Logs: logs\target_engineering_<mode>.utf8.log (UTF-8, unbuffered).
param([switch]$Tests, [switch]$Profiles, [switch]$Bench, [switch]$ColdJit, [switch]$Report, [switch]$ExportLabels,
      [switch]$Force, [string[]]$Oracles, [int]$Threads = 16)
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
if ($Tests) {
    Invoke-Logged "logs\target_engineering_tests.utf8.log" @("-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests\test_target_engineering_soft_position.py", "tests\test_perf_policy.py", "tests\test_student_market_only.py")
    if ($code -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Bench) {
    if ($ColdJit) { Get-ChildItem "src\trilevel_v1\target_eng\__pycache__" -Include *.nbi, *.nbc -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force }
    Invoke-Logged "logs\target_engineering_bench.utf8.log" (@("-m", $mod, "--bench") + $oa)
}
elseif ($Profiles) {
    $fa = @()
    if ($Force) { $fa = @("--force") }
    Invoke-Logged "logs\target_engineering_profiles.utf8.log" (@("-m", $mod, "--profiles") + $oa + $fa)
}
elseif ($Report) { Invoke-Logged "logs\target_engineering_report.utf8.log" @("-m", "trilevel_v1.target_eng.report") }
elseif ($ExportLabels) { Invoke-Logged "logs\target_engineering_export.utf8.log" @("-m", $mod, "--export-labels") }
elseif (-not $Tests) { & $py -m $mod }
$ErrorActionPreference = $prev
if ($code -ne 0 -and -not $ExportLabels) { throw "exit code $code" }
