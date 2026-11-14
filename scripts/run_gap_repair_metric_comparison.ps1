# Gap repair (market_feature_repair_mc_v1, BASE25 base-2.1-mc) and the EXPERIMENTAL comparison of incremental feature
# scores (feature_metric_comparison_v1). Instruction TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md v1.
# Contracts: docs/market_feature_repair_mc_contract.md, docs/feature_metric_comparison_contract.md.
# No Students, no TPE campaign, no 216-teacher family run; the production v5 driver is not switched.
#
#   (no switch)  the finite flow: Repair, Controls, Features, Compare, Scaling, Report (each step resumes / skips
#                finished work; a normal resume never changes draws or parameters)
#   -Repair      repair seeds 37 / 38 / 39, BASE25-mc builds, stream / BASE checks, hidden-candle check
#   -Controls    synthetic controls with a known answer (methods A, B, v5)
#   -Features    generator columns of the pool and of the contexts on the repaired inputs
#   -Compare     plan (written before results) + all variants of the real comparison (resumable bank)
#   -Scaling     full fold-5 measurement (B run, A measured -> run or NOT_RUN_COST)
#   -Report      tables / figures (reports/metric_comparison)
#   -Tests       tests of this scope + related existing tests
#   -Status      status (nothing computed)
# Logs: logs\gap_metric_<step>.utf8.log; data: data\results\repair, data\results\base\base-2.1-mc,
# data\results\featgen\metric_comparison (git-ignored).
param([switch]$Repair, [switch]$Controls, [switch]$Features, [switch]$Compare, [switch]$Scaling, [switch]$Report,
      [switch]$Tests, [switch]$Status, [string]$Variants = "", [int]$NumbaThreads = 16)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = "src"
$env:NUMBA_NUM_THREADS = "$NumbaThreads"
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$mod = "trilevel_v1.featgen.run_mcmp"
function Invoke-Logged([string]$name, [string[]]$pyargs) {
    $log = "logs\gap_metric_$name.utf8.log"
    $enc = New-Object System.Text.UTF8Encoding($false)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "step $name failed (exit $code), see $log" }
}
if ($Status) { & $py -m $mod --status; exit $LASTEXITCODE }
if ($Tests) {
    Invoke-Logged "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_gap_repair_metric_comparison.py",
                            "tests/test_base25.py", "tests/test_feature_generators_soft_v5.py", "tests/test_perf_policy.py",
                            "tests/test_base_features.py")
    exit 0
}
$steps = @()
if ($Repair) { $steps += "repair" }
if ($Controls) { $steps += "controls" }
if ($Features) { $steps += "features" }
if ($Compare) { $steps += "compare" }
if ($Scaling) { $steps += "scaling" }
if ($Report) { $steps += "report" }
if ($steps.Count -eq 0) { $steps = @("repair", "controls", "features", "compare", "scaling", "report") }
foreach ($s in $steps) {
    $a = @("-m", $mod, "--$s")
    if ($s -eq "compare" -and $Variants) { $a += @("--variants", $Variants) }
    Invoke-Logged $s $a
}
