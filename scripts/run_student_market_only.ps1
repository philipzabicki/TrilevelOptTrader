# Market-only Student (docs/student_market_only_contract.md, configs/student_market_only_20261112.json,
# protocol market_only_position_v1). Uses the PyTorch/CUDA environment .venv-nn (requirements-nn.lock.txt).
#   (no switch)  print the status (nothing is computed)
#   -Tests       the separation tests (tests/test_student_market_only.py)
#   -Prepare     inputs of the comparison (f4_h120 feature set, references, support, preprocessing, audit)
#   -First       the first proper fit TCN__L64__L with its 3 holdout evaluations (counts towards the 20)
#   -Compare     the 20 fits x checkpoints 3 / 6 / 12, controls, frozen selection (complete parts are skipped)
#   -Refs        mtm_v2 reference paths of the family (CPU, may run next to -Compare)
#   -Family      the frozen recipe for every Oracle of the manifest, family table, Pareto front
#   -Report      rebuild reports/student_market_only_repair_20261112.md
# No global time limit; an interrupted fit resumes from its last pass (last.pt).
# WITHDRAWN 2026-11-12 (instruction version 4): -First / -Compare / -Refs / -Family are refused (the protocol's holdout
# selection, checkpoints 3/6/12, windows 256/1024 and automatic family stage are withdrawn; run 8edf60dd31d5 is
# stopped, see its STOPPED.json). Successor: scripts/run_student_expanding.ps1 (student_expanding_v1).
param([switch]$Tests, [switch]$Prepare, [switch]$First, [switch]$Compare, [switch]$Refs, [switch]$Family,
      [switch]$Report, [int]$Threads = 16)
$ErrorActionPreference = "Stop"
if ($First -or $Compare -or $Refs -or $Family) {
    throw "market_only_position_v1: -First / -Compare / -Refs / -Family are withdrawn (use scripts/run_student_expanding.ps1)"
}
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$env:NUMBA_NUM_THREADS = "$Threads"
$env:OMP_NUM_THREADS = "$Threads"
$env:POLARS_MAX_THREADS = "$Threads"
$py = ".venv-nn\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$mod = "trilevel_v1.students.market_only.campaign"
$code = 0
if ($Tests) {
    & $py -m pytest -q -p no:cacheprovider tests\test_student_market_only.py *>&1 | Tee-Object -Append logs\market_only_tests.log
    if ($LASTEXITCODE -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
function Invoke-Stage([string]$log, [string]$flag) {
    # UTF-8 log (Tee-Object of Windows PowerShell 5.1 would write UTF-16)
    & $py -u -m $mod $flag --threads $Threads 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; Add-Content -Path $log -Value $l -Encoding UTF8 }
    $script:code = $LASTEXITCODE
}
if ($Prepare) { Invoke-Stage "logs\market_only_prepare.utf8.log" "--prepare" }
elseif ($First) { Invoke-Stage "logs\market_only_compare.utf8.log" "--first" }
elseif ($Compare) { Invoke-Stage "logs\market_only_compare.utf8.log" "--compare" }
elseif ($Refs) { Invoke-Stage "logs\market_only_refs.utf8.log" "--refs" }
elseif ($Family) { Invoke-Stage "logs\market_only_family.utf8.log" "--family" }
elseif ($Report) { & $py -m $mod --report; $code = $LASTEXITCODE }
elseif (-not $Tests) { & $py -m $mod; $code = $LASTEXITCODE }
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "market-only Student failed (exit $code)" }
