# Neural Students of f4_h120 (docs/neural_students_contract.md, configs/neural_students_f4_h120_20261111.json).
# Uses the separate PyTorch/CUDA environment .venv-nn (create once:
#   py -3.14 -m venv .venv-nn; .venv-nn\Scripts\python.exe -m pip install -r requirements-nn.lock.txt
#   --extra-index-url https://download.pytorch.org/whl/cu130).
#   (no switch)  print the status (nothing is computed)
#   -Tests       run the targeted tests first
#   -Prepare     references, the selection action table, training sets, checks
#   -Smoke       technical test on a frozen small subset (not a campaign result)
#   -Run         the whole campaign (60 selection fits, frozen selection, 36 final fits, controls); complete parts are
#                skipped, an interrupted fit resumes from its last pass. No global time limit (instruction §12).
#   -Report      rebuild reports/neural_students_f4_h120_20261111.md, tables and figures from the artefacts
param([switch]$Run, [switch]$Prepare, [switch]$Smoke, [switch]$Report, [switch]$Tests, [int]$Threads = 16)
$ErrorActionPreference = "Stop"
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
if ($Tests) {
    & $py -m pytest -q -p no:cacheprovider tests\test_neural_students.py *>&1 | Tee-Object -Append logs\neural_f4_h120_tests.log
    if ($LASTEXITCODE -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
$mod = "trilevel_v1.students.neural.campaign"
if ($Run) {
    & $py -u -m $mod --run --threads $Threads *>&1 | Tee-Object -Append logs\neural_f4_h120_run.log
} elseif ($Smoke) {
    & $py -u -m $mod --smoke --threads $Threads *>&1 | Tee-Object -Append logs\neural_f4_h120_smoke.log
} elseif ($Prepare) {
    & $py -u -m $mod --prepare --threads $Threads *>&1 | Tee-Object -Append logs\neural_f4_h120_prepare.log
} elseif ($Report) {
    & $py -m $mod --report
} elseif (-not $Tests) {
    & $py -m $mod
}
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "neural students campaign failed (exit $code)" }
