# Start or resume the eight-trial meta-study. With -Status, only print recorded trials.
param([switch]$Status)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$py = ".venv\Scripts\python.exe"
if ($Status) {
    & $py -m trilevel_v1.extopt.study_status
} else {
    & $py -u -m trilevel_v1.extopt.meta --run
}
exit $LASTEXITCODE
