[CmdletBinding(DefaultParameterSetName="Run")]
param(
    [Parameter(ParameterSetName="Status")][switch]$Status,
    [Parameter(ParameterSetName="Status")][string]$Trial,
    [Parameter(ParameterSetName="Plan")][switch]$Plan,
    [Parameter(ParameterSetName="Continue")][ValidateRange(1,2147483647)][int]$Continue,
    [Parameter(ParameterSetName="Report")][switch]$Report
)
$ErrorActionPreference = "Stop"
if ($Trial -and -not $Status) { throw '-Trial wymaga opcji -Status.' }
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"
$env:OMP_NUM_THREADS = "4"
$env:POLARS_MAX_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$py = ".venv\Scripts\python.exe"
if ($Report) {
    & $py -m trilevel_v1.extopt.ninefold_report
} elseif ($Status) {
    $statusArgs = @('scripts/trilevel_ninefold_status.py')
    if ($Trial) { $statusArgs += @('--trial', $Trial) }
    & $py @statusArgs
} elseif ($Plan) {
    & $py -m trilevel_v1.extopt.ninefold --plan
} elseif ($Continue) {
    & $py -u -m trilevel_v1.extopt.ninefold --continue $Continue
} else {
    & $py -u -m trilevel_v1.extopt.ninefold --run
}
exit $LASTEXITCODE
