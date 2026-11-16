# Resume the saved budget. -TotalEvaluations sets an explicit total, never an increment.
param([switch]$Status, [ValidateRange(8, 2147483647)][int]$TotalEvaluations)
$ErrorActionPreference = "Stop"
if ($Status -and $PSBoundParameters.ContainsKey('TotalEvaluations')) {
    throw '-TotalEvaluations cannot be combined with -Status'
}
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$py = ".venv\Scripts\python.exe"
if ($Status) {
    & $py -m trilevel_v1.extopt.meta
} else {
    $studyArgs = @('-u', '-m', 'trilevel_v1.extopt.meta', '--run')
    if ($PSBoundParameters.ContainsKey('TotalEvaluations')) {
        $studyArgs += @('--total-evaluations', [string]$TotalEvaluations)
    }
    & $py @studyArgs
}
exit $LASTEXITCODE
