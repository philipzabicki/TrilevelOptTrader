[CmdletBinding(DefaultParameterSetName="Run")]
param(
    [Parameter(ParameterSetName="Plan")][switch]$Plan,
    [Parameter(ParameterSetName="Status")][switch]$Status,
    [Parameter(ParameterSetName="Status")][switch]$Json,
    [Parameter(ParameterSetName="Watch")][switch]$Watch,
    [Parameter(ParameterSetName="Start")][switch]$Start,
    [Parameter(ParameterSetName="Total")][ValidateRange(25,2147483647)][int]$TotalEvaluations,
    [Parameter(ParameterSetName="Timed")][double]$Hours,
    [Parameter(ParameterSetName="Until")][DateTimeOffset]$Until
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONPATH = "src"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:NUMBA_NUM_THREADS = "4"
$env:OMP_NUM_THREADS = "4"
$env:POLARS_MAX_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"

$studyArgs = @('-m', 'trilevel_v1.extopt.next_study')
if ($Plan) {
    $studyArgs += '--plan'
} elseif ($Watch) {
    $studyArgs = @('-m', 'trilevel_v1.extopt.next_status', '--watch')
} elseif ($Status) {
    $studyArgs += '--status'
    if ($Json) {
        $studyArgs += '--json'
    }
} elseif ($Start) {
    $studyArgs += '--start'
} elseif ($PSBoundParameters.ContainsKey('Hours')) {
    $studyArgs = @('-m', 'trilevel_v1.extopt.timed_study', '--hours',
                  $Hours.ToString([System.Globalization.CultureInfo]::InvariantCulture))
} elseif ($PSBoundParameters.ContainsKey('Until')) {
    $studyArgs = @('-m', 'trilevel_v1.extopt.timed_study', '--until', $Until.ToString('o'))
} elseif ($TotalEvaluations) {
    $studyArgs += @('--total-evaluations', [string]$TotalEvaluations)
} else {
    $studyArgs += '--run'
}
& ".venv\Scripts\python.exe" @studyArgs
exit $LASTEXITCODE
