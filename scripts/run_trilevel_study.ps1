# Resume the saved budget. -Continue adds evaluations; -TotalEvaluations sets an idempotent total.
# -Migrate changes only the sampler objective and unstarted proposal.
[CmdletBinding(DefaultParameterSetName="Run")]
param(
    [Parameter(ParameterSetName="Status")][switch]$Status,
    [Parameter(ParameterSetName="Migrate")][switch]$Migrate,
    [Parameter(ParameterSetName="Continue")][ValidateRange(1,2147483647)][int]$Continue,
    [Parameter(ParameterSetName="Run")][ValidateRange(8,2147483647)][int]$TotalEvaluations
)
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
} elseif ($Migrate) {
    & $py -m trilevel_v1.extopt.student_objective --migrate
} elseif ($Continue) {
    & $py -u -m trilevel_v1.extopt.student_objective --continue $Continue
} else {
    $studyArgs = @('-u', '-m', 'trilevel_v1.extopt.student_objective', '--run')
    if ($PSBoundParameters.ContainsKey('TotalEvaluations')) {
        $studyArgs += @('--total-evaluations', [string]$TotalEvaluations)
    }
    & $py @studyArgs
}
exit $LASTEXITCODE
