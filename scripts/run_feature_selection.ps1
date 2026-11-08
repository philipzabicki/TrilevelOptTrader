# Feature generators + incremental pseudo-boost-gain selection (docs/feature_generators_contract.md).
# Standard start without arguments: tests of the generators / loss / probe, MA audit (only if its result is
# missing; -Audit forces it), resumable search for every Oracle of configs/feature_generators.json data.oracles_pilot
# (a stopped run continues from its checkpoint; a changed config gets a new run directory), reports.
# No trading, no orders, no change of Oracle targets / BASE. Logs: logs/featgen_*.log; data: data/results/featgen/.
param([switch]$Audit)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"

function Step([string]$name, [string[]]$a) {
    "[$(Get-Date -Format s)] $name" | Out-File -Append -Encoding utf8 logs\featgen_chain.log
    # Windows PowerShell 5.1 turns every stderr line of a native command (e.g. a numpy RuntimeWarning) into an
    # error record; with "Stop" that kills the step mid-run. Only the exit code decides success.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py -u @a *>&1 | Out-File -Append -Encoding utf8 "logs\featgen_$name.log"
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "step $name failed (exit $code), see logs\featgen_$name.log" }
}

Step "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests\test_featgen_ma.py", "tests\test_featgen_indicators.py",
               "tests\test_featgen_loss_probe.py")
if ($Audit -or -not (Test-Path "data\results\featgen\ma_audit.json")) { Step "ma_audit" @("-m", "trilevel_v1.featgen.audit_ma") }
Step "search" @("-m", "trilevel_v1.featgen.search")
Step "report" @("-m", "trilevel_v1.featgen.report")
