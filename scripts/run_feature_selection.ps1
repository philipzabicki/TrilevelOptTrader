# Feature generators + sequential TPE search with the set metric v3 (docs/feature_generators_contract.md, config v3.0).
# Standard start without arguments: tests (v3 metric / TPE / VP-RP packages + the generator, state and audit tests),
# audits (MA, VP/RP vs source, MA evidence; only if their results are missing, -Audit forces them), v3 search for every
# Oracle of configs/feature_generators.json data.oracles_trial (a stopped run continues from its checkpoint with the
# same proposals; a changed config gets a new run directory) + TPE vs random/perturbation comparison, metric controls
# (only if missing, -Controls forces), v3 report and export.
# Development data only (rows before 2026-08-01, calibration targets); the holdout (2026-08-01 .. now) is never read.
# No Student, no trading, no change of Oracle targets / BASE. Logs: logs/featgen_*.log; data: data/results/featgen/.
# The v2 search (random + perturbations, configs/feature_generators_v2.json) is historical and not re-run here.
param([switch]$Audit, [switch]$Controls)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
$res = "data\results\featgen"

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

Step "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests\test_featgen_v3.py", "tests\test_featgen_v3_search.py",
               "tests\test_featgen_ma.py", "tests\test_featgen_indicators.py", "tests\test_featgen_state.py")
if ($Audit -or -not (Test-Path "$res\ma_audit.json")) { Step "ma_audit" @("-m", "trilevel_v1.featgen.audit_ma") }
if ($Audit -or -not (Test-Path "$res\profiles_audit.json")) { Step "profiles_audit" @("-m", "trilevel_v1.featgen.audit_profiles") }
if ($Audit -or -not (Test-Path "$res\ma_evidence.json")) { Step "ma_evidence" @("-m", "trilevel_v1.featgen.ma_evidence") }
Step "v3_search" @("-m", "trilevel_v1.featgen.search3")
if ($Controls -or -not (Test-Path "$res\v3_controls_f4_h0.json")) { Step "v3_controls" @("-m", "trilevel_v1.featgen.controls3") }
if (-not (Test-Path "$res\v3_bench.json")) { Step "v3_bench" @("benchmarks\featgen_v3_bench.py") }
Step "v3_report" @("-m", "trilevel_v1.featgen.report3")
