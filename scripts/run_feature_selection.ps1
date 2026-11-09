# Feature generators v4 (docs/feature_generators_contract.md §18-§24, configs/feature_generators.json v4.0).
# Standard start without arguments: tests (v4 score / engine / optimizers + the v3 metric, generator, state and audit
# tests), audits (MA, VP/RP vs source, MA evidence; only if their results are missing, -Audit forces them), cost of
# all nine generators (featgen.cost4: 10 / 100 configurations, BASE / BASE+, both Oracles; resumes, skips finished
# cases), score_v4 controls (only if missing, -Controls forces), reports + export (featgen.report4) from the finished
# optimizer studies. The optimizer comparison itself (featgen.compare4) is paused and not started by this script.
# Development data only (rows before 2026-08-01, calibration targets); the holdout (2026-08-01 .. now) is never read.
# No Student, no trading, no change of Oracle targets / BASE. Logs: logs/featgen_*.log; data: data/results/featgen/v4.
# The sequential fit (featgen.search4, config fit_v4) is a plan and is NOT started here (the final time budget per
# generator is not chosen). The v3 TPE search (configs/feature_generators_v3.json) is historical and not re-run.
param([switch]$Audit, [switch]$Controls)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
$res = "data\results\featgen"
New-Item -ItemType Directory -Force logs | Out-Null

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

Step "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests\test_featgen_v4.py", "tests\test_featgen_v3.py",
               "tests\test_featgen_ma.py", "tests\test_featgen_indicators.py", "tests\test_featgen_state.py")
if ($Audit -or -not (Test-Path "$res\ma_audit.json")) { Step "ma_audit" @("-m", "trilevel_v1.featgen.audit_ma") }
if ($Audit -or -not (Test-Path "$res\profiles_audit.json")) { Step "profiles_audit" @("-m", "trilevel_v1.featgen.audit_profiles") }
if ($Audit -or -not (Test-Path "$res\ma_evidence.json")) { Step "ma_evidence" @("-m", "trilevel_v1.featgen.ma_evidence") }
Step "v4_cost" @("-m", "trilevel_v1.featgen.cost4")
if ($Controls -or -not (Test-Path "$res\v4\controls_f4_h0.json")) { Step "v4_controls" @("-m", "trilevel_v1.featgen.controls4") }
# Optimizer comparison: not started here. Short time-limited test (config comparison_v4.short_test, 1800 s):
#   .venv\Scripts\python.exe -m trilevel_v1.featgen.compare4 --short
# compare4 without arguments runs nothing; the reduced / full plans need a user decision.
Step "v4_report" @("-m", "trilevel_v1.featgen.report4")
