# Feature generators + sequential pseudo-boost-gain selection (docs/feature_generators_contract.md, config v2.0).
# Standard start without arguments: tests of generators / state / loss / probe / resume, audits (MA, VP/RP vs source,
# MA before/after evidence; only if their results are missing, -Audit forces them), sequential search for every Oracle
# of configs/feature_generators.json data.oracles_trial (a stopped run continues from its checkpoint; a changed config
# gets a new run directory), metric controls (only if missing, -Controls forces), reports.
# Development data only (rows before 2026-08-01); the registered holdout is never read. No trading, no orders, no
# change of Oracle targets / BASE. Logs: logs/featgen_*.log; data: data/results/featgen/.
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

Step "tests" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests\test_featgen_ma.py", "tests\test_featgen_indicators.py",
               "tests\test_featgen_state.py", "tests\test_featgen_loss_probe.py", "tests\test_featgen_reference.py",
               "tests\test_featgen_seqsearch.py")
if ($Audit -or -not (Test-Path "$res\ma_audit.json")) { Step "ma_audit" @("-m", "trilevel_v1.featgen.audit_ma") }
if ($Audit -or -not (Test-Path "$res\profiles_audit.json")) { Step "profiles_audit" @("-m", "trilevel_v1.featgen.audit_profiles") }
if ($Audit -or -not (Test-Path "$res\ma_evidence.json")) { Step "ma_evidence" @("-m", "trilevel_v1.featgen.ma_evidence") }
Step "seqsearch" @("-m", "trilevel_v1.featgen.seqsearch")
if ($Controls -or -not (Test-Path "$res\controls_f4_h0.json")) { Step "controls" @("-m", "trilevel_v1.featgen.controls") }
Step "ma_report" @("-m", "trilevel_v1.featgen.ma_report")
Step "correction_report" @("-m", "trilevel_v1.featgen.correction_report")
Step "pilot_inventory" @("-m", "trilevel_v1.featgen.pilot_inventory")
