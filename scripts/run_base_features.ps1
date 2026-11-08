# BASE features only (docs/base_features_contract.md): input check, historical build (resume: unchanged days are
# skipped), real-data checks, resume/update demonstration, extension source audit, report. -Live adds a bounded
# public-feed test (no orders, no account; <= 300 s) with replay/restart/snapshot comparisons. Nothing here touches
# Oracles, targets, Students or trading. Logs: logs/base_*.log; data: data/results/base/ (git-ignored).
param([switch]$Live, [int]$LiveSeconds = 300, [switch]$Force, [switch]$NoFetch)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"

function Step([string]$name, [string[]]$a) {
    "[$(Get-Date -Format s)] $name" | Out-File -Append -Encoding utf8 logs\base_chain.log
    & $py -u -m hlhist @a *>&1 | Out-File -Append -Encoding utf8 "logs\base_$name.log"
    if ($LASTEXITCODE -ne 0) { throw "step $name failed (exit $LASTEXITCODE), see logs\base_$name.log" }
}

Step "inputs" @("base-features", "--stage", "inputs")
$b = @("base-features", "--stage", "build"); if ($Force) { $b += "--force" }
Step "build" $b
Step "check" @("base-features", "--stage", "check")
Step "resume" @("base-features", "--stage", "resume")
$au = @("base-features", "--stage", "audit"); if ($NoFetch) { $au += "--no-fetch" }
Step "audit" $au
if ($Live) {
    Step "live_record" @("base-live", "--stage", "record", "--seconds", "$LiveSeconds")
    Step "live_compare" @("base-live", "--stage", "compare")
}
$t = (& $py -m pytest -q -p no:cacheprovider tests\test_base_features.py 2>&1 | Select-Object -Last 1)
Step "report" @("base-report", "--tests", "$t")
"done: reports\base_features_history_live.md"
