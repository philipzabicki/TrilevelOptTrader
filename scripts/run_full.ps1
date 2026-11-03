# Full resumable run. Safe to re-run: finished files are skipped (sidecar manifests incl. parser version).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_full.ps1 [-Workers 16] [-Update]
#   default : extract all sources (trades_v2), stage a full bar build, validate, promote atomically
#   -Update : refresh the node_fills_by_block listing, extract new hours, rebuild tail days in the promoted
#             bar version; refuses (rc=1) if the code's bar definition differs from the promoted one
#             (then run without -Update: a full staged rebuild + promote; old and new definitions never mix)
param([int]$Workers = 16, [switch]$Update)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "$root\src"
$py = "$root\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$root\logs" | Out-Null
$status = "$root\logs\run_full.status"
"RUNNING pid=$PID started=$(Get-Date -Format o)" | Out-File -Encoding utf8 $status
$rc = 0
$refresh = @()
if ($Update) { $refresh = @("--refresh-inventory") }
& $py -m hlhist funding; if ($LASTEXITCODE) { $rc = 1 }
foreach ($src in @("node_trades", "node_fills", "node_fills_by_block")) {
    $extra = @()
    if ($Update -and $src -eq "node_fills_by_block") { $extra = $refresh }
    & $py -m hlhist trades --source $src --workers $Workers @extra
    if ($LASTEXITCODE) { $rc = 1 }
}
& $py -m hlhist oracle --workers 8; if ($LASTEXITCODE) { $rc = 1 }
if ($Update) {
    & $py -m hlhist bars; if ($LASTEXITCODE) { $rc = 1 }
    & $py -m hlhist bars-validate --current; if ($LASTEXITCODE) { $rc = 1 }
} else {
    & $py -m hlhist bars --build --workers 8; if ($LASTEXITCODE) { $rc = 1 }
    if ($rc -eq 0) {
        & $py -m hlhist bars-promote; if ($LASTEXITCODE) { $rc = 1 }
    }
}
& $py -m hlhist candles-check
& $py -m hlhist audit-events
& $py -m hlhist readiness
& $py -m hlhist tardis-compare
& $py -m hlhist report
& $py -m hlhist readiness-report
$state = if ($rc -eq 0) { "FINISHED_OK" } else { "FINISHED_WITH_ERRORS" }
"$state pid=$PID ended=$(Get-Date -Format o) rc=$rc" | Out-File -Encoding utf8 $status
exit $rc
