# Full resumable run. Safe to re-run: finished files are skipped (sidecar manifests).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_full.ps1 [-Workers 16] [-Update]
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
& $py -m hlhist bars; if ($LASTEXITCODE) { $rc = 1 }
& $py -m hlhist overlap
& $py -m hlhist candles-check
& $py -m hlhist report
$state = if ($rc -eq 0) { "FINISHED_OK" } else { "FINISHED_WITH_ERRORS" }
"$state pid=$PID ended=$(Get-Date -Format o) rc=$rc" | Out-File -Encoding utf8 $status
exit $rc
