# One-off planned v2 re-extraction of all trade sources (parser 2.0). Resumable: re-run to continue.
# Writes logs\rebuild_v2.status. Usage: powershell -ExecutionPolicy Bypass -File scripts\rebuild_v2_extract.ps1
param([int]$Workers = 16)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "$root\src"
$py = "$root\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$root\logs" | Out-Null
$status = "$root\logs\rebuild_v2.status"
"RUNNING pid=$PID started=$(Get-Date -Format o)" | Out-File -Encoding utf8 $status
$rc = 0
foreach ($src in @("node_trades", "node_fills", "node_fills_by_block")) {
    $extra = @()
    if ($src -eq "node_fills_by_block") { $extra = @("--refresh-inventory") }
    & $py -m hlhist trades --source $src --workers $Workers @extra
    if ($LASTEXITCODE) { $rc = 1 }
}
$state = if ($rc -eq 0) { "FINISHED_OK" } else { "FINISHED_WITH_ERRORS" }
"$state pid=$PID ended=$(Get-Date -Format o) rc=$rc" | Out-File -Encoding utf8 $status
exit $rc
