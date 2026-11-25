<#
s00 repeatability and budget (configs/rl_s00_budget_v1.json): freeze, the four budget runs (2 workers), decision,
extension to 196 iterations only if the rule says so, otherwise (control-rev) s00 6 M re-evaluated with reversal
counts and (actions) the target-exposure variant from scratch to 6 M; table. Resumable (finished checkpoints are skipped).
  scripts\run_rl_s00_budget.ps1 [-From freeze|budget|decide|extend|control-rev|actions|table]
Data, temporary files and logs stay on D:.
#>
param([string]$From = "freeze")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$mod = "trilevel_v1.rl.s00_budget"
$logd = "$wt\data\rl\runs\s00_budget_v1\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$stages = @("freeze", "budget", "decide", "extend", "control-rev", "actions", "table")
$start = [array]::IndexOf($stages, $From)
if ($start -lt 0) { throw "unknown stage $From" }
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
function One([string]$name, [string[]]$a) {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$name-$(Stamp).log"
  & $py -m $mod @a *> $log
  if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE), see $log" }
}
function Two([string]$name, [string]$cmd) {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $p0 = Start-Process -FilePath $py -ArgumentList @("-m", $mod, $cmd, "--worker", "0/2") -NoNewWindow `
        -PassThru -RedirectStandardOutput "$logd\$name-w0-$s.log" -RedirectStandardError "$logd\$name-w0-$s.err"
  $null = $p0.Handle
  Start-Sleep -Seconds 20
  $p1 = Start-Process -FilePath $py -ArgumentList @("-m", $mod, $cmd, "--worker", "1/2") -NoNewWindow `
        -PassThru -RedirectStandardOutput "$logd\$name-w1-$s.log" -RedirectStandardError "$logd\$name-w1-$s.err"
  $null = $p1.Handle
  $p0.WaitForExit(); $p1.WaitForExit()
  if ($p0.ExitCode -ne 0 -or $p1.ExitCode -ne 0) { throw "$name failed (exit $($p0.ExitCode) / $($p1.ExitCode))" }
}
for ($i = $start; $i -lt $stages.Count; $i++) {
  $st = $stages[$i]
  Write-Output "[$(Stamp)] stage $st"
  switch ($st) {
    "freeze" { One "freeze" @("freeze") }
    "budget" { Two "budget" "budget" }
    "decide" { One "decide" @("decide") }
    "extend" { Two "extend" "extend" }
    "control-rev" { One "control-rev" @("control-rev") }
    "actions" { Two "actions" "actions" }
    "table"  { One "table" @("table") }
  }
}
Write-Output "[$(Stamp)] done"
