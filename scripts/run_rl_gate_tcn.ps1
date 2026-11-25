<#
Feature-group gates x short history (configs/rl_gate_tcn_v1.json): round 1, decision, round 2 (only if the rule
selects a variant), table. Resumable (finished runs are skipped).
  scripts\run_rl_gate_tcn.ps1 [-From freeze|round1|decide|round2|table]
Two worker processes (10 simulator threads, 48 % of the GPU memory each). Data stay on D:.
#>
param([string]$From = "freeze")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\gate_tcn_v1\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$stages = @("freeze", "round1", "decide", "round2", "table")
$start = [array]::IndexOf($stages, $From)
if ($start -lt 0) { throw "unknown stage $From" }
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
function One([string]$name, [string[]]$a) {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$name-$(Stamp).log"
  & $py -m trilevel_v1.rl.gate_tcn @a *> $log
  if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE), see $log" }
}
function Two([string]$name, [string]$cmd) {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $p0 = Start-Process -FilePath $py -ArgumentList @("-m", "trilevel_v1.rl.gate_tcn", $cmd, "--worker", "0/2") -NoNewWindow `
        -PassThru -RedirectStandardOutput "$logd\$name-w0-$s.log" -RedirectStandardError "$logd\$name-w0-$s.err"
  $null = $p0.Handle   # PowerShell 5.1: without a cached handle ExitCode stays empty after exit
  Start-Sleep -Seconds 20
  $p1 = Start-Process -FilePath $py -ArgumentList @("-m", "trilevel_v1.rl.gate_tcn", $cmd, "--worker", "1/2") -NoNewWindow `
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
    "round1" { Two "round1" "round1" }
    "decide" { One "decide" @("decide") }
    "round2" { Two "round2" "round2" }
    "table"  { One "table" @("table") }
  }
}
Write-Output "[$(Stamp)] done"
