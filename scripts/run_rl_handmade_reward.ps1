<#
Hand-made reward pilot (configs/rl_handmade_reward_pilot_v1.json): plan freeze with the control reuse checks, smoke
through the runner, 24 candidate trainings (+ one DeltaE rerun check, 2 workers), condition-B evaluation of FLAT,
DeltaE and the three candidates (2 workers), table. Resumable (finished runs / evaluations are skipped).
  scripts\run_rl_handmade_reward.ps1 [-From freeze|smoke|train|eval|table] [-Only <stage>]
Data, temporary files and logs stay on D:.
#>
param([string]$From = "freeze", [string]$Only = "")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$mod = "trilevel_v1.rl.handmade_reward"
$logd = "$wt\data\rl\runs\handmade_reward_pilot_v1\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$stages = @("freeze", "smoke", "train", "eval", "table")
$start = [array]::IndexOf($stages, $From)
if ($start -lt 0) { throw "unknown stage $From" }
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
function One([string]$name) {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$name-$(Stamp).log"
  $ErrorActionPreference = "Continue"
  & $py -m $mod $name *> $log
  $ErrorActionPreference = "Stop"
  if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE), see $log" }
}
function Two([string]$name) {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $p0 = Start-Process -FilePath $py -ArgumentList @("-m", $mod, $name, "--worker", "0/2") -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logd\$name-w0-$s.log" -RedirectStandardError "$logd\$name-w0-$s.err"
  $null = $p0.Handle
  Start-Sleep -Seconds 20
  $p1 = Start-Process -FilePath $py -ArgumentList @("-m", $mod, $name, "--worker", "1/2") -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logd\$name-w1-$s.log" -RedirectStandardError "$logd\$name-w1-$s.err"
  $null = $p1.Handle
  $p0.WaitForExit(); $p1.WaitForExit()
  if ($p0.ExitCode -ne 0 -or $p1.ExitCode -ne 0) { throw "$name failed (exit $($p0.ExitCode) / $($p1.ExitCode))" }
}
for ($i = $start; $i -lt $stages.Count; $i++) {
  $st = $stages[$i]
  if ($Only -and $st -ne $Only) { continue }
  Write-Output "[$(Stamp)] stage $st"
  if ($st -in @("train", "eval")) { Two $st } else { One $st }
}
Write-Output "[$(Stamp)] done"
