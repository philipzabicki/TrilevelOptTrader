<#
Second meta-learned reward pilot (configs/rl_meta_reward_v2.json): hold-first check of the pilot-1 policies, plan
freeze (MIX stretch list and classes), DeltaE initialisation, meta JAN and MIX (two processes), DeltaE control,
checkpoint evaluation on both outer pools, frozen networks, transfer (Feb / Apr / May / June x seeds 37 / 38, 6 M,
2 workers), hold-first replays and baselines, table. Resumable (finished stages / runs are skipped).
  scripts\run_rl_meta_reward_v2.ps1 [-From hold-first-v1|freeze|init|meta|control|ckeval|freeze-nets|transfer|replay|table]
Data, temporary files and logs stay on D:.
#>
param([string]$From = "hold-first-v1")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$mod = "trilevel_v1.rl.meta_reward_v2"
$logd = "$wt\data\rl\runs\meta_reward_v2\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$stages = @("hold-first-v1", "freeze", "init", "meta", "control", "ckeval", "freeze-nets", "transfer", "replay", "table")
$start = [array]::IndexOf($stages, $From)
if ($start -lt 0) { throw "unknown stage $From" }
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
function One([string]$name) {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$name-$(Stamp).log"
  # stderr warnings of the child (e.g. torch UserWarning) must not stop the stage: the exit code decides
  $ErrorActionPreference = "Continue"
  & $py -m $mod $name *> $log
  $ErrorActionPreference = "Stop"
  if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE), see $log" }
}
function Two([string]$name, [string[]]$a0, [string[]]$a1) {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $p0 = Start-Process -FilePath $py -ArgumentList (@("-m", $mod, $name) + $a0) -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logd\$name-w0-$s.log" -RedirectStandardError "$logd\$name-w0-$s.err"
  $null = $p0.Handle
  Start-Sleep -Seconds 20
  $p1 = Start-Process -FilePath $py -ArgumentList (@("-m", $mod, $name) + $a1) -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logd\$name-w1-$s.log" -RedirectStandardError "$logd\$name-w1-$s.err"
  $null = $p1.Handle
  $p0.WaitForExit(); $p1.WaitForExit()
  if ($p0.ExitCode -ne 0 -or $p1.ExitCode -ne 0) { throw "$name failed (exit $($p0.ExitCode) / $($p1.ExitCode))" }
}
for ($i = $start; $i -lt $stages.Count; $i++) {
  $st = $stages[$i]
  Write-Output "[$(Stamp)] stage $st"
  if ($st -eq "meta") { Two $st @("--cond", "jan") @("--cond", "mix") }
  elseif ($st -in @("ckeval", "transfer", "replay")) { Two $st @("--worker", "0/2") @("--worker", "1/2") }
  else { One $st }
}
Write-Output "[$(Stamp)] done"
