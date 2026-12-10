<#
A/B pilot t136 -> PPO (configs/rl_t136_ppo_pilot_v1.json). Resumable: finished runs / replays are skipped.
  scripts\run_rl_t136_ppo.ps1 -Stage vectors|check|freeze|train|report
train: two worker processes (10 simulator threads, 48 % of the GPU memory each); the launcher keeps the machine awake
(SetThreadExecutionState) until both exit. Data and temporary files stay on D: (worktree data\rl).
#>
param([Parameter(Mandatory = $true)][string]$Stage)
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\t136_ppo_pilot_v1\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
Write-Output "[$(Stamp)] stage $Stage"
if ($Stage -eq "train") {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $ps = @()
  foreach ($w in 0, 1) {
    $p = Start-Process -FilePath $py -ArgumentList @("-u", "-m", "trilevel_v1.rl.t136_ppo", "train", "--worker", "$w/2") `
         -NoNewWindow -PassThru -RedirectStandardOutput "$logd\train-w$w-$s.log" -RedirectStandardError "$logd\train-w$w-$s.err"
    $null = $p.Handle
    $ps += $p
    if ($w -eq 0) { Start-Sleep -Seconds 30 }
  }
  while (($ps | Where-Object { -not $_.HasExited }).Count -gt 0) {
    [void][W.P]::SetThreadExecutionState([uint32]"0x80000001")   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    Start-Sleep -Seconds 30
  }
  [void][W.P]::SetThreadExecutionState([uint32]"0x80000000")
  if ($ps[0].ExitCode -ne 0 -or $ps[1].ExitCode -ne 0) { throw "train failed (exit $($ps[0].ExitCode) / $($ps[1].ExitCode))" }
} else {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$Stage-$(Stamp).log"
  $ErrorActionPreference = "Continue"
  & $py -u -m trilevel_v1.rl.t136_ppo $Stage *> $log
  $code = $LASTEXITCODE
  $ErrorActionPreference = "Stop"
  if ($code -ne 0) { throw "$Stage failed (exit $code), see $log" }
}
Write-Output "[$(Stamp)] done $Stage"
