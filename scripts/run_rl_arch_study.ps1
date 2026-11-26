<#
Architecture selection study (configs/rl_arch_study_v1.json). Resumable: finished runs are skipped.
  scripts\run_rl_arch_study.ps1 -Stage oracle|stats|pilot|screen|check|ownstate|ppo1|ppofinal|table [-Names a,b,...]
Imitation stages run in one process (8 GB card); PPO stages in two worker processes (10 simulator threads, 48 % of
the GPU memory each). Data and temporary files stay on D: (worktree data\rl).
#>
param([Parameter(Mandatory = $true)][string]$Stage, [string]$Names = "")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\arch_study_v1\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
function One([string]$name, [string]$mod, [string[]]$a) {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$name-$(Stamp).log"
  $ErrorActionPreference = "Continue"
  & $py -u -m $mod @a *> $log
  $code = $LASTEXITCODE
  $ErrorActionPreference = "Stop"
  if ($code -ne 0) { throw "$name failed (exit $code), see $log" }
}
function Two([string]$name, [string]$cmd) {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $p0 = Start-Process -FilePath $py -ArgumentList @("-u", "-m", "trilevel_v1.rl.arch_ppo", $cmd, "--worker", "0/2") `
        -NoNewWindow -PassThru -RedirectStandardOutput "$logd\$name-w0-$s.log" -RedirectStandardError "$logd\$name-w0-$s.err"
  $null = $p0.Handle   # PowerShell 5.1: without a cached handle ExitCode stays empty after exit
  Start-Sleep -Seconds 30
  $p1 = Start-Process -FilePath $py -ArgumentList @("-u", "-m", "trilevel_v1.rl.arch_ppo", $cmd, "--worker", "1/2") `
        -NoNewWindow -PassThru -RedirectStandardOutput "$logd\$name-w1-$s.log" -RedirectStandardError "$logd\$name-w1-$s.err"
  $null = $p1.Handle
  $p0.WaitForExit(); $p1.WaitForExit()
  if ($p0.ExitCode -ne 0 -or $p1.ExitCode -ne 0) { throw "$name failed (exit $($p0.ExitCode) / $($p1.ExitCode))" }
}
Write-Output "[$(Stamp)] stage $Stage"
switch ($Stage) {
  "oracle"   { One "oracle" "trilevel_v1.rl.arch_oracle" @("solve") }
  "stats"    { One "stats" "trilevel_v1.rl.arch_imit" @("stats") }
  "pilot"    { One "pilot" "trilevel_v1.rl.arch_imit" @("pilot") }
  "screen"   { One "screen" "trilevel_v1.rl.arch_imit" @("screen") }
  "check"    { One "check" "trilevel_v1.rl.arch_imit" @("check", "--names", $Names) }
  "ownstate" { One "ownstate" "trilevel_v1.rl.arch_imit" @("ownstate", "--names", $Names) }
  "ppo1"     { Two "ppo1" "stage1" }
  "ppofinal" { Two "ppofinal" "final" }
  "table"    { One "table" "trilevel_v1.rl.arch_ppo" @("table") }
  default    { throw "unknown stage $Stage" }
}
Write-Output "[$(Stamp)] done"
