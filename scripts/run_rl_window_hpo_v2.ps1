<#
Reduced-budget window campaign (configs/rl_window_hpo_v2.json): every stage in order, resumable.
  scripts\run_rl_window_hpo_v2.ps1 [-From screen|promote|finalists|adverse|dense|final|holdout|report]
Two worker processes (10 simulator threads, 48 % of the GPU memory each) for independent runs. Data stay on D:.
#>
param([string]$From = "freeze")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\window_hpo_v1\v2\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$stages = @("freeze", "v1evals", "screen", "promote", "finalists", "adverse", "dense", "final", "holdout", "report")
$start = [array]::IndexOf($stages, $From)
if ($start -lt 0) { throw "unknown stage $From" }
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
function One([string]$name, [string[]]$a) {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$name-$(Stamp).log"
  & $py -m trilevel_v1.rl.hpo_v2 @a *> $log
  if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE), see $log" }
}
function Two([string]$name, [string]$cmd) {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $p0 = Start-Process -FilePath $py -ArgumentList @("-m", "trilevel_v1.rl.hpo_v2", $cmd, "--worker", "0/2") -NoNewWindow `
        -PassThru -RedirectStandardOutput "$logd\$name-w0-$s.log" -RedirectStandardError "$logd\$name-w0-$s.err"
  Start-Sleep -Seconds 20
  $p1 = Start-Process -FilePath $py -ArgumentList @("-m", "trilevel_v1.rl.hpo_v2", $cmd, "--worker", "1/2") -NoNewWindow `
        -PassThru -RedirectStandardOutput "$logd\$name-w1-$s.log" -RedirectStandardError "$logd\$name-w1-$s.err"
  $p0.WaitForExit(); $p1.WaitForExit()
  if ($p0.ExitCode -ne 0 -or $p1.ExitCode -ne 0) { throw "$name failed (exit $($p0.ExitCode) / $($p1.ExitCode))" }
}
for ($i = $start; $i -lt $stages.Count; $i++) {
  $st = $stages[$i]
  Write-Output "[$(Stamp)] stage $st"
  switch ($st) {
    "freeze"    { One "freeze" @("freeze") }
    "v1evals"   { One "v1-evals" @("v1-evals") }
    "screen"    { Two "screen" "screen" }
    "promote"   { One "promote-select" @("select"); Two "promote" "promote" }
    "finalists" { Two "finalists" "finalists" }
    "adverse"   { One "adverse" @("adverse") }
    "dense"     { One "dense" @("dense") }
    "final"     { Two "final" "final" }
    "holdout"   { One "holdout" @("holdout") }
    "report"    { One "report" @("report") }
  }
}
Write-Output "[$(Stamp)] done"
