<#
Window x architecture PPO study (configs/rl_window_hpo_v1.json): runs every remaining stage in order, resumable.

  scripts\run_rl_window_hpo.ps1                 # all stages after `freeze` (skips finished work)
  scripts\run_rl_window_hpo.ps1 -From runoff    # start at a stage: screening | runoff | robustness | dense | final | holdout | report

Preparation (once): python -m trilevel_v1.rl.features2 rank / build ; python -m trilevel_v1.rl.hpo fragments ;
python -m trilevel_v1.rl.hpo freeze --bench reports\rl_window_hpo_v1\bench.json
Two worker processes run the startup configurations, the runoff and the final seeds (10 simulator threads and 48 %
of the GPU memory each); TPE trials, robustness, dense days, holdout and report run in one process.
All data stay on D: (TMP / TEMP point into data\rl\tmp).
#>
param([string]$From = "screening")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\window_hpo_v1\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$stages = @("screening", "runoff", "robustness", "dense", "final", "holdout", "report")
$start = [array]::IndexOf($stages, $From)
if ($start -lt 0) { throw "unknown stage $From" }

function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
function One([string]$name, [string[]]$a) {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$name-$(Stamp).log"
  & $py -m trilevel_v1.rl.hpo @a *> $log
  if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE), see $log" }
}
function Two([string]$name, [string[]]$a0, [string[]]$a1) {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $p0 = Start-Process -FilePath $py -ArgumentList (@("-m", "trilevel_v1.rl.hpo") + $a0) -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logd\$name-w0-$s.log" -RedirectStandardError "$logd\$name-w0-$s.err"
  Start-Sleep -Seconds 20
  $p1 = Start-Process -FilePath $py -ArgumentList (@("-m", "trilevel_v1.rl.hpo") + $a1) -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logd\$name-w1-$s.log" -RedirectStandardError "$logd\$name-w1-$s.err"
  $p0.WaitForExit(); $p1.WaitForExit()
  if ($p0.ExitCode -ne 0 -or $p1.ExitCode -ne 0) { throw "$name failed (exit $($p0.ExitCode) / $($p1.ExitCode))" }
}

for ($i = $start; $i -lt $stages.Count; $i++) {
  $st = $stages[$i]
  Write-Output "[$(Stamp)] stage $st"
  switch ($st) {
    "screening" { Two "startup" @("screening", "--startup-only", "0/2") @("screening", "--startup-only", "1/2")
                  One "screening-tpe" @("screening") }
    "runoff"    { One "runoff-select" @("runoff", "--select-only")
                  Two "runoff" @("runoff", "--worker", "0/2") @("runoff", "--worker", "1/2") }
    "robustness" { One "robustness" @("robustness") }
    "dense"     { One "dense-days" @("dense-days") }
    "final"     { Two "final" @("final", "--worker", "0/2") @("final", "--worker", "1/2") }
    "holdout"   { One "holdout" @("holdout") }
    "report"    { One "report" @("report") }
  }
}
Write-Output "[$(Stamp)] done"
