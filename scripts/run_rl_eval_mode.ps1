<#
Evaluation-mode diagnosis of the pilot-2 frozen policies (configs/rl_eval_mode_v1.json): plan, 24 agents x conditions
A / B / C / D (2 workers), table. Resumable (finished agents are skipped). No training.
  scripts\run_rl_eval_mode.ps1 [-From plan|run|table]
Data, temporary files and logs stay on D:.
#>
param([string]$From = "plan")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\.venv-rl\Scripts\python.exe"
$mod = "trilevel_v1.rl.eval_mode"
$logd = "$wt\data\rl\runs\eval_mode_v1\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
$stages = @("plan", "run", "table")
$start = [array]::IndexOf($stages, $From)
if ($start -lt 0) { throw "unknown stage $From" }
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
for ($i = $start; $i -lt $stages.Count; $i++) {
  $st = $stages[$i]
  Write-Output "[$(Stamp)] stage $st"
  if ($st -eq "run") {
    $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
    $s = Stamp
    $ps = foreach ($w in 0, 1) {
      $p = Start-Process -FilePath $py -ArgumentList @("-m", $mod, "run", "--worker", "$w/2") -NoNewWindow -PassThru `
           -RedirectStandardOutput "$logd\run-w$w-$s.log" -RedirectStandardError "$logd\run-w$w-$s.err"
      $null = $p.Handle; $p
    }
    foreach ($p in $ps) { $p.WaitForExit() }
    foreach ($p in $ps) { if ($p.ExitCode -ne 0) { throw "run failed (exit $($p.ExitCode))" } }
  } else {
    $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
    $log = "$logd\$st-$(Stamp).log"
    $ErrorActionPreference = "Continue"
    & $py -m $mod $st *> $log
    $ErrorActionPreference = "Stop"
    if ($LASTEXITCODE -ne 0) { throw "$st failed (exit $LASTEXITCODE), see $log" }
  }
}
Write-Output "[$(Stamp)] done"
