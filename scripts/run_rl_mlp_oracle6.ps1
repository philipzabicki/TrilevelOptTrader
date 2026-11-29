<#
MLP HPO v6 (configs/rl_mlp_oracle_v6.json): early stopping on July, adaptive clipping in the space, monthly replays
Aug / Sep / Oct 2026 with the zero-close rejection rule; v5 trials 0, 80, 96 (enqueued, outside the budget)
+ 25 random + 75 TPE. Resumable: complete trainings / replays and stored rejections are reused.
  scripts\run_rl_mlp_oracle6.ps1 -Stage counts|check|study|report|extcheck|extend|tcn|tcnreport
extend = TPE continuation of the same study after trial 102 until the deadline fixed once in
data\rl\runs\mlp_oracle_v6\extension.json (12 h from the first extend call; a restart keeps it); extcheck = deadline /
resume check on a copy of the database (checks\extension). tcn / tcnreport = TCN diagnosis (mlp_oracle6_tcn, outside
Optuna, outputs data\rl\runs\mlp_oracle_v6_tcn).
check = launcher-path checks in data\rl\runs\mlp_oracle_v6\checks (own Optuna databases); study refuses to start
without them. Targets from TrilevelOptTrader-mlp (v1), v5 ledger (start parameters) from TrilevelOptTrader-mlp5;
features2 and .venv-rl from the TrilevelOptTrader-rl worktree. Outputs: data\rl\runs\mlp_oracle_v6 of this worktree.
#>
param([Parameter(Mandatory = $true)][string]$Stage)
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$py = Join-Path (Split-Path -Parent $wt) "TrilevelOptTrader-rl\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\mlp_oracle_v6\logs"
New-Item -ItemType Directory -Force $logd, $env:TMP | Out-Null
$log = "$logd\$Stage-$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')).log"
Write-Output "$Stage -> $log"
$ErrorActionPreference = "Continue"
if ($Stage -eq "tcn") { & $py -u -m trilevel_v1.rl.mlp_oracle6_tcn run *> $log }
elseif ($Stage -eq "tcnreport") { & $py -u -m trilevel_v1.rl.mlp_oracle6_tcn report *> $log }
else { & $py -u -m trilevel_v1.rl.mlp_oracle6 $Stage *> $log }
if ($LASTEXITCODE -ne 0) { throw "$Stage failed (exit $LASTEXITCODE), see $log" }
