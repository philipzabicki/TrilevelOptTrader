<#
New MLP HPO with the closed-position score: v4 trials 73, 44, 58 (enqueued, outside the budget) + 25 random + 75 TPE (n_startup_trials=0), 3 seeds each, constraint >= 1 close per seed (configs/rl_mlp_oracle_v5.json). Resumable: finished seeds are skipped.
  scripts\run_rl_mlp_oracle5.ps1 -Stage counts|study|report
Targets are read (sha-checked) from the TrilevelOptTrader-mlp worktree (rl_mlp_oracle_v1), the v3 recipe from TrilevelOptTrader-mlp3, the v4 ledger (start parameters) from TrilevelOptTrader-mlp4; features2 and .venv-rl from
the TrilevelOptTrader-rl worktree. Outputs: data\rl\runs\mlp_oracle_v5 of this worktree.
#>
param([Parameter(Mandatory = $true)][string]$Stage)
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$py = Join-Path (Split-Path -Parent $wt) "TrilevelOptTrader-rl\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\mlp_oracle_v5\logs"
New-Item -ItemType Directory -Force $logd, $env:TMP | Out-Null
$log = "$logd\$Stage-$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')).log"
Write-Output "$Stage -> $log"
$ErrorActionPreference = "Continue"
& $py -u -m trilevel_v1.rl.mlp_oracle5 $Stage *> $log
if ($LASTEXITCODE -ne 0) { throw "$Stage failed (exit $LASTEXITCODE), see $log" }
