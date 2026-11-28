<#
New MLP HPO on the t68 targets (configs/rl_mlp_oracle_v3.json). Resumable: finished runs are skipped.
  scripts\run_rl_mlp_oracle3.ps1 -Stage counts|check|study|finalists|final|holdout|all
Targets are read (sha-checked) from the TrilevelOptTrader-mlp worktree (rl_mlp_oracle_v1), the v2 recipe / reference from TrilevelOptTrader-mlp2; features2 and .venv-rl from
the TrilevelOptTrader-rl worktree. Outputs: data\rl\runs\mlp_oracle_v3 of this worktree.
#>
param([Parameter(Mandatory = $true)][string]$Stage)
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$py = Join-Path (Split-Path -Parent $wt) "TrilevelOptTrader-rl\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\mlp_oracle_v3\logs"
New-Item -ItemType Directory -Force $logd, $env:TMP | Out-Null
$log = "$logd\$Stage-$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')).log"
Write-Output "$Stage -> $log"
$ErrorActionPreference = "Continue"
& $py -u -m trilevel_v1.rl.mlp_oracle3 $Stage *> $log
if ($LASTEXITCODE -ne 0) { throw "$Stage failed (exit $LASTEXITCODE), see $log" }
