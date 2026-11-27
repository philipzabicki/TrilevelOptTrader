<#
MLP study of Oracle position imitation (configs/rl_mlp_oracle_v1.json). Resumable: finished blocks / trials are skipped.
  scripts\run_rl_mlp_oracle.ps1 -Stage targets|pilot|study|finalists|final|holdout|all
"all" = study -> finalists -> final -> holdout. One process (8 GB card). Data stay on D: (worktree data\rl);
features2 is read from the TrilevelOptTrader-rl worktree, the Python environment is its .venv-rl.
#>
param([Parameter(Mandatory = $true)][string]$Stage)
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$py = Join-Path (Split-Path -Parent $wt) "TrilevelOptTrader-rl\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\mlp_oracle_v1\logs"
New-Item -ItemType Directory -Force $logd, $env:TMP | Out-Null
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
function One([string]$cmd) {
  $log = "$logd\$cmd-$(Stamp).log"
  Write-Output "[$(Stamp)] $cmd -> $log"
  $ErrorActionPreference = "Continue"
  & $py -u -m trilevel_v1.rl.mlp_oracle $cmd *> $log
  $code = $LASTEXITCODE
  $ErrorActionPreference = "Stop"
  if ($code -ne 0) { throw "$cmd failed (exit $code), see $log" }
}
if ($Stage -eq "all") { foreach ($s in "study", "finalists", "final", "holdout") { One $s } } else { One $Stage }
Write-Output "[$(Stamp)] done $Stage"
