<#
t136 -> PPO A/B pilot on the continuous action space (configs/rl_t136_ppo_cont_v1.json), worktree TrilevelOptTrader-rlc.
  scripts\run_rl_t136_ppo_cont.ps1 -Stage check|freeze|train|report [-Only grid,logprob]
train: two worker processes (10 simulator threads, 48 % of the GPU memory each), machine kept awake until both exit.
hlsim of this worktree: .cache\pylib (built by -Stage build); python = the rl worktree's .venv-rl (packages only).
#>
param([Parameter(Mandatory = $true)][string]$Stage, [string]$Only = "")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\.cache\pylib;$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\..\TrilevelOptTrader-rl\.venv-rl\Scripts\python.exe"
$logd = "$wt\data\rl\runs\t136_ppo_cont_v1\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
Write-Output "[$(Stamp)] stage $Stage"
if ($Stage -eq "build") {
  $env:RUSTUP_HOME = "D:\Tools\rust\rustup"; $env:CARGO_HOME = "D:\Tools\rust\cargo"; $env:Path = "D:\Tools\rust\cargo\bin;$env:Path"
  $env:CARGO_TARGET_DIR = "$wt\.cache\cargo-target"
  Push-Location rust\hlsim
  cargo test --no-default-features --release; if ($LASTEXITCODE) { throw "cargo test failed" }
  & "$wt\..\TrilevelOptTrader-rl\.venv-rl\Scripts\maturin.exe" build --release -i $py -o "$wt\.cache\wheels"; if ($LASTEXITCODE) { throw "maturin failed" }
  Pop-Location
  $whl = Get-ChildItem "$wt\.cache\wheels\*.whl" | Sort-Object LastWriteTime | Select-Object -Last 1
  Remove-Item -Recurse -Force "$wt\.cache\pylib" -ErrorAction SilentlyContinue
  New-Item -ItemType Directory -Force "$wt\.cache\pylib" | Out-Null
  Copy-Item $whl.FullName "$wt\.cache\pylib\h.zip"; Expand-Archive "$wt\.cache\pylib\h.zip" "$wt\.cache\pylib" -Force; Remove-Item "$wt\.cache\pylib\h.zip"
} elseif ($Stage -eq "train") {
  $env:HPO_THREADS = "10"; $env:HPO_GPU_FRACTION = "0.48"
  $s = Stamp
  $ps = @()
  foreach ($w in 0, 1) {
    $p = Start-Process -FilePath $py -ArgumentList @("-u", "-m", "trilevel_v1.rl.t136_ppo_cont", "train", "--worker", "$w/2") `
         -NoNewWindow -PassThru -RedirectStandardOutput "$logd\train-w$w-$s.log" -RedirectStandardError "$logd\train-w$w-$s.err"
    $null = $p.Handle
    $ps += $p
    if ($w -eq 0) { Start-Sleep -Seconds 30 }
  }
  while (($ps | Where-Object { -not $_.HasExited }).Count -gt 0) {
    [void][W.P]::SetThreadExecutionState([uint32]"0x80000001")
    Start-Sleep -Seconds 30
  }
  [void][W.P]::SetThreadExecutionState([uint32]"0x80000000")
  if ($ps[0].ExitCode -ne 0 -or $ps[1].ExitCode -ne 0) { throw "train failed (exit $($ps[0].ExitCode) / $($ps[1].ExitCode))" }
} else {
  $env:HPO_THREADS = "14"; Remove-Item Env:HPO_GPU_FRACTION -ErrorAction SilentlyContinue
  $log = "$logd\$Stage-$(Stamp).log"
  $a = @("-u", "-m", "trilevel_v1.rl.t136_ppo_cont", $Stage); if ($Only) { $a += @("--only", $Only) }
  $ErrorActionPreference = "Continue"
  & $py @a *> $log
  $code = $LASTEXITCODE
  $ErrorActionPreference = "Stop"
  Get-Content $log -Tail 30
  if ($code -ne 0) { throw "$Stage failed (exit $code), see $log" }
}
Write-Output "[$(Stamp)] done $Stage"
