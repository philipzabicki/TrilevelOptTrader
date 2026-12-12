<#
Local PPO study on t136 signals (configs/rl_ppo_study_v1.json), worktree TrilevelOptTrader-rlp.
  scripts\run_rl_ppo_study.ps1 -Stage build      # cargo test + hlsim wheel into .cache\pylib
  scripts\run_rl_ppo_study.ps1 -Stage checks     # checks before the study (checks.json)
  scripts\run_rl_ppo_study.ps1 -Stage bench      # light / heavy timing (bench.json)
  scripts\run_rl_ppo_study.ps1 -Stage plan       # freeze plan.json
  scripts\run_rl_ppo_study.ps1 -Stage run [-Workers 3]   # detached workers + keep-awake helper; resumable
  scripts\run_rl_ppo_study.ps1 -Stage status [-Json]
  scripts\run_rl_ppo_study.ps1 -Stage report
python = the rl worktree's .venv-rl (packages only); hlsim of this worktree.
#>
param([Parameter(Mandatory = $true)][string]$Stage, [int]$Workers = 3, [switch]$Json)
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\.cache\pylib;$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\..\TrilevelOptTrader-rl\.venv-rl\Scripts\python.exe"
$run = "$wt\data\rl\runs\ppo_study_v1"
$logd = "$run\logs"
New-Item -ItemType Directory -Force $logd | Out-Null
function Stamp { (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ") }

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
  return
}
if ($Stage -eq "status") {
  $a = @("-m", "trilevel_v1.rl.ppo_study", "status"); if ($Json) { $a += "--json" }
  & $py @a
  return
}
if ($Stage -eq "run") {
  $s = Stamp
  $env:PPO_GPU_FRACTION = [string]([math]::Round(0.92 / $Workers, 3))
  $env:PPO_ENGINE_THREADS = [string]([math]::Max(4, [math]::Floor(18 / $Workers)))
  $env:PPO_TORCH_THREADS = "2"
  $pids = @()
  for ($w = 0; $w -lt $Workers; $w++) {
    $p = Start-Process -FilePath $py -ArgumentList @("-u", "-m", "trilevel_v1.rl.ppo_study", "worker", "--id", "w$w") `
      -RedirectStandardOutput "$logd\w$w-$s.log" -RedirectStandardError "$logd\w$w-$s.err" -WindowStyle Hidden -PassThru
    $pids += $p.Id
  }
  # keep the machine awake while any worker lives (SetThreadExecutionState ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
  $ka = @"
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'
while (`$true) { [void][W.P]::SetThreadExecutionState([uint32]'0x80000001'); if (-not (Get-Process -Id $($pids -join ',') -ErrorAction SilentlyContinue)) { break }; Start-Sleep 30 }
[void][W.P]::SetThreadExecutionState([uint32]'0x80000000')
"@
  $kaf = "$logd\keepawake-$s.ps1"; Set-Content -Path $kaf -Value $ka -Encoding utf8
  $k = Start-Process -FilePath powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $kaf) -WindowStyle Hidden -PassThru
  @{ started_utc = $s; workers = $pids; keepawake = $k.Id; gpu_fraction = $env:PPO_GPU_FRACTION; engine_threads = $env:PPO_ENGINE_THREADS } |
    ConvertTo-Json | Set-Content "$run\launch-$s.json" -Encoding utf8
  Write-Output "[$s] started workers $($pids -join ', '), keep-awake $($k.Id); logs $logd"
  return
}
$mods = @{ checks = @("-m", "trilevel_v1.rl.ppo_checks"); bench = @("-m", "trilevel_v1.rl.ppo_study", "bench");
           plan = @("-m", "trilevel_v1.rl.ppo_study", "plan"); report = @("-m", "trilevel_v1.rl.ppo_report") }
if (-not $mods.ContainsKey($Stage)) { throw "unknown stage $Stage" }
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][W.P]::SetThreadExecutionState([uint32]"0x80000001")
$log = "$logd\$Stage-$(Stamp).log"
$ErrorActionPreference = "Continue"
& $py -u @($mods[$Stage]) *> $log
$code = $LASTEXITCODE
$ErrorActionPreference = "Stop"
[void][W.P]::SetThreadExecutionState([uint32]"0x80000000")
Get-Content $log -Tail 30
if ($code -ne 0) { throw "$Stage failed (exit $code), see $log" }
