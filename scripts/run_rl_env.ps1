<#
.SYNOPSIS
  rl_env_v1 (Hyperliquid BTC-PERP RL environment): build, validate, benchmark, train, replay.
.DESCRIPTION
  Everything is written under the worktree (D:). Requires: Rust GNU toolchain (D:\Tools\rust), venv .venv-rl,
  AWS profile `hyperliquid-agent` only for -Download (requester-pays S3).
  The smoke config holds TEST-ONLY values (configs/rl_env_smoke_v1.json, status test_only_not_agreed).
.EXAMPLE
  scripts\run_rl_env.ps1 -Build -Download -Fragment -All
#>
param(
  [switch]$Build, [switch]$Download, [switch]$Fragment, [switch]$Validate, [switch]$RustTests, [switch]$PyTests,
  [switch]$Rollout, [switch]$Bench, [switch]$Train, [switch]$Replay, [switch]$All,
  [switch]$Features, [switch]$Tardis, [switch]$CompareL2,
  [string]$Start = "2026-07-01T00:00", [string]$End = "2026-07-02T00:00", [string]$Name = "btc_20260701",
  [string]$Config = "configs/rl_env_smoke_v1.json", [int]$Threads = 14, [int]$Batch = 1024, [int]$Seed = 37,
  [int]$Iterations = 20
)
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:RUSTUP_HOME = "D:\Tools\rust\rustup"; $env:CARGO_HOME = "D:\Tools\rust\cargo"
$env:Path = "D:\Tools\rust\cargo\bin;$env:Path"
$env:CARGO_TARGET_DIR = "$wt\.cache\cargo-target"; $env:VIRTUAL_ENV = "$wt\.venv-rl"
$env:TMP = "$wt\.cache\tmp"; $env:TEMP = $env:TMP; $env:PIP_CACHE_DIR = "$wt\.cache\pip"
$env:PYTHONPATH = "$wt\src"; $env:PYTHONIOENCODING = "utf-8"
if (-not $env:HLHIST_DATA) { $env:HLHIST_DATA = (Resolve-Path "$wt\..\TrilevelOptTrader\data\hyperliquid").Path }
New-Item -ItemType Directory -Force $env:TMP | Out-Null
$py = "$wt\.venv-rl\Scripts\python.exe"
$runs = "data/rl/runs"
function Step($label, [scriptblock]$b) { Write-Host "== $label"; & $b; if ($LASTEXITCODE) { throw "$label failed ($LASTEXITCODE)" } }

if ($Build -or $All) { Step "build hlsim" { Push-Location rust\hlsim; & "$wt\.venv-rl\Scripts\maturin.exe" develop --release; Pop-Location } }
if ($Download) { Step "download l2Book" { & $py -m trilevel_v1.rl.data download --start $Start --end $End } }
if ($Fragment) { Step "build fragment" { & $py -m trilevel_v1.rl.data build --start $Start --end $End --name $Name } }
if ($Validate -or $All) { Step "historical L2 replay vs snapshots" { & $py -m trilevel_v1.rl.validate_book --fragment $Name --levels 5 } }
if ($RustTests -or $All) { Step "engine execution tests" { Push-Location rust\hlsim; cargo test --no-default-features --release; Pop-Location } }
if ($PyTests -or $All) { Step "python tests" { & $py -m pytest tests/test_rl_env.py tests/test_perf_policy.py -q -p no:cacheprovider --basetemp=.cache\pytest } }
if ($Rollout -or $All) { Step "batched rollout (random policy)" {
  & $py -m trilevel_v1.rl.rollout --config $Config --fragment $Name --batch 64 --threads 8 --seed $Seed --episodes-per-env 2 --record 0,5 --policy random --out "$runs/rollout_random_s$Seed" } }
if ($Bench -or $All) { Step "environment benchmark" {
  & $py -m trilevel_v1.rl.bench --config $Config --fragment $Name --batches 1,64,256,1024,4096 --threads 1,2,4,8,14,20 --steps 60 --repeats 3 --out "$runs/bench_env" } }
if ($Train -or $All) {
  Step "PPO training (1 thread baseline, 3 iterations)" {
    & $py -m trilevel_v1.rl.train --config $Config --fragment $Name --batch $Batch --threads 1 --seed $Seed --horizon 60 --iterations 3 --out "$runs/train_t1_b$Batch" }
  Step "PPO training" {
    & $py -m trilevel_v1.rl.train --config $Config --fragment $Name --batch $Batch --threads $Threads --seed $Seed --horizon 60 --iterations $Iterations --out "$runs/train_t${Threads}_b$Batch" } }
if ($Features) {
  Step "features of the winning trial" { & $py -m trilevel_v1.rl.features winner }
  Step "feature table t221" { & $py -m trilevel_v1.rl.features build --variant t221 --fragment $Name }
  Step "feature table base25 (reference)" { & $py -m trilevel_v1.rl.features build --variant base25 --trial t221 --fragment $Name } }
if ($Tardis) {
  Step "download Tardis L2" { & $py -m trilevel_v1.rl.tardis download --day 2026-07-01 }
  Step "build Tardis fragment" { & $py -m trilevel_v1.rl.tardis build --day 2026-07-01 --name btc_20260701_tardis --like btc_20260701 } }
if ($CompareL2) { Step "S3 L2 vs Tardis L2 (IOC probes + scenario, 100 USDC)" {
  & $py -m trilevel_v1.rl.compare_l2 --config configs/rl_compare_l2_tardis_v1.json --out "$runs/compare_l2_tardis_20260701" } }
if ($Replay -or $All) {
  $out = "$runs/replay_trained_s$Seed"
  Step "rollout of the trained policy" {
    & $py -m trilevel_v1.rl.rollout --config $Config --fragment $Name --batch 16 --threads 8 --seed ($Seed + 1000) --episodes-per-env 1 --record 0,1,2,3 --policy "ckpt:$runs/train_t${Threads}_b$Batch/policy.pt" --out $out }
  Step "recompute two reward versions" {
    & $py -m trilevel_v1.rl.recompute --run $out --spec '@configs/rl_reward_drawdown_penalty_demo.json' }
  Step "render" {
    $tr = (Get-ChildItem $out -Directory -Filter "trace_0_*" | Select-Object -First 1).Name
    & $py -m trilevel_v1.rl.render --run $out --trace $tr --recomputed --out "$out/render_$tr.html" }
}
