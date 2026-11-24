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
  [switch]$Features, [switch]$Tardis, [switch]$CompareL2, [switch]$ExecModel, [switch]$ExecDownload, [switch]$Pilot, [switch]$TakerTpsl,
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
if ($ExecModel) {
  # execution model (reports/rl_exec_model_btc_perp.md); -ExecDownload also fetches S3 l2Book dev + Tardis BBO
  $env:AWS_SHARED_CREDENTIALS_FILE = "E:\Other\philipz\.aws\credentials"; $env:AWS_CONFIG_FILE = "E:\Other\philipz\.aws\config"
  $xo = "$runs/exec_model_v1"
  if ($ExecDownload) {
    Step "S3 l2Book, whole dev" { & $py -m trilevel_v1.rl.history download-l2 --workers 24 }
    Step "Tardis BBO (bbo channel) free days" { & $py -m trilevel_v1.rl.history download-bbo } }
  Step "parse l2Book to daily arrays" { & $py -m trilevel_v1.rl.history parse-l2 --workers 14 }
  Step "dev coverage (arrival 300 ms)" { & $py -m trilevel_v1.rl.history coverage --out "$xo/coverage_arrival300.json" }
  Step "dev coverage (arrival 1000 ms)" { & $py -m trilevel_v1.rl.history coverage --arrival-ms 1000 --out "$xo/coverage_arrival1000.json" }
  foreach ($c in "bbo-check", "calibrate", "probes-cal", "control", "probes", "export-table") {
    Step "execstudy $c" { & $py -m trilevel_v1.rl.execstudy $c --out $xo } }
  Step "execution report tables" { & $py -m trilevel_v1.rl.execreport --run $xo --out "$xo/report" }
  Step "fragment 2026-04-01 7d" { & $py -m trilevel_v1.rl.data build --start 2026-04-01T00:00 --end 2026-04-08T00:00 --name btc_20260401_7d --daily }
  Step "fragment 2026-07-09 14d" { & $py -m trilevel_v1.rl.data build --start 2026-07-09T00:00 --end 2026-07-23T00:00 --name btc_20260709_14d --daily }
  Step "long replays, identical actions" { & $py -m trilevel_v1.rl.execreplay --config configs/rl_exec_replay_v1.json --out "$runs/exec_replay_v1" }
  foreach ($v in "s3", "hyb") { Step "benchmark exec $v" {
    & $py -m trilevel_v1.rl.bench --config "configs/rl_env_exec_${v}_smoke_v1.json" --fragment btc_20260701 --batches 1,1024,4096 --threads 1,8,20 --steps 60 --repeats 3 --out "$runs/bench_exec_$v" } }
  Step "technical rollout (hyb, t221)" {
    & $py -m trilevel_v1.rl.rollout --config configs/rl_env_exec_hyb_smoke_v1.json --fragment btc_20260701 --batch 64 --threads 8 --seed 37 --episodes-per-env 2 --record 0,5 --policy random --out "$runs/rollout_exec_hyb_s37" }
  Step "render" { & $py -m trilevel_v1.rl.render --run "$runs/rollout_exec_hyb_s37" --trace trace_0_1 --out "$runs/rollout_exec_hyb_s37/render_trace_0_1.html" }
  # the same trained policy under central (training) and adverse (evaluation) calibration
  $pt = "$runs/train_exec_hyb_t$Threads"
  Step "PPO training, central calibration (technical)" {
    & $py -m trilevel_v1.rl.train --config configs/rl_env_exec_hyb_smoke_v1.json --fragment btc_20260701 --batch $Batch --threads $Threads --seed $Seed --horizon 60 --iterations $Iterations --out $pt }
  $rec = (0..63) -join ","
  foreach ($v in "central", "adverse") { Step "policy rollout, $v calibration" {
    & $py -m trilevel_v1.rl.rollout --config configs/rl_env_exec_hyb_smoke_v1.json --fragment btc_20260701 --batch 64 --threads 8 --seed ($Seed + 2000) --episodes-per-env 1 --record $rec --policy "ckpt:$pt/policy.pt" --exec-variant $v --out "$runs/policy_exec_$v" } }
  Step "same policy, central vs adverse" { & $py -m trilevel_v1.rl.execeval --runs "$runs/policy_exec_central" "$runs/policy_exec_adverse" --out "$runs/policy_exec_eval.json" }
}
if ($Pilot) {
  # RL pilot (configs/rl_env_pilot_v1.json, reports/rl_pilot_v1.md): policy input t221 + own account; trained on
  # 2026-06-02..06-23 (central calibration), frozen, evaluated on 06-23..07-02 and 07-09..07-23 under central,
  # adverse and simple (spread + slippage) execution
  $pc = "configs/rl_env_pilot_v1.json"; $po = "$runs/pilot_v1"
  Step "fragment 2026-06-02 21d" { & $py -m trilevel_v1.rl.data build --start 2026-06-02T00:00 --end 2026-06-23T00:00 --name btc_20260602_21d --daily }
  Step "fragment 2026-06-23 9d" { & $py -m trilevel_v1.rl.data build --start 2026-06-23T00:00 --end 2026-07-02T00:00 --name btc_20260623_9d --daily }
  foreach ($f in "btc_20260602_21d", "btc_20260623_9d", "btc_20260709_14d") { Step "t221 features $f" { & $py -m trilevel_v1.rl.features build --variant t221 --fragment $f } }
  Step "half spread of the calibration days (exec_simple)" { & $py -m trilevel_v1.rl.pilot half-spread --out reports/rl_pilot_v1/half_spread_calibration_days.json }
  Step "PPO training (pilot)" {
    & $py -m trilevel_v1.rl.train --config $pc --fragment btc_20260602_21d --batch 1024 --threads 14 --seed 37 --horizon 60 --iterations 300 --hidden 128 --lr 0.0003 --epochs 4 --minibatch 4096 --out "$po/train" }
  Step "frozen policy, out-of-training evaluation" { & $py -m trilevel_v1.rl.pilot eval --config $pc --policy "$po/train/policy.pt" --out "$po/eval" }
  Step "pilot report tables" { & $py -m trilevel_v1.rl.pilot report --config $pc --out "$po/eval" }
}
if ($TakerTpsl) {
  # RL variant market taker + Market SL / TP (configs/rl_env_taker_tpsl_v1.json, reports/rl_taker_tpsl_v1.md):
  # weekly S3 fragments 2025-05-06..2026-08-01 (t221), Tardis taker-cost measurement, PPO on the training weeks
  # (central calibration), frozen policy evaluated on periods A / B / C under central and adverse calibration
  $tc = "configs/rl_env_taker_tpsl_v1.json"; $to = "$runs/taker_tpsl_v1"
  Step "engine tests" { Push-Location rust\hlsim; cargo test --no-default-features --release; Pop-Location }
  Step "python tests (taker SL/TP)" { & $py -m pytest -q tests/test_rl_taker_tpsl.py }
  Step "weekly fragments + t221 features" { & $py -m trilevel_v1.rl.taker --config $tc fragments --workers 4 }
  Step "taker cost on Tardis fastBook days" { & $py -m trilevel_v1.rl.taker --config $tc measure --out "$to/measure" }
  Step "PPO training" { & $py -m trilevel_v1.rl.taker --config $tc train --out "$to/train" }
  Step "frozen policy evaluation" { & $py -m trilevel_v1.rl.taker --config $tc eval --policy "$to/train/policy.pt" --out "$to/eval" }
  Step "report" { & $py -m trilevel_v1.rl.taker --config $tc report --out "$to/eval" --measure "$to/measure" }
}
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
