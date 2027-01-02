param(
    [string]$Config = "configs/nets2_stage2_mt3_v1.json",
    [int]$Total = 64,
    [switch]$Start,
    [switch]$NoCompile
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root

$py = Join-Path $root ".worktrees\rl-hyperliquid-env\.venv-rl\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Missing RL/GPU Python environment: $py"
}

$env:PYTHONPATH = "$root\.cache\pylib;$root\src"
$env:TRILEVEL_RL_DATA = "$root\.worktrees\rl-hyperliquid-env\data\rl"
$env:TEMP = "$root\.cache\tmp"
$env:TMP = "$root\.cache\tmp"
$env:CUDA_CACHE_PATH = "$root\.cache\cuda"
$env:TORCHINDUCTOR_CACHE_DIR = "$root\.cache\torchinductor"
$env:TRITON_CACHE_DIR = "$root\.cache\triton"
$env:TRITON_DEFAULT_FP_FUSION = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

foreach ($d in @($env:TEMP, $env:CUDA_CACHE_PATH, $env:TORCHINDUCTOR_CACHE_DIR, $env:TRITON_CACHE_DIR)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

$cfgObj = Get-Content (Join-Path $root $Config) -Raw | ConvertFrom-Json
$outDir = Join-Path $root (Join-Path $cfgObj.run.root $cfgObj.run.run_label)
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$outLog = Join-Path $outDir "run.out.log"
$errLog = Join-Path $outDir "run.err.log"

$argsList = @("-u", "-m", "trilevel_v1.nets2.mt_search", "--config", $Config, "--run", "--total", "$Total")
if ($Start) { $argsList += "--start" }
if ($NoCompile) { $argsList += "--no-compile" }

Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Launching nets2_mt: $py $($argsList -join ' ')"
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $py @argsList 1>> $outLog 2>> $errLog
$code = $LASTEXITCODE
$ErrorActionPreference = $prevEap
Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Exited with code $code (logs: $outLog / $errLog)"
exit $code
