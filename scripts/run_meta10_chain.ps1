param(
    [int]$Total = 128,
    [string[]]$Bands = @("b1", "b2", "b3")
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$env:PYTHONPATH = "$root\.cache\pylib;$root\src"
$env:TRILEVEL_RL_DATA = "$root\.worktrees\rl-hyperliquid-env\data\rl"
$env:TEMP = "$root\.cache\tmp"
$env:TMP = "$root\.cache\tmp"
$env:CUDA_CACHE_PATH = "$root\.cache\cuda"
$env:TORCHINDUCTOR_CACHE_DIR = "$root\.cache\torchinductor"
$env:TRITON_CACHE_DIR = "$root\.cache\triton"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:OPENBLAS_NUM_THREADS = "1"

New-Item -ItemType Directory -Force -Path "$root\.cache\tmp","$root\.cache\cuda","$root\.cache\torchinductor","$root\.cache\triton","$root\data\results\trilevel" | Out-Null

$py = "$root\.venv\Scripts\python.exe"
$chainLog = "$root\data\results\trilevel\meta10_chain.log"

function Write-Chain([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $chainLog -Value $line -Encoding UTF8
}

Write-Chain ("meta10 chain starting: bands={0}, total={1}, pid={2}" -f ($Bands -join ","), $Total, $PID)

foreach ($b in $Bands) {
    $cfg = "configs/meta10_$b.json"
    $mod = if ($b -eq "b1") { "trilevel_v1.extopt.meta10" } else { "trilevel_v1.extopt.meta10_q75" }
    $logOut = "$root\data\results\trilevel\meta10_$b.log"
    $logErr = "$root\data\results\trilevel\meta10_$b.err.log"
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    if (Test-Path $logOut) { Move-Item -Force $logOut "$root\data\results\trilevel\meta10_${b}_$ts.log" }
    if (Test-Path $logErr) { Move-Item -Force $logErr "$root\data\results\trilevel\meta10_${b}_$ts.err.log" }
    Write-Chain ("=== START {0} ({1}, module={2}, total={3}) ===" -f $b, $cfg, $mod, $Total)
    $proc = Start-Process -FilePath $py `
        -ArgumentList @("-m", $mod, "--config", $cfg, "--run", "--start", "--total", "$Total") `
        -WorkingDirectory $root `
        -NoNewWindow -PassThru -Wait `
        -RedirectStandardOutput $logOut `
        -RedirectStandardError $logErr
    $code = $proc.ExitCode
    Write-Chain ("=== END {0}: exit={1} ===" -f $b, $code)
    if ($code -ne 0) {
        Write-Chain ("STOPPING chain due to non-zero exit code {0} in {1}" -f $code, $b)
        exit $code
    }
}

Write-Chain "meta10 chain completed all bands cleanly."
exit 0
