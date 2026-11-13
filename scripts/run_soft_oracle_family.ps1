# Soft teacher family: 24 sources x tau {0.0003, 0.001, 0.003} x W {5, 15, 30} = 216 development exports
# (protocol soft_oracle_family_v1, docs/soft_oracle_family_contract.md, configs/soft_oracle_family_v1.json). Env .venv-nn.
# No Student training, no feature-fit / metric migration, no holdout, no Q tables, no fold-prefix exports.
#   (no switch) / -Status   status (nothing is computed)
#   -Tests      family tests + target-engineering joint / soft-position tests + perf policy
#   -Bench      dense W = 30 vs W = 15 (funl_h0): JIT, warm compute, checks, I/O, chunked variant, RAM
#   -Plan       sources (paths, hashes, f / h_min / K / mode, replay check), 216 ids, reuse, M / B / pairs, ETA
#   -Export     joint soft inference + checks + atomic export (resumable: only missing / damaged configurations)
#   -Verify     registry, loader read of all 216, integrity, central reuse comparison, historical hashes
#   -Report     table (216 rows) / figures / report
# Logs: logs\soft_oracle_family_<mode>.utf8.log (UTF-8, unbuffered).
param([switch]$Tests, [switch]$Bench, [switch]$Plan, [switch]$Export, [switch]$Verify, [switch]$Report,
      [switch]$Status, [int]$Threads = 16)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = "src"
$env:NUMBA_NUM_THREADS = "$Threads"
$env:OMP_NUM_THREADS = "$Threads"
$env:POLARS_MAX_THREADS = "$Threads"
$py = ".venv-nn\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$mod = "trilevel_v1.target_eng.family"
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$code = 0
function Invoke-Logged([string]$log, [string[]]$pyargs) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $script:code = $LASTEXITCODE
}
if ($Tests) {
    Invoke-Logged "logs\soft_oracle_family_tests.utf8.log" @("-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests\test_soft_oracle_family.py", "tests\test_target_engineering_joint.py",
        "tests\test_target_engineering_soft_position.py", "tests\test_perf_policy.py")
    if ($code -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($Bench) { Invoke-Logged "logs\soft_oracle_family_bench.utf8.log" @("-m", $mod, "--bench") }
if ($Plan) { Invoke-Logged "logs\soft_oracle_family_plan.utf8.log" @("-m", $mod, "--plan") }
if ($Export) { Invoke-Logged "logs\soft_oracle_family_export.utf8.log" @("-m", $mod, "--export") }
if ($Verify) { Invoke-Logged "logs\soft_oracle_family_verify.utf8.log" @("-m", $mod, "--verify") }
if ($Report) { Invoke-Logged "logs\soft_oracle_family_report.utf8.log" @("-m", $mod, "--report") }
if ($Status -or -not ($Tests -or $Bench -or $Plan -or $Export -or $Verify -or $Report)) { & $py -m $mod; $code = $LASTEXITCODE }
$ErrorActionPreference = $prev
exit $code
