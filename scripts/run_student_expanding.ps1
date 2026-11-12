# Market-only Student, expanding window inside the development range (protocol student_expanding_v1,
# docs/student_expanding_performance_contract.md, configs/student_expanding_v1.json). PyTorch/CUDA env .venv-nn.
#   (no switch)  status of the new protocol (nothing is computed)
#   -OldStatus   status of the stopped market_only_position_v1 run (8edf60dd31d5; nothing is computed or resumed)
#   -Tests       tests of the new protocol + the separation tests of the market-only path
#   -Profile     short technical profile (development rows only; weights discarded) -> <root>/profile/<id>
#   -Plan        fold table, models and cost estimate from the latest profile -> reports/student_expanding_plan_<date>.md
#   -Compare     GENERAL validation comparison (whole grid); refused unless the general config approval is filled
#               (the stage-1 approval does not open it)
#   -Stage1      ONLY stage 1 (MLP W1 / TCN W16 / GRU W16 / TRANSFORMER W16, size L, x 9 folds = 36 fits; the plan is
#               validated before any reference / fit; never starts the next stage) -> <root>/compare/stage1_20261112
#   -Stage1Plan  print the validated stage-1 plan (nothing is computed)
#   -Stage2      ONLY stage 2 (TCN / GRU / TRANSFORMER W32, size L, x the same 9 folds = 27 fits; refused unless
#               stage 1 is COMPLETE and stages.stage2 is approved; MLP / W16 are read from stage 1, never retrained;
#               never starts stage 3) -> <root>/compare/stage2_20261112 (+ comparison_joint.json of 7 configs)
#   -Stage2Plan  print the validated stage-2 plan (nothing is computed)
#   -Stage3      ONLY stage 3 (TCN / GRU W64, size L, x the same 9 folds = 18 fits; refused unless stages 1 and 2 are
#               COMPLETE and stages.stage3 is approved; no joint comparison; TRANSFORMER W64 = stage 4, not runnable;
#               never starts stage 4) -> <root>/compare/stage3_20261112
#   -Stage3Plan  print the validated stage-3 plan (nothing is computed)
#   -Stage4      ONLY stage 4 (TRANSFORMER W64, size L, x the same 9 folds = 9 fits; refused unless stages 1-3 are
#               COMPLETE and stages.stage4 is approved) + the final summary of stages 1-4 (10 configs / 90 pairs,
#               comparison_final.json, selected_recipe.json); never starts anything else -> <root>/compare/stage4_20261112
#   -Stage4Plan  print the validated stage-4 plan (nothing is computed)
#   -Final       rebuild only the final summary from the saved results of stages 1-4 (read only, no fit)
# The default never starts a heavy computation. Logs: logs\student_expanding_<stage>.utf8.log (UTF-8, unbuffered).
param([switch]$OldStatus, [switch]$Tests, [switch]$Profile, [switch]$Plan, [switch]$Compare, [switch]$Stage1, [switch]$Stage1Plan, [switch]$Stage2, [switch]$Stage2Plan, [switch]$Stage3, [switch]$Stage3Plan, [switch]$Stage4, [switch]$Stage4Plan, [switch]$Final, [string]$ProfileId = "",
      [int]$Threads = 16)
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
$mod = "trilevel_v1.students.market_only.expanding"
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$code = 0
function Invoke-Logged([string]$log, [string[]]$pyargs) {
    # python writes UTF-8 (PYTHONIOENCODING); every line is appended as UTF-8 without BOM (no Tee-Object: Windows
    # PowerShell 5.1 would write UTF-16 and buffer); the monitor reads the same file.
    $enc = New-Object System.Text.UTF8Encoding($false)
    & $py -u @pyargs 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; [System.IO.File]::AppendAllText($log, $l + "`n", $enc) }
    $script:code = $LASTEXITCODE
}
if ($Tests) {
    Invoke-Logged "logs\student_expanding_tests.utf8.log" @("-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests\test_student_expanding.py", "tests\test_student_market_only.py")
    if ($code -ne 0) { $ErrorActionPreference = $prev; throw "tests failed" }
}
if ($OldStatus) { & $py -m trilevel_v1.students.market_only.campaign; $code = $LASTEXITCODE }
elseif ($Profile) {
    $a = @("-m", $mod, "--profile", "--threads", "$Threads")
    if ($ProfileId) { $a += @("--profile-id", $ProfileId) }
    Invoke-Logged "logs\student_expanding_profile.utf8.log" $a
}
elseif ($Plan) { Invoke-Logged "logs\student_expanding_plan.utf8.log" @("-m", $mod, "--plan") }
elseif ($Stage1) { Invoke-Logged "logs\student_expanding_stage1.utf8.log" @("-m", $mod, "--stage", "stage1", "--threads", "$Threads") }
elseif ($Stage1Plan) { & $py -m $mod --stage-plan stage1; $code = $LASTEXITCODE }
elseif ($Stage2) { Invoke-Logged "logs\student_expanding_stage2.utf8.log" @("-m", $mod, "--stage", "stage2", "--threads", "$Threads") }
elseif ($Stage2Plan) { & $py -m $mod --stage-plan stage2; $code = $LASTEXITCODE }
elseif ($Stage3) { Invoke-Logged "logs\student_expanding_stage3.utf8.log" @("-m", $mod, "--stage", "stage3", "--threads", "$Threads") }
elseif ($Stage3Plan) { & $py -m $mod --stage-plan stage3; $code = $LASTEXITCODE }
elseif ($Stage4) { Invoke-Logged "logs\student_expanding_stage4.utf8.log" @("-m", $mod, "--stage", "stage4", "--threads", "$Threads") }
elseif ($Stage4Plan) { & $py -m $mod --stage-plan stage4; $code = $LASTEXITCODE }
elseif ($Final) { Invoke-Logged "logs\student_expanding_final.utf8.log" @("-m", $mod, "--final", "stage4") }
elseif ($Compare) { Invoke-Logged "logs\student_expanding_compare.utf8.log" @("-m", $mod, "--compare", "--threads", "$Threads") }
elseif (-not $Tests) { & $py -m $mod; $code = $LASTEXITCODE }
$ErrorActionPreference = $prev
if ($code -ne 0) { throw "student_expanding failed (exit $code)" }
