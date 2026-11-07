# Completion of the Oracle action-value targets (instruction 2026-11-05): only the missing values.
# refs  : exact references of f64_h0 / f97.4_h0 (resumable family solver, replayed)
# queue : durable queue of the missing queries (ERROR queries of f16_h0 / f32_h0, full query sets of f64 / f97.4)
# fill  : the queued queries (checkpointed chunks, progress log, one recorded attempt per run)
# merge : new versions of the partial partitions + the new partitions (stored values carried over bit for bit)
# check : final manifest + all-row checks of the 50 partitions; report
# Resumable at every step. Results under data/results/oracle_targets/v1/ (outside git).
param([int]$Threads = 14)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
& $py -m pytest tests/test_oracle_targets.py tests/test_oracle_targets_fill.py -q
if ($LASTEXITCODE -ne 0) { throw "tests failed" }
foreach ($st in "refs", "queue", "fill", "merge") {
    & $py -u -m hlhist oracle-targets-fill --stage $st --threads $Threads
    if ($LASTEXITCODE -ne 0) { throw "$st failed" }
}
& $py -u -m hlhist oracle-targets-fill --stage check --threads $Threads
& $py -u -m hlhist oracle-targets-fill --stage report
