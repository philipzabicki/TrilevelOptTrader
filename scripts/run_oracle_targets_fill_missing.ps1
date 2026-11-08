# Resume ONLY the missing Oracle targets (instruction 2026-11-07): every step skips finished work
# (references, queues, OK queries, checkpointed chunks); a stopped attempt resumes from its chunks.
# One job with the relaxed band (~27 GB RAM) at a time; each fill runs the reproducers of its partition first.
# Logs: data/results/oracle_targets/v1/logs/miss_<period>_<oracle>_<stage>.log
param([int]$Threads = 14, [string[]]$Steps = @(
    "full:f16_h0", "calibration:f16_h0", "calibration:f32_h0", "full:f97.4_h0", "calibration:f64_h0",
    "calibration:f97.4_h0"))
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
$L = "data\results\oracle_targets\v1\logs"
$reason = @{
    "full:f16_h0"        = "a1 (band_up 256) interrupted 2026-11-05 without an outcome; band_up 448 (f32 evidence, config fill.band_up_note)"
    "calibration:f16_h0" = "first attempt; band_up 448 (f32 evidence, config fill.band_up_note)"
}
foreach ($s in $Steps) {
    $p, $o = $s.Split(":")
    foreach ($st in "refs", "queue", "fill", "merge") {
        if ($st -eq "refs" -and $o -notin "f64_h0", "f97.4_h0") { continue }
        $a = @("-u", "-m", "hlhist", "oracle-targets-fill", "--stage", $st, "--periods", $p, "--only", $o, "--threads", $Threads)
        if ($st -eq "fill" -and $reason.ContainsKey($s)) { $a += @("--reason", $reason[$s]) }
        "[$(Get-Date -Format s)] $s $st" | Out-File -Append -Encoding utf8 "$L\miss_chain.log"
        & $py @a *>&1 | Out-File -Append -Encoding utf8 "$L\miss_${p}_${o}_${st}.log"
        "[$(Get-Date -Format s)] $s $st exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 "$L\miss_chain.log"
        if ($LASTEXITCODE -ne 0) { break }
    }
}
