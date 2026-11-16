# Audit only by default. -Apply removes ONLY enumerated reproducible caches, never models, labels or results.
param([switch]$Apply, [string]$Repository = (Split-Path $PSScriptRoot -Parent))
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath $Repository).Path
if (-not (Test-Path -LiteralPath (Join-Path $repoRoot 'src\trilevel_v1'))) { throw 'Expected a TrilevelOptTrader repository' }
$dataRoot = Join-Path $repoRoot 'data\results'
$active = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and
    (($_.CommandLine -like "*$repoRoot*") -or ($_.CommandLine -match 'trilevel_v1|hlhist'))
}
if ($Apply -and $active) { throw 'Project Python processes are running. Stop them before removing caches.' }
$candidates = @{}
function Add-CacheFiles([string]$relative, [string]$pattern, [string]$reason, [bool]$recursive = $false) {
    $dir = Join-Path $dataRoot $relative
    if (-not (Test-Path -LiteralPath $dir -PathType Container)) { return }
    $resolved = (Resolve-Path -LiteralPath $dir).Path
    if (-not $resolved.StartsWith($dataRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Cache outside results: $resolved"
    }
    foreach ($f in (Get-ChildItem -LiteralPath $resolved -Filter $pattern -File -Recurse:$recursive)) {
        if ($f.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked cache: $($f.FullName)" }
        $parent = $f.Directory
        while ($parent.FullName.Length -ge $dataRoot.Length) {
            if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked directory: $parent" }
            $parent = $parent.Parent
        }
        $candidates[$f.FullName] = [pscustomobject]@{Path=$f.FullName; Bytes=$f.Length; Modified=$f.LastWriteTimeUtc; Reason=$reason}
    }
}
Add-CacheFiles 'oracle_targets\v1\_cache' '*' 'Old Oracle solver work buffers; exported targets kept' $true
Add-CacheFiles 'featgen\soft_v5\cache' 'f0_*.npz' 'Recomputable F0 logits'
Add-CacheFiles 'featgen\metric_choice\cache' 'f0_*.npz' 'Recomputable F0 logits'
Add-CacheFiles 'featgen\v5_frozen_forecast\cache' 'f0_*.npz' 'Recomputable F0 logits'
Add-CacheFiles 'featgen\v5_prefix_forecast\cache' 'base_*.npz' 'Recomputable prefix logits'
Add-CacheFiles 'featgen\metric_comparison\features' '*.parquet' 'Completed diagnostic generated columns; banks and plan kept'
foreach ($area in @('extopt','trilevel')) {
    $areaRoot = Join-Path $dataRoot $area
    if (Test-Path -LiteralPath $areaRoot) {
        foreach ($dir in (Get-ChildItem -LiteralPath $areaRoot -Directory -Filter 'f0cache' -Recurse)) {
            $rel = $dir.FullName.Substring($dataRoot.Length + 1)
            Add-CacheFiles $rel 'f0_*.npz' 'Recomputable per-fold F0 logits, including interrupted temporary NPZ'
            Add-CacheFiles $rel '.tmp_*' 'Interrupted atomic cache writes'
        }
    }
}
$items = @($candidates.Values | Sort-Object Path)
$bytes = ($items | Measure-Object Bytes -Sum).Sum
$items | Group-Object Reason | ForEach-Object {
    [pscustomobject]@{Reason=$_.Name; Files=$_.Count; GiB=[math]::Round(($_.Group | Measure-Object Bytes -Sum).Sum / 1GB, 3)}
} | Format-Table -AutoSize
Write-Output ("Eligible: {0} files, {1:N3} GiB" -f $items.Count, ($bytes / 1GB))
if (-not $Apply) { Write-Output 'Audit only. Run scripts/clean_storage.ps1 -Apply to remove the listed caches while the project is idle.'; return }
$locks = @()
try {
    foreach ($area in @('extopt','trilevel')) {
        $areaRoot = Join-Path $dataRoot $area
        if (Test-Path -LiteralPath $areaRoot) {
            foreach ($file in (Get-ChildItem -LiteralPath $areaRoot -Filter 'coordinator.lock' -File -Recurse)) {
                $locks += [IO.File]::Open($file.FullName, [IO.FileMode]::Open, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
            }
        }
    }
    foreach ($entry in $items) {
        $resolved = (Resolve-Path -LiteralPath $entry.Path).Path
        if (-not $resolved.StartsWith($dataRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Outside results: $resolved" }
        $current = Get-Item -LiteralPath $resolved
        if ($current.Length -ne $entry.Bytes -or $current.LastWriteTimeUtc -ne $entry.Modified) { throw "Cache changed: $resolved" }
        Remove-Item -LiteralPath $resolved -Force
    }
} finally {
    foreach ($lock in $locks) { $lock.Dispose() }
}
Write-Output ("Removed {0} cache files ({1:N3} GiB logical size)." -f $items.Count, ($bytes / 1GB))
Get-PSDrive -Name ([IO.Path]::GetPathRoot($repoRoot).Substring(0,1)) | Select-Object Name,Used,Free
