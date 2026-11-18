# Preserve every byte and the public paths while relocating the completed v3 teacher tree.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$StudyDirectory,
    [Parameter(Mandatory=$true)][string]$DestinationDirectory,
    [Parameter(Mandatory=$true)][string]$ManifestPath
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$studyRoot = [IO.Path]::GetFullPath((Resolve-Path -LiteralPath $StudyDirectory).Path).TrimEnd('\')
$sourcePath = [IO.Path]::GetFullPath((Join-Path $studyRoot 'teachers'))
$destinationPath = [IO.Path]::GetFullPath($DestinationDirectory).TrimEnd('\')
$manifestFullPath = [IO.Path]::GetFullPath($ManifestPath)
if ((Split-Path $sourcePath -Parent) -ne $studyRoot) { throw 'Source must be the teachers directory of the selected study.' }
if ((Get-Item -LiteralPath $sourcePath).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Source is already a link.' }
if (Test-Path -LiteralPath $destinationPath) { throw 'Destination must not already exist.' }
if (-not $destinationPath.StartsWith('C:\Users\philipz\TrilevelOptTrader-data\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Destination is outside the named study-storage directory.' }
if (-not $manifestFullPath.StartsWith($studyRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Manifest must stay in the study directory.' }
$processes = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'trilevel_v1\.extopt\.(ninefold|meta|student_objective)'
})
if ($processes.Count) { throw 'A study process is running; refusing to relocate its files.' }
$lock = [IO.File]::Open((Join-Path $studyRoot 'coordinator.lock'), [IO.FileMode]::Open, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
$watch = [Diagnostics.Stopwatch]::StartNew()
try {
    $children = @(Get-ChildItem -LiteralPath $sourcePath -Recurse -Force)
    if (@($children | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) { throw 'Nested links are not allowed.' }
    $files = @($children | Where-Object { -not $_.PSIsContainer } | Sort-Object FullName)
    $bytes = ($files | Measure-Object Length -Sum).Sum
    if ((Get-PSDrive C).Free -lt $bytes + 10GB) { throw 'Insufficient free destination space.' }
    Write-Output ("Hashing source: {0} files, {1:N3} GiB" -f $files.Count, ($bytes / 1GB))
    $entries = @($files | ForEach-Object {
        [pscustomobject]@{RelativePath=$_.FullName.Substring($sourcePath.Length + 1); Bytes=$_.Length; SHA256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash}
    })
    New-Item -ItemType Directory -Path (Split-Path $destinationPath -Parent) -Force | Out-Null
    Write-Output 'Copying the complete teacher tree; original remains available.'
    Copy-Item -LiteralPath $sourcePath -Destination $destinationPath -Recurse
    Write-Output 'Verifying every destination file against the original SHA-256 manifest.'
    $copied = @(Get-ChildItem -LiteralPath $destinationPath -Recurse -File -Force)
    if ($copied.Count -ne $entries.Count) { throw 'Destination file count differs.' }
    foreach ($entry in $entries) {
        $targetFile = Join-Path $destinationPath $entry.RelativePath
        if ((Get-Item -LiteralPath $targetFile).Length -ne $entry.Bytes -or
            (Get-FileHash -LiteralPath $targetFile -Algorithm SHA256).Hash -ne $entry.SHA256) { throw "Copy verification failed: $($entry.RelativePath)" }
    }
    $backupPath = [IO.Path]::GetFullPath((Join-Path $studyRoot ('teachers.relocation-backup-' + [Guid]::NewGuid().ToString('N'))))
    if ((Split-Path $backupPath -Parent) -ne $studyRoot -or -not $backupPath.StartsWith($studyRoot + '\teachers.relocation-backup-', [StringComparison]::OrdinalIgnoreCase)) { throw 'Backup path is outside the checked study root.' }
    Write-Output 'Activating a directory junction at the unchanged original teacher path.'
    Rename-Item -LiteralPath $sourcePath -NewName (Split-Path $backupPath -Leaf)
    try {
        New-Item -ItemType Junction -Path $sourcePath -Target $destinationPath | Out-Null
    } catch {
        if (-not (Test-Path -LiteralPath $sourcePath)) { Rename-Item -LiteralPath $backupPath -NewName 'teachers' }
        throw
    }
    $link = Get-Item -LiteralPath $sourcePath
    if (-not ($link.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        [IO.Path]::GetFullPath([string]$link.Target[0]).TrimEnd('\') -ne $destinationPath) { throw 'Junction verification failed; original backup retained.' }
    foreach ($entry in @($entries[0], $entries[-1])) {
        if ((Get-FileHash -LiteralPath (Join-Path $sourcePath $entry.RelativePath) -Algorithm SHA256).Hash -ne $entry.SHA256) { throw 'Original path does not resolve to the verified data; backup retained.' }
    }
    $manifest = [ordered]@{Source=$sourcePath; Destination=$destinationPath; Files=$entries.Count; Bytes=$bytes; Entries=$entries; JunctionVerified=$true; CopySHA256Verified=$true; State='VERIFIED_COPY_AND_JUNCTION'; At=[DateTime]::UtcNow.ToString('o')}
    $manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifestFullPath -Encoding UTF8
    # Only the redundant source copy is removed; all original public paths now resolve to the verified copy.
    if ((Split-Path ([IO.Path]::GetFullPath((Resolve-Path -LiteralPath $backupPath).Path)) -Parent) -ne $studyRoot -or
        ((Get-Item -LiteralPath $backupPath).Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Backup deletion target failed the final containment check.' }
    Remove-Item -LiteralPath $backupPath -Recurse -Force
    $manifest.State = 'COMPLETE'
    $manifest.Seconds = $watch.Elapsed.TotalSeconds
    $manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifestFullPath -Encoding UTF8
    Write-Output ("Relocation complete: {0} files, {1:N3} GiB, {2:N1} seconds; all hashes identical." -f $entries.Count, ($bytes / 1GB), $watch.Elapsed.TotalSeconds)
    Get-PSDrive C,D | Select-Object Name,Free
} finally {
    $lock.Dispose()
}
