param([ValidateSet('a1','a2','a3','all')][string]$Assignment = 'all')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$output = Join-Path $root 'dist/reports'
New-Item -ItemType Directory -Force -Path $output | Out-Null
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$items = if ($Assignment -eq 'all') { @('a1','a2','a3') } else { @($Assignment) }
foreach ($item in $items) {
    $report = Join-Path $root "assignments/$item/report"
    $zipPath = Join-Path $output "$($item.ToUpper())_Report.zip"
    if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath }
    $zip = [IO.Compression.ZipFile]::Open($zipPath, [IO.Compression.ZipArchiveMode]::Create)
    try {
        Get-ChildItem -LiteralPath $report -File -Recurse | Where-Object { $_.Extension -notin @('.aux','.log','.out','.toc','.fls','.fdb_latexmk','.synctex.gz','.pdf','.bbl','.blg','.xdv') -and $_.Name -notlike '*.synctex.gz' } | ForEach-Object {
            $relative = $_.FullName.Substring($report.Length).TrimStart('\','/').Replace('\','/')
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $_.FullName, $relative) | Out-Null
        }
    } finally { $zip.Dispose() }
}
