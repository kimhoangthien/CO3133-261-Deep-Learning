param([ValidateSet('a1','a2','a3','all')][string]$Assignment = 'all')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not (Get-Command latexmk -ErrorAction SilentlyContinue)) { throw 'latexmk is required and was not found on PATH.' }
if (-not (Get-Command xelatex -ErrorAction SilentlyContinue)) { throw 'XeLaTeX is required and was not found on PATH.' }
$items = if ($Assignment -eq 'all') { @('a1','a2','a3') } else { @($Assignment) }
$output = Join-Path $root 'dist/reports'
New-Item -ItemType Directory -Force -Path $output | Out-Null
foreach ($item in $items) {
    $report = Join-Path $root "assignments/$item/report"
    Push-Location $report
    try {
        & latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
        if ($LASTEXITCODE -ne 0) { throw "Compilation failed for $item (exit $LASTEXITCODE)." }
        Copy-Item -LiteralPath 'main.pdf' -Destination (Join-Path $output "$($item.ToUpper())_Report.pdf") -Force
    } finally { Pop-Location }
}
