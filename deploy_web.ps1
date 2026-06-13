param(
    [string] $OutputDir = "dist",
    [string] $SourceDir = "mahjong_ai\assets\web",
    [string] $Checkpoint = "",
    [switch] $NoClean
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path $PSScriptRoot
$sourcePath = Resolve-Path (Join-Path $ProjectRoot $SourceDir)
$outputPath = Join-Path $ProjectRoot $OutputDir
$modelPath = Join-Path $outputPath "model"

if ((Test-Path $outputPath) -and -not $NoClean) {
    Remove-Item -LiteralPath $outputPath -Recurse -Force
}

New-Item -ItemType Directory -Force -Path $outputPath | Out-Null

$items = Get-ChildItem -LiteralPath $sourcePath -Force
foreach ($item in $items) {
    $target = Join-Path $outputPath $item.Name
    Copy-Item -LiteralPath $item.FullName -Destination $target -Recurse -Force
}

if ($Checkpoint -ne "") {
    . "$PSScriptRoot\scripts\common.ps1"
    New-Item -ItemType Directory -Force -Path $modelPath | Out-Null
    Invoke-ProjectPython `
        -m mahjong_ai.web_model_export `
        --checkpoint $Checkpoint `
        --output-dir $modelPath
}

$requiredFiles = @(
    "index.html",
    "styles.css",
    "app.js",
    "model_runtime.js",
    "model\manifest.json",
    "model\weights.bin"
)

foreach ($file in $requiredFiles) {
    $path = Join-Path $outputPath $file
    if (-not (Test-Path $path)) {
        throw "Missing required web artifact: $path"
    }
}

$manifestPath = Join-Path $modelPath "manifest.json"
$weightsPath = Join-Path $modelPath "weights.bin"
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$expectedBytes = [int64] $manifest.totalFloats * 4
$actualBytes = (Get-Item -LiteralPath $weightsPath).Length
if ($actualBytes -ne $expectedBytes) {
    throw "Web model weight size mismatch: expected $expectedBytes bytes, got $actualBytes bytes"
}

$node = Get-Command node -ErrorAction SilentlyContinue
if ($node) {
    & node --check (Join-Path $outputPath "app.js")
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    & node --check (Join-Path $outputPath "model_runtime.js")
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
else {
    Write-Warning "Node.js not found; skipped JavaScript syntax checks."
}

Write-Host "Static web build created: $outputPath"
Write-Host "Nginx root can point to this directory."
