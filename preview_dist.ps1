param(
    [string] $DistDir = "dist",
    [string] $HostName = "127.0.0.1",
    [int] $Port = 8766,
    [switch] $Build,
    [switch] $NoOpen
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path $PSScriptRoot
$distPath = Join-Path $ProjectRoot $DistDir

if ($Build -or -not (Test-Path $distPath)) {
    & "$PSScriptRoot\deploy_web.ps1" -OutputDir $DistDir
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
    $path = Join-Path $distPath $file
    if (-not (Test-Path $path)) {
        throw "Missing dist artifact: $path. Run .\deploy_web.ps1 first."
    }
}

$listener = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $listener) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        throw "Python is required to preview dist. Install Python or serve $distPath with Nginx."
    }
    Start-Process `
        -FilePath $python.Source `
        -ArgumentList @("-m", "http.server", "$Port", "--bind", $HostName, "--directory", $distPath) `
        -WindowStyle Hidden
    Start-Sleep -Seconds 1
}

$url = "http://$HostName`:$Port/"
Write-Host "Serving static web build: $distPath"
Write-Host "Open: $url"

if (-not $NoOpen) {
    Start-Process $url
}
