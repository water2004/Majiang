$ErrorActionPreference = "Stop"
. "$PSScriptRoot\scripts\common.ps1"

Invoke-ProjectPython -m unittest discover -s tests
Invoke-ProjectPython -m compileall mahjong_ai tests

Push-Location $ProjectRoot
try {
    cargo check --manifest-path rust_extension\Cargo.toml
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
