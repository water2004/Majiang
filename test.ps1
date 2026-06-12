$ErrorActionPreference = "Stop"
. "$PSScriptRoot\scripts\common.ps1"

Invoke-ProjectPython -m unittest discover -s tests
Invoke-ProjectPython -m compileall mahjong_ai tests
Invoke-ProjectPython -m mahjong_ai.web_model_export
Invoke-ProjectPython -m tests.make_web_model_verify_payload

Push-Location $ProjectRoot
try {
    & node tests\verify_web_model.js artifacts\web_model_verify_payload.json
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}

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
