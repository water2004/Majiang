param(
    [string] $Checkpoint = "artifacts\checkpoints\self_play_model.pth",
    [string] $WebModelDir = "mahjong_ai\assets\web\model",
    [string] $HostName = "127.0.0.1",
    [int] $Port = 8765,
    [switch] $NoExport,
    [switch] $Open,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

if (-not $NoExport) {
    Invoke-ProjectPython `
        -m mahjong_ai.web_model_export `
        --checkpoint $Checkpoint `
        --output-dir $WebModelDir
}

$scriptArgs = @(
    "-m", "mahjong_ai.web_app",
    "--host", $HostName,
    "--port", $Port,
    "--model-dir", $WebModelDir
)

if ($Open) {
    $scriptArgs += "--open"
}

Invoke-ProjectPython @scriptArgs @ExtraArgs
