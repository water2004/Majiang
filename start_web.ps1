param(
    [string] $Checkpoint = "artifacts\checkpoints\self_play_model.pth",
    [string] $HostName = "127.0.0.1",
    [int] $Port = 8765,
    [switch] $Open,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

$scriptArgs = @(
    "-m", "mahjong_ai.web_app",
    "--checkpoint", $Checkpoint,
    "--host", $HostName,
    "--port", $Port
)

if ($Open) {
    $scriptArgs += "--open"
}

Invoke-ProjectPython @scriptArgs @ExtraArgs
