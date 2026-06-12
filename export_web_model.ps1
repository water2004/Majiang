param(
    [string] $Checkpoint = "artifacts\checkpoints\self_play_model.pth",
    [string] $OutputDir = "mahjong_ai\assets\web\model",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

Invoke-ProjectPython `
    -m mahjong_ai.web_model_export `
    --checkpoint $Checkpoint `
    --output-dir $OutputDir `
    @ExtraArgs
