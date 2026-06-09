param(
    [string] $Candidate = "artifacts\checkpoints\self_play_model.pth",
    [string] $Baseline = "artifacts\checkpoints\base_model.pth",
    [int] $Games = 100,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

Invoke-ProjectPython `
    -m mahjong_ai.evaluation `
    --candidate $Candidate `
    --baseline $Baseline `
    --games $Games `
    @ExtraArgs
