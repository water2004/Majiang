param(
    [string] $HistoryPath = "artifacts\logs\self_play_history.npy",
    [int] $WindowSize = 5,
    [double] $RefreshSeconds = 10,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

Invoke-ProjectPython `
    -m mahjong_ai.monitor `
    --history-path $HistoryPath `
    --window-size $WindowSize `
    --refresh-seconds $RefreshSeconds `
    @ExtraArgs
