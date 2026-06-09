param(
    [int] $Epochs = 1,
    [int] $GamesPerEpoch = 4,
    [int] $ParallelGames = 4,
    [double] $ReadyStartRate = 0.35,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

Invoke-ProjectPython `
    -m mahjong_ai.training.self_play `
    --epochs $Epochs `
    --games-per-epoch $GamesPerEpoch `
    --parallel-games $ParallelGames `
    --ready-start-rate $ReadyStartRate `
    --batch-size 16 `
    --min-replay 16 `
    --train-steps 1 `
    --capacity 1024 `
    --base-checkpoint artifacts\checkpoints\_smoke_base.pth `
    --output-checkpoint artifacts\checkpoints\_smoke_self_play_parallel.pth `
    --plot-path artifacts\plots\_smoke_self_play_parallel.png `
    --history-path artifacts\logs\_smoke_self_play_parallel.npy `
    --plot-every 1 `
    @ExtraArgs
