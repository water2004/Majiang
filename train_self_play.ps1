param(
    [int] $Epochs = 2000,
    [int] $GamesPerEpoch = 32,
    [int] $ParallelGames = 16,
    [int] $InferenceBatchSize = 8192,
    [int] $BatchSize = 512,
    [int] $TrainSteps = 4,
    [int] $MinReplay = 2048,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

Invoke-ProjectPython `
    -m mahjong_ai.training.self_play `
    --epochs $Epochs `
    --games-per-epoch $GamesPerEpoch `
    --parallel-games $ParallelGames `
    --inference-batch-size $InferenceBatchSize `
    --batch-size $BatchSize `
    --train-steps $TrainSteps `
    --min-replay $MinReplay `
    @ExtraArgs
