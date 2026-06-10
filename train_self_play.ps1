param(
    [int] $Epochs = 2000,
    [int] $GamesPerEpoch = 32,
    [int] $ParallelGames = 16,
    [int] $InferenceBatchSize = 8192,
    [double] $ReadyStartRate = 0.35,
    [int] $BatchSize = 512,
    [int] $TrainSteps = 4,
    [int] $MinReplay = 2048,
    [string] $OutputCheckpoint = "artifacts\checkpoints\self_play_model.pth",
    [string] $TrainingCheckpoint = "",
    [string] $ResumeFrom = "",
    [int] $RuleThreads = 0,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

if ($RuleThreads -gt 0) {
    $env:RAYON_NUM_THREADS = [string] $RuleThreads
}

$scriptArgs = @(
    "-m", "mahjong_ai.training.self_play",
    "--epochs", $Epochs,
    "--games-per-epoch", $GamesPerEpoch,
    "--parallel-games", $ParallelGames,
    "--inference-batch-size", $InferenceBatchSize,
    "--ready-start-rate", $ReadyStartRate,
    "--batch-size", $BatchSize,
    "--train-steps", $TrainSteps,
    "--min-replay", $MinReplay,
    "--output-checkpoint", $OutputCheckpoint
)

if ($TrainingCheckpoint) {
    $scriptArgs += @("--training-checkpoint", $TrainingCheckpoint)
}

if ($ResumeFrom) {
    $scriptArgs += @("--resume-from", $ResumeFrom)
}

Invoke-ProjectPython @scriptArgs @ExtraArgs
