param(
    [int] $Epochs = 2000,
    [int] $GamesPerEpoch = 32,
    [int] $ParallelGames = 16,
    [int] $InferenceBatchSize = 8192,
    [double] $ReadyStartRate = 0.35,
    [int] $BatchSize = 512,
    [int] $TrainSteps = 4,
    [int] $Capacity = 100000,
    [int] $MinReplay = 2048,
    [string] $BaseCheckpoint = "artifacts\checkpoints\base_model.pth",
    [string] $OutputCheckpoint = "artifacts\checkpoints\self_play_model.pth",
    [string] $TrainingCheckpoint = "",
    [string] $ResumeFrom = "",
    [string] $PlotPath = "artifacts\plots\self_play_progress.png",
    [string] $HistoryPath = "artifacts\logs\self_play_history.npy",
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
    "--capacity", $Capacity,
    "--min-replay", $MinReplay,
    "--base-checkpoint", $BaseCheckpoint,
    "--output-checkpoint", $OutputCheckpoint,
    "--plot-path", $PlotPath,
    "--history-path", $HistoryPath
)

if ($TrainingCheckpoint) {
    $scriptArgs += @("--training-checkpoint", $TrainingCheckpoint)
}

if ($ResumeFrom) {
    $scriptArgs += @("--resume-from", $ResumeFrom)
}

Invoke-ProjectPython @scriptArgs @ExtraArgs
