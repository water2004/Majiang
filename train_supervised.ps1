param(
    [int] $Epochs = 50,
    [int] $DataSize = 8192,
    [int] $BatchSize = 1024,
    [double] $LearningRate = 4e-4,
    [string] $BestCheckpoint = "artifacts\checkpoints\base_model.pth",
    [string] $FinalCheckpoint = "artifacts\checkpoints\base_model_final.pth",
    [string] $TrainingCheckpoint = "",
    [string] $ResumeFrom = "",
    [string] $PlotPath = "artifacts\plots\supervised_loss.png",
    [switch] $RegenerateDataEachEpoch,
    [int] $RuleThreads = 0,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraArgs = @()
)

. "$PSScriptRoot\scripts\common.ps1"

if ($RuleThreads -gt 0) {
    $env:RAYON_NUM_THREADS = [string] $RuleThreads
}

$scriptArgs = @(
    "-m", "mahjong_ai.training.supervised",
    "--epochs", $Epochs,
    "--data-size", $DataSize,
    "--batch-size", $BatchSize,
    "--lr", $LearningRate,
    "--best-checkpoint", $BestCheckpoint,
    "--final-checkpoint", $FinalCheckpoint,
    "--plot-path", $PlotPath
)

if ($RegenerateDataEachEpoch) {
    $scriptArgs += "--regenerate-data-each-epoch"
}

if ($TrainingCheckpoint) {
    $scriptArgs += @("--training-checkpoint", $TrainingCheckpoint)
}

if ($ResumeFrom) {
    $scriptArgs += @("--resume-from", $ResumeFrom)
}

Invoke-ProjectPython @scriptArgs @ExtraArgs
