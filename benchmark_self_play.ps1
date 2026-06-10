param(
    [int] $Games = 32,
    [int] $ParallelGames = 16,
    [int] $InferenceBatchSize = 8192,
    [double] $ReadyStartRate = 0.35,
    [double] $Epsilon = 0.35,
    [double] $Gamma = 0.95,
    [int] $RuleThreads = 0,
    [int] $Seed = 2026
)

. "$PSScriptRoot\scripts\common.ps1"

if ($RuleThreads -gt 0) {
    $env:RAYON_NUM_THREADS = [string] $RuleThreads
}

$env:MAJIANG_BENCH_GAMES = [string] $Games
$env:MAJIANG_BENCH_PARALLEL_GAMES = [string] $ParallelGames
$env:MAJIANG_BENCH_INFERENCE_BATCH_SIZE = [string] $InferenceBatchSize
$env:MAJIANG_BENCH_READY_START_RATE = [string] $ReadyStartRate
$env:MAJIANG_BENCH_EPSILON = [string] $Epsilon
$env:MAJIANG_BENCH_GAMMA = [string] $Gamma
$env:MAJIANG_BENCH_SEED = [string] $Seed

$pythonCode = @'
import os
import random
import time

import numpy as np
import torch

from mahjong_ai.model import DiscardValueNetwork, device
from mahjong_ai.replay import PrioritizedReplayBuffer
from mahjong_ai.training.self_play import play_training_games


def read_int(name):
    return int(os.environ[name])


def read_float(name):
    return float(os.environ[name])


games = read_int("MAJIANG_BENCH_GAMES")
parallel_games = read_int("MAJIANG_BENCH_PARALLEL_GAMES")
inference_batch_size = read_int("MAJIANG_BENCH_INFERENCE_BATCH_SIZE")
ready_start_rate = read_float("MAJIANG_BENCH_READY_START_RATE")
epsilon = read_float("MAJIANG_BENCH_EPSILON")
gamma = read_float("MAJIANG_BENCH_GAMMA")
seed = read_int("MAJIANG_BENCH_SEED")

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

model = DiscardValueNetwork().to(device)
target = DiscardValueNetwork().to(device)
target.load_state_dict(model.state_dict())
replay = PrioritizedReplayBuffer(capacity=max(2048, games * 256), device=device)

started = time.perf_counter()
finished_games = 0
games_left = games
while games_left > 0:
    batch_games = min(max(1, parallel_games), games_left)
    finished_games += play_training_games(
        replay,
        model,
        target,
        epsilon=epsilon,
        gamma=gamma,
        num_games=batch_games,
        inference_batch_size=inference_batch_size,
        ready_start_rate=ready_start_rate,
    )
    games_left -= batch_games

elapsed = max(time.perf_counter() - started, 1e-9)
print(f"device: {device}")
print(f"games: {games}")
print(f"parallel_games: {parallel_games}")
print(f"inference_batch_size: {inference_batch_size}")
print(f"ready_start_rate: {ready_start_rate}")
print(f"finished_games: {finished_games}")
print(f"replay_entries: {len(replay)}")
print(f"elapsed_seconds: {elapsed:.3f}")
print(f"throughput: {games / elapsed:.2f} games/s")
'@

Push-Location $ProjectRoot
try {
    $pythonCode | & $PythonExe -
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
