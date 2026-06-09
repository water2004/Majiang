import argparse
import random
from pathlib import Path

import torch
from tqdm import tqdm

from mahjong_ai.agent import MahjongAgent
from mahjong_ai.game import TileWall
from mahjong_ai.model import DiscardValueNetwork, device
from mahjong_ai.paths import CHECKPOINT_DIR


def play_evaluation_game(models):
    players = [MahjongAgent() for _ in range(4)]
    wall = TileWall()

    for player in players:
        for _ in range(13):
            player.hand.add_card(wall.draw())

    for player, model in zip(players, models):
        player.update_model(model)

    winner = None
    current_player = random.randrange(4)
    while not wall.empty() and winner is None:
        card = wall.draw()
        if card is None:
            break

        if players[current_player].draw_tile(card):
            winner = current_player
        else:
            action, _ = players[current_player].choose_and_discard(wall.discarded.data)
            claimed = False

            for offset in range(1, 4):
                opponent_index = (current_player + offset) % 4
                claim = players[opponent_index].claim_discard(action, wall.discarded.data)
                if claim == "hu":
                    winner = opponent_index
                    claimed = True
                    break

            if not claimed:
                wall.discarded.add_card(action)

        if winner is not None:
            break
        current_player = (current_player + 1) % 4

    return winner


def load_model(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    model = DiscardValueNetwork().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Evaluate a candidate model against a baseline model.")
    parser.add_argument("--candidate", type=str, default=str(CHECKPOINT_DIR / "self_play_model.pth"))
    parser.add_argument("--baseline", type=str, default=str(CHECKPOINT_DIR / "base_model.pth"))
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    random.seed(args.seed)
    candidate = load_model(args.candidate)
    baseline = load_model(args.baseline)

    seat_wins = [0] * 4
    candidate_wins = 0
    baseline_wins = 0
    finished_games = 0
    draws = 0
    progress = tqdm(range(args.games))
    for game_index in progress:
        candidate_seat = game_index % 4
        models = [baseline, baseline, baseline, baseline]
        models[candidate_seat] = candidate

        winner = play_evaluation_game(models)
        if winner is not None:
            seat_wins[winner] += 1
            finished_games += 1
            if winner == candidate_seat:
                candidate_wins += 1
            else:
                baseline_wins += 1
        else:
            draws += 1

        progress.set_description(
            f"candidate: {candidate_wins}, baseline: {baseline_wins}, draws: {draws}"
        )

    for seat_index, count in enumerate(seat_wins):
        print(f"seat {seat_index}: {count} wins")
    print(f"candidate wins: {candidate_wins}")
    print(f"baseline wins: {baseline_wins}")
    print(f"draws: {draws}")
    print(f"candidate win rate: {candidate_wins / args.games:.3f}")
    print(f"finished game rate: {finished_games / args.games:.3f}")


if __name__ == "__main__":
    main()
