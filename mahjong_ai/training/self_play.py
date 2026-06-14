import argparse
import os
import random
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from mahjong_ai.agent import MahjongAgent
from mahjong_ai.checkpoints import atomic_torch_save, load_training_state, save_training_state, training_state_path
from mahjong_ai.features import (
    ACTION_AN_GANG,
    ACTION_DISCARD,
    ACTION_HU,
    ACTION_MING_GANG,
    ACTION_PASS,
    ACTION_PENG,
    ACTION_READY,
    LOSE_PENALTY,
    PHASE_CLAIM,
    WIN_REWARD,
    action_rewards_for_actions,
    build_action_state,
    build_action_states,
    expected_future_values,
    predict_state_values,
)
from mahjong_ai.game import TileWall
from mahjong_ai.model import ActionValueNetwork, device
from mahjong_ai.paths import CHECKPOINT_DIR, LOG_DIR, PLOT_DIR, ensure_parent
from mahjong_ai.replay import PrioritizedReplayBuffer
from mahjong_ai.rules import card_to_index, count_waiting_tiles, index_to_card, winning_draw_indices


@dataclass
class TrainingGameState:
    players: list[MahjongAgent]
    wall: TileWall
    last_decision: list[np.ndarray | None]
    current_player: int
    winner: int | None = None
    done: bool = False


@dataclass
class PendingDecision:
    game: TrainingGameState
    player_index: int
    hand_before: np.ndarray
    discards_before: np.ndarray
    actions: list[tuple[int, int]]
    meld_count: int
    ready: bool
    drawn_index: int
    value_span: tuple[int, int] | None = None
    chosen_action: tuple[int, int] | None = None


@dataclass
class PendingTransition:
    state: np.ndarray
    hand_before: np.ndarray
    action: tuple[int, int]
    hand_after: np.ndarray
    next_discards: np.ndarray
    rest_counts: np.ndarray
    meld_count: int = 0
    ready: bool = False
    terminal_win: bool = False
    terminal_loss: bool = False
    winner_last_decision: np.ndarray | None = None


@dataclass
class PendingClaimSpec:
    opponent_index: int
    opponent: MahjongAgent
    actions: list[tuple[int, int]]
    states: np.ndarray
    start: int = 0
    end: int = 0


@dataclass
class PendingTurnResolution:
    game: TrainingGameState
    player: MahjongAgent
    decision: PendingDecision
    state: np.ndarray
    action: tuple[int, int]
    action_card: str
    hand_after: np.ndarray
    next_discards: np.ndarray
    claim_specs: list[PendingClaimSpec]
    claims: list[tuple[int, tuple[int, int], np.ndarray, np.ndarray, int, bool]]


@dataclass
class RewardStats:
    total: float = 0.0
    count: int = 0

    def add(self, value):
        self.total += float(value)
        self.count += 1

    @property
    def average(self):
        return self.total / self.count if self.count else float("nan")


SEQUENCE_STARTS = tuple(range(0, 7)) + tuple(range(9, 16)) + tuple(range(18, 25))


def make_training_game(model, ready_start_rate=0.0):
    players = [MahjongAgent() for _ in range(4)]
    wall = TileWall()
    ready_player = random.randrange(4) if random.random() < ready_start_rate else None

    for player_index, player in enumerate(players):
        if player_index == ready_player:
            continue
        for _ in range(13):
            player.hand.add_card(wall.draw())
        player.update_model(model)

    if ready_player is not None:
        ready_hand = _sample_ready_hand(wall.rest.data)
        if ready_hand is None:
            for _ in range(13):
                players[ready_player].hand.add_card(wall.draw())
        else:
            players[ready_player].hand.data = ready_hand
            players[ready_player].ready = True
            for tile_index, count in enumerate(ready_hand):
                for _ in range(int(count)):
                    wall.rest.remove_index(tile_index)
        players[ready_player].update_model(model)

    return TrainingGameState(
        players=players,
        wall=wall,
        last_decision=[None] * 4,
        current_player=random.randrange(4),
    )


def play_training_games(
    replay_buffer,
    model,
    target_net,
    epsilon,
    gamma,
    num_games,
    inference_batch_size=8192,
    ready_start_rate=0.0,
    reward_stats=None,
):
    """Run several self-play games in lockstep and batch neural-network calls."""
    games = [make_training_game(model, ready_start_rate=ready_start_rate) for _ in range(num_games)]
    finished_games = 0
    experience_states = []
    experience_targets = []
    experience_errors = []
    transitions = []

    while True:
        active_games = [game for game in games if not game.done]
        if not active_games:
            break

        decisions = []
        exploit_state_batches = []
        cursor = 0

        for game in active_games:
            card = game.wall.draw()
            if card is None:
                game.done = True
                continue

            player = game.players[game.current_player]
            if player.draw_tile(card):
                game.winner = game.current_player
                game.done = True
                finished_games += 1
                if _append_terminal_reward(
                    game.last_decision[game.current_player],
                    experience_states,
                    experience_targets,
                    experience_errors,
                ) and reward_stats is not None:
                    reward_stats.add(WIN_REWARD)
                continue

            actions = player.legal_turn_actions()
            if len(actions) == 0:
                game.done = True
                continue

            decision = PendingDecision(
                game=game,
                player_index=game.current_player,
                hand_before=player.hand.data.copy(),
                discards_before=game.wall.discarded.data.copy(),
                actions=actions,
                meld_count=player.meld_count,
                ready=player.ready,
                drawn_index=player.drawn_index,
            )

            if random.random() < epsilon:
                decision.chosen_action = actions[np.random.randint(len(actions))]
            else:
                states = build_action_states(
                    decision.hand_before,
                    decision.discards_before,
                    actions,
                    meld_count=player.meld_count,
                    ready=player.ready,
                    drawn_index=player.drawn_index,
                    meld_counts=player.meld_tile_counts,
                )
                exploit_state_batches.append(states)
                decision.value_span = (cursor, cursor + len(actions))
                cursor += len(actions)

            decisions.append(decision)

        if exploit_state_batches:
            values = predict_state_values(
                model,
                np.vstack(exploit_state_batches),
                device,
                batch_size=inference_batch_size,
            )
            for decision in decisions:
                if decision.chosen_action is None:
                    start, end = decision.value_span
                    local_values = values[start:end]
                    decision.chosen_action = decision.actions[int(np.argmax(local_values))]

        resolved_transitions, newly_finished = _apply_decisions_with_batched_claims(decisions)
        finished_games += newly_finished
        transitions.extend(resolved_transitions)

    if transitions:
        rewards = action_rewards_for_actions(
            [transition.hand_before for transition in transitions],
            [transition.action for transition in transitions],
        )

        non_terminal_transitions = [
            transition for transition in transitions if not transition.terminal_loss and not transition.terminal_win
        ]
        future_values = expected_future_values(
            target_net,
            [
                (transition.hand_after, transition.next_discards, transition.rest_counts)
                if transition.meld_count == 0 and not transition.ready
                else (
                    transition.hand_after,
                    transition.next_discards,
                    transition.rest_counts,
                    transition.meld_count,
                    transition.ready,
                )
                for transition in non_terminal_transitions
            ],
            device,
            inference_batch_size=inference_batch_size,
        )
        future_by_transition = dict(zip(map(id, non_terminal_transitions), future_values))

        for transition, reward in zip(transitions, rewards):
            if transition.terminal_win:
                target_value = WIN_REWARD
                if reward_stats is not None:
                    reward_stats.add(WIN_REWARD)
            elif transition.terminal_loss:
                target_value = float(reward) + LOSE_PENALTY
                if reward_stats is not None:
                    reward_stats.add(target_value)
                if transition.winner_last_decision is not None:
                    if _append_terminal_reward(
                        transition.winner_last_decision,
                        experience_states,
                        experience_targets,
                        experience_errors,
                    ) and reward_stats is not None:
                        reward_stats.add(WIN_REWARD)
            else:
                target_value = float(reward) + gamma * float(future_by_transition[id(transition)])
                if reward_stats is not None:
                    reward_stats.add(reward)

            experience_states.append(transition.state)
            experience_targets.append(target_value)
            experience_errors.append(abs(target_value))

    if experience_states:
        replay_buffer.add_many(
            np.stack(experience_states),
            np.asarray(experience_targets, dtype=np.float32),
            np.asarray(experience_errors, dtype=np.float32),
        )

    return finished_games


def _sample_ready_hand(available_counts, max_attempts=200):
    """Sample a 13-tile hand with at least one live winning draw."""
    available = np.asarray(available_counts, dtype=np.int32)
    for _ in range(max_attempts):
        complete_hand = _sample_standard_win(available)
        if complete_hand is None:
            continue

        removable_indices = np.flatnonzero(complete_hand > 0)
        np.random.shuffle(removable_indices)
        for tile_index in removable_indices:
            hand = complete_hand.copy()
            hand[tile_index] -= 1
            rest_after_hand = available - hand
            if np.any(rest_after_hand < 0):
                continue
            if count_waiting_tiles(hand) > 0 and winning_draw_indices(hand, rest_after_hand):
                return hand.astype(np.int32)
    return None


def _sample_standard_win(available_counts):
    counts = np.zeros(34, dtype=np.int32)
    available = np.asarray(available_counts, dtype=np.int32)

    pair_index = random.randrange(34)
    if available[pair_index] < 2:
        return None
    counts[pair_index] += 2

    for _ in range(4):
        if random.random() < 0.35:
            tile_index = random.randrange(34)
            add_indices = (tile_index, tile_index, tile_index)
        else:
            start = random.choice(SEQUENCE_STARTS)
            add_indices = (start, start + 1, start + 2)

        for tile_index in add_indices:
            counts[tile_index] += 1
            if counts[tile_index] > available[tile_index]:
                return None

    return counts if int(counts.sum()) == 14 else None


def _append_terminal_reward(last_decision, states, targets, errors):
    if last_decision is None:
        return False
    states.append(last_decision)
    targets.append(WIN_REWARD)
    errors.append(WIN_REWARD)
    return True


def _apply_decisions_with_batched_claims(decisions):
    transitions = []
    resolutions = []
    claim_state_batches = []
    cursor = 0
    newly_finished = 0

    for decision in decisions:
        was_done = decision.game.done
        result = _prepare_turn_resolution(decision)
        if isinstance(result, list):
            transitions.extend(result)
        elif result is not None:
            for spec in result.claim_specs:
                spec.start = cursor
                spec.end = cursor + len(spec.actions)
                claim_state_batches.append(spec.states)
                cursor = spec.end
            resolutions.append(result)
        if not was_done and decision.game.done and decision.game.winner is not None:
            newly_finished += 1

    if claim_state_batches:
        values = predict_state_values(
            decisions[0].game.players[decisions[0].player_index].model,
            np.vstack(claim_state_batches),
            device,
        )
        for resolution in resolutions:
            for spec in resolution.claim_specs:
                best_offset = int(np.argmax(values[spec.start:spec.end]))
                claim_action = tuple(map(int, spec.actions[best_offset]))
                if claim_action[0] == ACTION_PASS:
                    continue
                resolution.claims.append(
                    (
                        spec.opponent_index,
                        claim_action,
                        spec.states[best_offset].copy(),
                        spec.opponent.hand.data.copy(),
                        spec.opponent.meld_count,
                        spec.opponent.ready,
                    )
                )

    for resolution in resolutions:
        was_done = resolution.game.done
        transitions.extend(_resolve_claims_for_turn(resolution))
        if not was_done and resolution.game.done and resolution.game.winner is not None:
            newly_finished += 1

    return transitions, newly_finished


def _apply_discard_and_claims(decision):
    result = _prepare_turn_resolution(decision)
    if isinstance(result, list):
        return result
    if result is None:
        return []
    result.claims = _choose_claims_batched(
        result.game,
        result.decision.player_index,
        result.action_card,
        result.next_discards,
        result.action[1],
    )
    return _resolve_claims_for_turn(result)


def _prepare_turn_resolution(decision):
    game = decision.game
    player = game.players[decision.player_index]
    action = tuple(map(int, decision.chosen_action))
    action_type, action_tile = action

    state = build_action_state(
        decision.hand_before,
        decision.discards_before,
        action,
        meld_count=decision.meld_count,
        ready=decision.ready,
        drawn_index=decision.drawn_index,
        meld_counts=player.meld_tile_counts,
    )
    game.last_decision[decision.player_index] = state

    if action_type == ACTION_AN_GANG:
        player.apply_turn_action(action)
        game.wall.discarded.data[action_tile] += 4
        return [PendingTransition(
            state=state,
            hand_before=decision.hand_before,
            action=action,
            hand_after=player.hand.data.copy(),
            next_discards=game.wall.discarded.data.copy(),
            rest_counts=game.wall.rest.data.copy(),
            meld_count=player.meld_count,
            ready=player.ready,
        )]

    if action_type not in (ACTION_DISCARD, ACTION_READY):
        return None

    action_card = player.apply_turn_action(action)
    hand_after = player.hand.data.copy()
    next_discards = decision.discards_before.copy()
    next_discards[action_tile] += 1

    claim_specs = []
    for offset in range(1, 4):
        opponent_index = (decision.player_index + offset) % 4
        opponent = game.players[opponent_index]
        actions = opponent.legal_claim_actions(action_card)
        if not actions:
            continue
        states = build_action_states(
            opponent.hand.data,
            next_discards,
            actions,
            phase=PHASE_CLAIM,
            meld_count=opponent.meld_count,
            ready=opponent.ready,
            drawn_index=opponent.drawn_index,
            last_discard=action_tile,
            meld_counts=opponent.meld_tile_counts,
        )
        claim_specs.append(PendingClaimSpec(opponent_index, opponent, actions, states))

    return PendingTurnResolution(
        game=game,
        player=player,
        decision=decision,
        state=state,
        action=action,
        action_card=action_card,
        hand_after=hand_after,
        next_discards=next_discards,
        claim_specs=claim_specs,
        claims=[],
    )


def _resolve_claims_for_turn(resolution):
    game = resolution.game
    player = resolution.player
    decision = resolution.decision
    state = resolution.state
    action = resolution.action
    action_card = resolution.action_card
    action_tile = action[1]
    hand_after = resolution.hand_after
    next_discards = resolution.next_discards
    claims = resolution.claims

    for opponent_index, claim_action, claim_state, claim_hand_before, claim_meld_count, claim_ready in claims:
        if claim_action[0] == ACTION_HU:
            game.players[opponent_index].apply_claim_action(claim_action, action_card, game.wall.discarded.data)
            game.winner = opponent_index
            game.done = True
            return [
                PendingTransition(
                    state=state,
                    hand_before=decision.hand_before,
                    action=action,
                    hand_after=hand_after,
                    next_discards=next_discards,
                    rest_counts=game.wall.rest.data.copy(),
                    meld_count=player.meld_count,
                    ready=player.ready,
                    terminal_loss=True,
                ),
                PendingTransition(
                    state=claim_state,
                    hand_before=claim_hand_before,
                    action=claim_action,
                    hand_after=game.players[opponent_index].hand.data.copy(),
                    next_discards=next_discards,
                    rest_counts=game.wall.rest.data.copy(),
                    meld_count=claim_meld_count,
                    ready=claim_ready,
                    terminal_win=True,
                ),
            ]

    for opponent_index, claim_action, claim_state, claim_hand_before, claim_meld_count, claim_ready in claims:
        if claim_action[0] == ACTION_MING_GANG:
            game.players[opponent_index].apply_claim_action(claim_action, action_card, game.wall.discarded.data)
            game.wall.discarded.data[action_tile] += 4
            game.current_player = opponent_index
            final_discards = game.wall.discarded.data.copy()
            return [
                PendingTransition(
                    state=state,
                    hand_before=decision.hand_before,
                    action=action,
                    hand_after=hand_after,
                    next_discards=final_discards,
                    rest_counts=game.wall.rest.data.copy(),
                    meld_count=player.meld_count,
                    ready=player.ready,
                ),
                PendingTransition(
                    state=claim_state,
                    hand_before=claim_hand_before,
                    action=claim_action,
                    hand_after=game.players[opponent_index].hand.data.copy(),
                    next_discards=final_discards,
                    rest_counts=game.wall.rest.data.copy(),
                    meld_count=game.players[opponent_index].meld_count,
                    ready=game.players[opponent_index].ready,
                ),
            ]
        if claim_action[0] == ACTION_PENG:
            applied_claim = game.players[opponent_index].apply_claim_action(claim_action, action_card, game.wall.discarded.data)
            if not applied_claim or "discard" not in applied_claim:
                continue
            discard_card = applied_claim["discard"]
            discard_index = int(card_to_index(discard_card))
            game.wall.discarded.data[action_tile] += 3
            game.wall.discarded.add_index(discard_index)
            game.current_player = (opponent_index + 1) % 4
            final_discards = game.wall.discarded.data.copy()
            return [
                PendingTransition(
                    state=state,
                    hand_before=decision.hand_before,
                    action=action,
                    hand_after=hand_after,
                    next_discards=final_discards,
                    rest_counts=game.wall.rest.data.copy(),
                    meld_count=player.meld_count,
                    ready=player.ready,
                ),
                PendingTransition(
                    state=claim_state,
                    hand_before=claim_hand_before,
                    action=claim_action,
                    hand_after=game.players[opponent_index].hand.data.copy(),
                    next_discards=final_discards,
                    rest_counts=game.wall.rest.data.copy(),
                    meld_count=game.players[opponent_index].meld_count,
                    ready=game.players[opponent_index].ready,
                ),
            ]

    game.wall.discarded.add_index(action_tile)
    game.current_player = (decision.player_index + 1) % 4
    return [PendingTransition(
        state=state,
        hand_before=decision.hand_before,
        action=action,
        hand_after=hand_after,
        next_discards=game.wall.discarded.data.copy(),
        rest_counts=game.wall.rest.data.copy(),
        meld_count=player.meld_count,
        ready=player.ready,
    )]


def _choose_claims_batched(game, discarder_index, discard_card, visible_counts, discard_index):
    claim_specs = []
    state_batches = []
    cursor = 0
    for offset in range(1, 4):
        opponent_index = (discarder_index + offset) % 4
        opponent = game.players[opponent_index]
        actions = opponent.legal_claim_actions(discard_card)
        if not actions:
            continue
        states = build_action_states(
            opponent.hand.data,
            visible_counts,
            actions,
            phase=PHASE_CLAIM,
            meld_count=opponent.meld_count,
            ready=opponent.ready,
            drawn_index=opponent.drawn_index,
            last_discard=discard_index,
            meld_counts=opponent.meld_tile_counts,
        )
        state_batches.append(states)
        claim_specs.append((opponent_index, opponent, actions, states, cursor, cursor + len(actions)))
        cursor += len(actions)

    if not state_batches:
        return []

    values = predict_state_values(
        game.players[discarder_index].model,
        np.vstack(state_batches),
        device,
    )
    claims = []
    for opponent_index, opponent, actions, states, start, end in claim_specs:
        best_offset = int(np.argmax(values[start:end]))
        claim_action = tuple(map(int, actions[best_offset]))
        if claim_action[0] == ACTION_PASS:
            continue
        claims.append(
            (
                opponent_index,
                claim_action,
                states[best_offset].copy(),
                opponent.hand.data.copy(),
                opponent.meld_count,
                opponent.ready,
            )
        )
    return claims


def _restore_rng_state(state):
    rng_state = state.get("rng_state")
    if not rng_state:
        return
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"].cpu())
    if torch.cuda.is_available() and rng_state.get("torch_cuda"):
        torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["torch_cuda"]])


def _current_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _save_self_play_training_state(
    path,
    args,
    next_epoch,
    model,
    target_net,
    optimizer,
    scheduler,
    replay_buffer,
    loss_history,
    finished_rate_history,
    reward_history,
    games_per_second_history,
    best_loss,
):
    save_training_state(
        path,
        {
            "kind": "self_play_training_state",
            "version": 1,
            "args": vars(args),
            "next_epoch": next_epoch,
            "model": model.state_dict(),
            "target_net": target_net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "replay_buffer": replay_buffer.state_dict(),
            "loss_history": loss_history,
            "finished_rate_history": finished_rate_history,
            "reward_history": reward_history,
            "games_per_second_history": games_per_second_history,
            "best_loss": best_loss,
            "rng_state": _current_rng_state(),
        },
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Self-play DQN training for Mahjong discard model.")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--games-per-epoch", type=int, default=32)
    parser.add_argument("--parallel-games", type=int, default=16)
    parser.add_argument("--inference-batch-size", type=int, default=8192)
    parser.add_argument("--ready-start-rate", type=float, default=0.35)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--train-steps", type=int, default=4)
    parser.add_argument("--capacity", type=int, default=100000)
    parser.add_argument("--min-replay", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--epsilon-start", type=float, default=0.35)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--epsilon-decay", type=float, default=600)
    parser.add_argument("--base-checkpoint", type=str, default=str(CHECKPOINT_DIR / "base_model.pth"))
    parser.add_argument("--output-checkpoint", type=str, default=str(CHECKPOINT_DIR / "self_play_model.pth"))
    parser.add_argument("--training-checkpoint", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--plot-path", type=str, default=str(PLOT_DIR / "self_play_progress.png"))
    parser.add_argument("--history-path", type=str, default=str(LOG_DIR / "self_play_history.npy"))
    parser.add_argument("--plot-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    output_checkpoint = ensure_parent(args.output_checkpoint)
    training_checkpoint = ensure_parent(
        args.training_checkpoint or training_state_path(output_checkpoint)
    )
    plot_path = ensure_parent(args.plot_path)
    history_path = ensure_parent(args.history_path)

    model = ActionValueNetwork().to(device)
    target_net = ActionValueNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * 0.05,
    )
    replay_buffer = PrioritizedReplayBuffer(capacity=args.capacity, device=device)
    loss_history = []
    finished_rate_history = []
    reward_history = []
    games_per_second_history = []
    best_loss = float("inf")
    start_epoch = 0

    if args.resume_from:
        state = load_training_state(args.resume_from, map_location=device)
        if state.get("kind") != "self_play_training_state":
            raise ValueError(f"not a self-play training checkpoint: {args.resume_from}")

        saved_args = state.get("args", {})
        saved_capacity = saved_args.get("capacity")
        if saved_capacity is not None and int(saved_capacity) > int(args.capacity):
            raise ValueError(
                f"resume checkpoint capacity is {saved_capacity}, but current capacity is {args.capacity}. "
                "Use a capacity at least as large as the checkpoint."
            )
        if saved_capacity is not None and int(saved_capacity) < int(args.capacity):
            print(f"Expanding replay capacity from {saved_capacity} to {args.capacity}.")

        model.load_state_dict(state["model"])
        target_net.load_state_dict(state["target_net"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        replay_buffer.load_state_dict(state["replay_buffer"])
        loss_history = list(state["loss_history"])
        finished_rate_history = list(state["finished_rate_history"])
        reward_history = list(state["reward_history"])
        games_per_second_history = list(state["games_per_second_history"])
        best_loss = float(state["best_loss"])
        start_epoch = int(state["next_epoch"])
        _restore_rng_state(state)
        print(f"Resumed self-play training from {args.resume_from} at epoch {start_epoch}")
    else:
        if args.base_checkpoint and os.path.exists(args.base_checkpoint):
            model.load_state_dict(torch.load(args.base_checkpoint, map_location=device, weights_only=True))
            print(f"Loaded base checkpoint: {args.base_checkpoint}")
        target_net.load_state_dict(model.state_dict())

    target_net.eval()
    progress = tqdm(range(start_epoch, args.epochs))

    for epoch in progress:
        epoch_started = time.perf_counter()
        epsilon = args.epsilon_end + (args.epsilon_start - args.epsilon_end) * np.exp(
            -epoch / args.epsilon_decay
        )
        finished_games = 0
        reward_stats = RewardStats()

        model.eval()
        games_left = args.games_per_epoch
        while games_left > 0:
            batch_games = min(max(1, args.parallel_games), games_left)
            finished_games += play_training_games(
                replay_buffer,
                model,
                target_net,
                epsilon,
                args.gamma,
                batch_games,
                inference_batch_size=args.inference_batch_size,
                ready_start_rate=args.ready_start_rate,
                reward_stats=reward_stats,
            )
            games_left -= batch_games

        epoch_losses = []
        if len(replay_buffer) >= max(args.batch_size, args.min_replay):
            model.train()
            for _ in range(args.train_steps):
                (input_vec, targets), indices, weights = replay_buffer.sample(args.batch_size)
                current_q = model(input_vec).squeeze(-1)
                losses = F.smooth_l1_loss(current_q, targets, reduction="none")
                loss = (losses * weights).mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                with torch.no_grad():
                    replay_buffer.update_priorities(indices, current_q - targets)
                epoch_losses.append(float(loss.item()))

            with torch.no_grad():
                for target_param, model_param in zip(target_net.parameters(), model.parameters()):
                    target_param.data.mul_(1.0 - args.tau).add_(model_param.data, alpha=args.tau)

        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        scheduler.step()

        elapsed = max(time.perf_counter() - epoch_started, 1e-6)
        games_per_second = args.games_per_epoch / elapsed
        finished_rate = (finished_games / args.games_per_epoch) * 100.0
        draw_rate = 100.0 - finished_rate
        avg_reward = reward_stats.average
        loss_history.append(avg_loss)
        finished_rate_history.append(finished_rate)
        reward_history.append(avg_reward)
        games_per_second_history.append(games_per_second)

        if epoch_losses and avg_loss < best_loss:
            best_loss = avg_loss
            atomic_torch_save(model.state_dict(), output_checkpoint)

        if (epoch + 1) % args.plot_every == 0 or epoch == 0:
            _save_training_outputs(
                loss_history,
                finished_rate_history,
                reward_history,
                games_per_second_history,
                plot_path,
                history_path,
            )

        _save_self_play_training_state(
            training_checkpoint,
            args,
            epoch + 1,
            model,
            target_net,
            optimizer,
            scheduler,
            replay_buffer,
            loss_history,
            finished_rate_history,
            reward_history,
            games_per_second_history,
            best_loss,
        )

        loss_text = "warmup" if np.isnan(avg_loss) else f"{avg_loss:.4f}"
        reward_text = "n/a" if np.isnan(avg_reward) else f"{avg_reward:.3f}"
        progress.set_description(
            f"finish: {finished_rate:.1f}%, draw: {draw_rate:.1f}%, "
            f"reward: {reward_text}, loss: {loss_text}, eps: {epsilon:.3f}, buf: {len(replay_buffer)}, "
            f"{games_per_second:.2f} games/s"
        )

    atomic_torch_save(model.state_dict(), output_checkpoint)
    _save_self_play_training_state(
        training_checkpoint,
        args,
        args.epochs,
        model,
        target_net,
        optimizer,
        scheduler,
        replay_buffer,
        loss_history,
        finished_rate_history,
        reward_history,
        games_per_second_history,
        best_loss,
    )
    _save_training_outputs(
        loss_history,
        finished_rate_history,
        reward_history,
        games_per_second_history,
        plot_path,
        history_path,
    )
    print(f"Saved checkpoint: {output_checkpoint}")
    print(f"Saved training checkpoint: {training_checkpoint}")


def _save_training_outputs(
    loss_history,
    finished_rate_history,
    reward_history,
    games_per_second_history,
    plot_path,
    history_path,
):
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(loss_history, color="tab:blue", label="Loss")
    plt.title("Self-Play Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(finished_rate_history, color="tab:red", label="Finished Games")
    plt.title("Finished Game Rate")
    plt.xlabel("Epoch")
    plt.ylabel("Rate (%)")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(reward_history, color="tab:green", label="Average Reward")
    plt.title("Average Reward")
    plt.xlabel("Epoch")
    plt.ylabel("Reward/action")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    np.save(
        history_path,
        {
            "epoch": list(range(len(loss_history))),
            "loss": loss_history,
            "finished_rate": finished_rate_history,
            "avg_reward": reward_history,
            "games_per_second": games_per_second_history,
        },
    )


if __name__ == "__main__":
    main()
