import numpy as np
import torch

from mahjong_ai.rules import (
    card_to_index,
    check_win,
    check_win_with_melds,
    discard_reward_for_action as rules_discard_reward_for_action,
    discard_rewards_for_actions as rules_discard_rewards_for_actions,
    turn_action_pairs,
    winning_draw_indices,
    winning_draw_indices_with_melds,
)


WIN_REWARD = 5.0
LOSE_PENALTY = -5.0
TURN_PENALTY = -0.01
MAX_TARGET_VALUE = 8.0
ACTION_DISCARD = 0
ACTION_READY = 1
ACTION_PASS = 2
ACTION_HU = 3
ACTION_PENG = 4
ACTION_MING_GANG = 5
ACTION_AN_GANG = 6
ACTION_TYPE_COUNT = 7

PHASE_TURN = 0
PHASE_CLAIM = 1
PHASE_COUNT = 2

NO_TILE = -1
ACTION_STATE_SIZE = 109

ACTION_NAMES = {
    ACTION_DISCARD: "discard",
    ACTION_READY: "ready",
    ACTION_PASS: "pass",
    ACTION_HU: "hu",
    ACTION_PENG: "peng",
    ACTION_MING_GANG: "ming_gang",
    ACTION_AN_GANG: "an_gang",
}


def to_int_counts(counts):
    return np.asarray(counts, dtype=np.int32)


def normalize_action(action_type, tile=NO_TILE):
    if isinstance(action_type, (tuple, list, np.ndarray)):
        return int(action_type[0]), int(action_type[1])
    return int(action_type), int(tile)


def build_action_state(
    hand_counts,
    visible_counts,
    action_type,
    action_tile=NO_TILE,
    phase=PHASE_TURN,
    meld_count=0,
    ready=False,
    drawn_index=NO_TILE,
    last_discard=NO_TILE,
    meld_counts=None,
):
    """Build state + action input for the unified action-value model."""
    action_type, action_tile = normalize_action(action_type, action_tile)
    meld_counts = np.zeros(34, dtype=np.float32) if meld_counts is None else np.asarray(meld_counts, dtype=np.float32)
    state = np.empty(ACTION_STATE_SIZE, dtype=np.float32)
    state[0] = float(action_type)
    state[1] = float(action_tile)
    state[2] = float(phase)
    state[3] = float(meld_count)
    state[4] = 1.0 if ready else 0.0
    state[5] = float(drawn_index)
    state[6] = float(last_discard)
    state[7:41] = np.asarray(hand_counts, dtype=np.float32)
    state[41:75] = np.asarray(visible_counts, dtype=np.float32)
    state[75:109] = meld_counts
    return state


def build_action_states(
    hand_counts,
    visible_counts,
    actions,
    phase=PHASE_TURN,
    meld_count=0,
    ready=False,
    drawn_index=NO_TILE,
    last_discard=NO_TILE,
    meld_counts=None,
):
    """Build a batch of action states for one hand/visible context."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions.reshape(1, 2)
    meld_counts = np.zeros(34, dtype=np.float32) if meld_counts is None else np.asarray(meld_counts, dtype=np.float32)
    states = np.empty((len(actions), ACTION_STATE_SIZE), dtype=np.float32)
    states[:, 0] = actions[:, 0]
    states[:, 1] = actions[:, 1]
    states[:, 2] = float(phase)
    states[:, 3] = float(meld_count)
    states[:, 4] = 1.0 if ready else 0.0
    states[:, 5] = float(drawn_index)
    states[:, 6] = float(last_discard)
    states[:, 7:41] = np.asarray(hand_counts, dtype=np.float32)
    states[:, 41:75] = np.asarray(visible_counts, dtype=np.float32)
    states[:, 75:109] = meld_counts
    return states


def available_discard_indices(hand_counts):
    return np.flatnonzero(np.asarray(hand_counts) > 0).astype(np.int64)


def turn_actions(hand_counts, meld_count=0, ready=False, drawn_index=NO_TILE):
    hand = np.asarray(hand_counts, dtype=np.int32)
    return turn_action_pairs(hand, int(meld_count), bool(ready), int(drawn_index))


def claim_actions(hand_counts, last_discard, meld_count=0, ready=False, can_hu=False):
    actions = [(ACTION_PASS, NO_TILE)]
    tile = int(last_discard)
    if tile < 0:
        return actions
    if can_hu:
        actions.append((ACTION_HU, tile))
    if not ready and meld_count < 4:
        count = int(np.asarray(hand_counts, dtype=np.int32)[tile])
        if count >= 2:
            actions.append((ACTION_PENG, tile))
        if count >= 3:
            actions.append((ACTION_MING_GANG, tile))
    return actions


def action_rewards_for_actions(hand_befores, actions):
    """Batch potential-based discard rewards computed in Rust."""
    hands = np.asarray(hand_befores, dtype=np.int32).reshape(-1, 34)
    normalized = np.asarray([normalize_action(action) for action in actions], dtype=np.int64)
    action_indices = normalized[:, 1]
    action_types = normalized[:, 0]
    if len(hands) != len(action_indices):
        raise ValueError("hand row count must match action count")
    if len(hands) == 0:
        return np.empty(0, dtype=np.float32)

    rewards = np.full(len(hands), TURN_PENALTY, dtype=np.float32)
    discard_mask = (action_types == ACTION_DISCARD) | (action_types == ACTION_READY)
    if not np.any(discard_mask):
        return rewards

    rewards[discard_mask] = np.asarray(
        rules_discard_rewards_for_actions(hands[discard_mask].reshape(-1), action_indices[discard_mask]),
        dtype=np.float32,
    )
    rewards[action_types == ACTION_READY] += 0.02
    return rewards


def discard_rewards_for_actions(hand_befores, actions):
    return action_rewards_for_actions(hand_befores, [(ACTION_DISCARD, int(action)) for action in actions])


@torch.inference_mode()
def predict_state_values(model, states, device, batch_size=8192):
    """Run value-network inference in chunks and return CPU numpy values."""
    states = np.asarray(states, dtype=np.float32)
    if len(states) == 0:
        return np.empty(0, dtype=np.float32)

    model_was_training = model.training
    if model_was_training:
        model.eval()
    values = np.empty(len(states), dtype=np.float32)
    for start in range(0, len(states), batch_size):
        end = min(start + batch_size, len(states))
        input_tensor = torch.as_tensor(states[start:end], dtype=torch.float32, device=device)
        values[start:end] = model(input_tensor).squeeze(-1).detach().cpu().numpy()
    if model_was_training:
        model.train()
    return values


@torch.inference_mode()
def expected_future_values(model, transitions, device, inference_batch_size=8192):
    """Expected next-turn values for many post-discard states in one model batch.

    Each transition is ``(hand_after_discard, discard_counts, rest_counts)`` or
    ``(hand_after_discard, discard_counts, rest_counts, meld_count, ready)``.
    CPU rule checks still happen per possible draw, but all non-terminal action
    evaluations are consolidated into large GPU batches.
    """
    future_values = np.zeros(len(transitions), dtype=np.float32)
    total_tiles = np.zeros(len(transitions), dtype=np.float32)
    spans = []
    cursor = 0
    pending_state_specs = []

    for transition_index, transition in enumerate(transitions):
        if len(transition) == 3:
            hand_after_discard, discard_counts, rest_counts = transition
            meld_count = 0
            ready = False
        else:
            hand_after_discard, discard_counts, rest_counts, meld_count, ready = transition
        rest = np.asarray(rest_counts, dtype=np.float32)
        total = float(rest.sum())
        total_tiles[transition_index] = total
        if total <= 0:
            continue

        hand_after = np.asarray(hand_after_discard, dtype=np.float32)
        discards = np.asarray(discard_counts, dtype=np.float32)
        if int(meld_count) == 0:
            winning_draws = set(winning_draw_indices(to_int_counts(hand_after), to_int_counts(rest)))
        else:
            winning_draws = set(
                winning_draw_indices_with_melds(
                    to_int_counts(hand_after),
                    to_int_counts(rest),
                    int(meld_count),
                )
            )

        live_draws = np.flatnonzero(rest > 0)
        for draw_index in live_draws:
            draw_index = int(draw_index)
            next_hand = hand_after.copy()
            next_hand[draw_index] += 1
            weight = float(rest[draw_index])

            if draw_index in winning_draws:
                future_values[transition_index] += weight * WIN_REWARD
                continue

            next_actions = [(ACTION_DISCARD, draw_index)] if ready else turn_actions(next_hand, int(meld_count), False, draw_index)
            action_count = len(next_actions)
            if action_count == 0:
                continue
            pending_state_specs.append((next_hand, discards, next_actions, draw_index, meld_count, ready))
            spans.append((transition_index, cursor, cursor + action_count, weight))
            cursor += action_count

    if pending_state_specs:
        batched_states = np.empty((cursor, ACTION_STATE_SIZE), dtype=np.float32)
        for (
            (_, start, end, _),
            (next_hand, discards, next_actions, draw_index, meld_count, ready),
        ) in zip(spans, pending_state_specs):
            batched_states[start:end] = build_action_states(
                next_hand,
                discards,
                next_actions,
                phase=PHASE_TURN,
                meld_count=int(meld_count),
                ready=bool(ready),
                drawn_index=draw_index,
            )

        values = predict_state_values(
            model,
            batched_states,
            device,
            batch_size=inference_batch_size,
        )
        span_transition_indices = np.fromiter(
            (transition_index for transition_index, _, _, _ in spans),
            dtype=np.int64,
            count=len(spans),
        )
        span_starts = np.fromiter(
            (start for _, start, _, _ in spans),
            dtype=np.int64,
            count=len(spans),
        )
        span_weights = np.fromiter(
            (weight for _, _, _, weight in spans),
            dtype=np.float32,
            count=len(spans),
        )
        max_values = np.maximum.reduceat(values, span_starts)
        np.add.at(
            future_values,
            span_transition_indices,
            span_weights * max_values,
        )

    non_empty = total_tiles > 0
    future_values[non_empty] = future_values[non_empty] / total_tiles[non_empty]
    return np.clip(future_values, -MAX_TARGET_VALUE, MAX_TARGET_VALUE)


@torch.inference_mode()
def expected_future_value(model, hand_after_discard, discard_counts, rest_counts, device):
    """Expected next-turn value over all possible draws from the remaining wall."""
    return float(
        expected_future_values(
            model,
            [(hand_after_discard, discard_counts, rest_counts)],
            device,
        )[0]
    )


@torch.inference_mode()
def expected_future_value_slow(model, hand_after_discard, discard_counts, rest_counts, device):
    """Reference implementation kept for tests and occasional debugging."""
    rest = np.asarray(rest_counts, dtype=np.float32)
    total_tiles = float(rest.sum())
    if total_tiles <= 0:
        return 0.0

    hand_after = np.asarray(hand_after_discard, dtype=np.float32)
    discards = np.asarray(discard_counts, dtype=np.float32)
    weighted_value = 0.0
    batches = []
    spans = []
    cursor = 0

    for draw_index in np.flatnonzero(rest > 0):
        next_hand = hand_after.copy()
        next_hand[draw_index] += 1
        weight = float(rest[draw_index])

        if check_win_with_melds(to_int_counts(next_hand), 0):
            weighted_value += weight * WIN_REWARD
            continue

        actions = turn_actions(next_hand, 0, False, int(draw_index))
        if len(actions) == 0:
            continue

        batches.append(build_action_states(next_hand, discards, actions, drawn_index=int(draw_index)))
        spans.append((cursor, cursor + len(actions), weight))
        cursor += len(actions)

    if batches:
        values = predict_state_values(model, np.vstack(batches), device)
        for start, end, weight in spans:
            weighted_value += weight * float(values[start:end].max())

    return float(np.clip(weighted_value / total_tiles, -MAX_TARGET_VALUE, MAX_TARGET_VALUE))
