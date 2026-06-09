import numpy as np
import torch

from mahjong_ai.rules import card_to_index, check_win, count_waiting_tiles, winning_draw_indices


WIN_REWARD = 5.0
LOSE_PENALTY = -5.0
TURN_PENALTY = -0.01
MAX_TARGET_VALUE = 8.0


def to_int_counts(counts):
    return np.asarray(counts, dtype=np.int32)


def build_action_state(hand_counts, discard_counts, action):
    """Build the 69-dim model input: action index + 34 hand + 34 discards."""
    action_index = action if isinstance(action, (int, np.integer)) else card_to_index(action)
    state = np.empty(69, dtype=np.float32)
    state[0] = float(action_index)
    state[1:35] = np.asarray(hand_counts, dtype=np.float32)
    state[35:69] = np.asarray(discard_counts, dtype=np.float32)
    return state


def build_action_states(hand_counts, discard_counts, actions):
    """Build a batch of action states for one hand/discard context."""
    actions = np.asarray(actions, dtype=np.float32)
    states = np.empty((len(actions), 69), dtype=np.float32)
    states[:, 0] = actions
    states[:, 1:35] = np.asarray(hand_counts, dtype=np.float32)
    states[:, 35:69] = np.asarray(discard_counts, dtype=np.float32)
    return states


def available_action_indices(hand_counts):
    return np.flatnonzero(np.asarray(hand_counts) > 0).astype(np.int64)


def discard_reward(hand_before, action, hand_after):
    """Potential-based shaping for one discard.

    Lower shanten is better; among equal shanten states, more live useful
    draws are better. Terminal win/loss rewards still dominate this shaping.
    """
    before_score = _best_post_discard_score(hand_before)
    after_score = _potential_score(hand_after)
    reward = TURN_PENALTY + after_score - before_score
    return float(np.clip(reward, -MAX_TARGET_VALUE, MAX_TARGET_VALUE))


def _potential_score(hand_counts):
    hand = to_int_counts(hand_counts)
    waits = count_waiting_tiles(hand)
    if waits <= 0:
        return -1.0

    rest = np.maximum(np.full(34, 4, dtype=np.int32) - hand, 0)
    live_waits = winning_draw_indices(hand, rest)
    live_copies = sum(int(rest[draw_index]) for draw_index in live_waits)
    return 0.1 * float(len(live_waits)) + 0.02 * float(live_copies)


def _best_post_discard_score(hand_counts):
    hand = to_int_counts(hand_counts).copy()
    scores = []
    for action in available_action_indices(hand):
        hand[action] -= 1
        scores.append(_potential_score(hand))
        hand[action] += 1
    return max(scores) if scores else _potential_score(hand)


@torch.no_grad()
def predict_state_values(model, states, device, batch_size=8192):
    """Run value-network inference in chunks and return CPU numpy values."""
    states = np.asarray(states, dtype=np.float32)
    if len(states) == 0:
        return np.empty(0, dtype=np.float32)

    model_was_training = model.training
    model.eval()
    values = np.empty(len(states), dtype=np.float32)
    for start in range(0, len(states), batch_size):
        end = min(start + batch_size, len(states))
        input_tensor = torch.as_tensor(states[start:end], dtype=torch.float32, device=device)
        values[start:end] = model(input_tensor).squeeze(-1).detach().cpu().numpy()
    if model_was_training:
        model.train()
    return values


@torch.no_grad()
def expected_future_values(model, transitions, device, inference_batch_size=8192):
    """Expected next-turn values for many post-discard states in one model batch.

    Each transition is ``(hand_after_discard, discard_counts, rest_counts)``.
    CPU rule checks still happen per possible draw, but all non-terminal action
    evaluations are consolidated into large GPU batches.
    """
    future_values = np.zeros(len(transitions), dtype=np.float32)
    total_tiles = np.zeros(len(transitions), dtype=np.float32)
    state_batches = []
    spans = []
    cursor = 0

    for transition_index, (hand_after_discard, discard_counts, rest_counts) in enumerate(transitions):
        rest = np.asarray(rest_counts, dtype=np.float32)
        total = float(rest.sum())
        total_tiles[transition_index] = total
        if total <= 0:
            continue

        hand_after = np.asarray(hand_after_discard, dtype=np.float32)
        discards = np.asarray(discard_counts, dtype=np.float32)

        winning_draws = set(winning_draw_indices(to_int_counts(hand_after), to_int_counts(rest)))

        for draw_index in np.flatnonzero(rest > 0):
            next_hand = hand_after.copy()
            next_hand[draw_index] += 1
            weight = float(rest[draw_index])

            if draw_index in winning_draws:
                future_values[transition_index] += weight * WIN_REWARD
                continue

            actions = available_action_indices(next_hand)
            if len(actions) == 0:
                continue

            states = build_action_states(next_hand, discards, actions)
            state_batches.append(states)
            spans.append((transition_index, cursor, cursor + len(actions), weight))
            cursor += len(actions)

    if state_batches:
        values = predict_state_values(
            model,
            np.vstack(state_batches),
            device,
            batch_size=inference_batch_size,
        )
        for transition_index, start, end, weight in spans:
            future_values[transition_index] += weight * float(values[start:end].max())

    non_empty = total_tiles > 0
    future_values[non_empty] = future_values[non_empty] / total_tiles[non_empty]
    return np.clip(future_values, -MAX_TARGET_VALUE, MAX_TARGET_VALUE)


@torch.no_grad()
def expected_future_value(model, hand_after_discard, discard_counts, rest_counts, device):
    """Expected next-turn value over all possible draws from the remaining wall."""
    return float(
        expected_future_values(
            model,
            [(hand_after_discard, discard_counts, rest_counts)],
            device,
        )[0]
    )


@torch.no_grad()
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

        if check_win(to_int_counts(next_hand)):
            weighted_value += weight * WIN_REWARD
            continue

        actions = available_action_indices(next_hand)
        if len(actions) == 0:
            continue

        batches.append(build_action_states(next_hand, discards, actions))
        spans.append((cursor, cursor + len(actions), weight))
        cursor += len(actions)

    if batches:
        values = predict_state_values(model, np.vstack(batches), device)
        for start, end, weight in spans:
            weighted_value += weight * float(values[start:end].max())

    return float(np.clip(weighted_value / total_tiles, -MAX_TARGET_VALUE, MAX_TARGET_VALUE))
