import numpy as np
import torch

from mahjong_ai.rules import (
    card_to_index,
    check_win,
    discard_reward_for_action as rules_discard_reward_for_action,
    discard_rewards_for_actions as rules_discard_rewards_for_actions,
    winning_draw_indices,
)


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


def discard_rewards_for_actions(hand_befores, actions):
    """Batch potential-based discard rewards computed in Rust."""
    hands = np.asarray(hand_befores, dtype=np.int32).reshape(-1, 34)
    action_indices = np.asarray(actions, dtype=np.int64)
    if len(hands) != len(action_indices):
        raise ValueError("hand row count must match action count")
    if len(hands) == 0:
        return np.empty(0, dtype=np.float32)
    return np.asarray(
        rules_discard_rewards_for_actions(hands.reshape(-1), action_indices),
        dtype=np.float32,
    )


@torch.no_grad()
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


@torch.no_grad()
def expected_future_values(model, transitions, device, inference_batch_size=8192):
    """Expected next-turn values for many post-discard states in one model batch.

    Each transition is ``(hand_after_discard, discard_counts, rest_counts)``.
    CPU rule checks still happen per possible draw, but all non-terminal action
    evaluations are consolidated into large GPU batches.
    """
    future_values = np.zeros(len(transitions), dtype=np.float32)
    total_tiles = np.zeros(len(transitions), dtype=np.float32)
    spans = []
    cursor = 0
    pending_state_specs = []

    for transition_index, (hand_after_discard, discard_counts, rest_counts) in enumerate(transitions):
        rest = np.asarray(rest_counts, dtype=np.float32)
        total = float(rest.sum())
        total_tiles[transition_index] = total
        if total <= 0:
            continue

        hand_after = np.asarray(hand_after_discard, dtype=np.float32)
        discards = np.asarray(discard_counts, dtype=np.float32)
        base_actions = available_action_indices(hand_after)

        winning_draws = set(winning_draw_indices(to_int_counts(hand_after), to_int_counts(rest)))

        live_draws = np.flatnonzero(rest > 0)
        insert_positions = np.searchsorted(base_actions, live_draws)

        for draw_index, insert_at in zip(live_draws, insert_positions):
            draw_index = int(draw_index)
            next_hand = hand_after.copy()
            next_hand[draw_index] += 1
            weight = float(rest[draw_index])

            if draw_index in winning_draws:
                future_values[transition_index] += weight * WIN_REWARD
                continue

            action_count = len(base_actions)
            is_new_action = hand_after[draw_index] <= 0
            if is_new_action:
                action_count += 1

            pending_state_specs.append(
                (next_hand, discards, base_actions, int(insert_at), draw_index, is_new_action)
            )
            spans.append((transition_index, cursor, cursor + action_count, weight))
            cursor += action_count

    if pending_state_specs:
        batched_states = np.empty((cursor, 69), dtype=np.float32)
        for (
            (_, start, end, _),
            (next_hand, discards, base_actions, insert_at, draw_index, is_new_action),
        ) in zip(spans, pending_state_specs):
            if is_new_action:
                batched_states[start : start + insert_at, 0] = base_actions[:insert_at]
                batched_states[start + insert_at, 0] = draw_index
                batched_states[start + insert_at + 1 : end, 0] = base_actions[insert_at:]
            else:
                batched_states[start:end, 0] = base_actions
            batched_states[start:end, 1:35] = next_hand
            batched_states[start:end, 35:69] = discards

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
