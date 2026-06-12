"""Rule and tile-conversion helpers.

Fast closed-hand evaluation is backed by the compiled Rust extension. Helpers
that need open-meld context stay in Python around the same 34-count API.
"""

from mahjong_ai._rules import (
    card_to_index,
    check_win as _check_closed_win,
    check_win_with_melds as _check_win_with_melds,
    count_waiting_tiles,
    discard_reward_for_action,
    discard_reward_candidates,
    discard_rewards_for_actions,
    generate_supervised_dataset,
    hand_potential,
    index_to_card,
    ready_discard_indices,
    turn_action_pairs,
    winning_draw_indices,
)


def check_win(tiles):
    return _check_closed_win(tiles)


def check_win_with_melds(tiles, meld_count=0):
    return _check_win_with_melds(tiles, int(meld_count))


def winning_draw_indices_with_melds(hand, rest, meld_count=0):
    wins = []
    for draw_index, count in enumerate(rest):
        if int(count) <= 0:
            continue
        hand[draw_index] += 1
        if check_win_with_melds(hand, meld_count):
            wins.append(draw_index)
        hand[draw_index] -= 1
    return wins


__all__ = [
    "card_to_index",
    "check_win",
    "check_win_with_melds",
    "count_waiting_tiles",
    "discard_reward_for_action",
    "discard_rewards_for_actions",
    "discard_reward_candidates",
    "generate_supervised_dataset",
    "hand_potential",
    "index_to_card",
    "ready_discard_indices",
    "turn_action_pairs",
    "winning_draw_indices",
    "winning_draw_indices_with_melds",
]
