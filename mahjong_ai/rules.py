"""Rule and tile-conversion helpers backed by the compiled Rust extension."""

from mahjong_ai._rules import (
    card_to_index,
    check_win,
    count_waiting_tiles,
    discard_reward_for_action,
    discard_rewards_for_actions,
    discard_reward_candidates,
    generate_supervised_dataset,
    hand_potential,
    index_to_card,
    winning_draw_indices,
)

__all__ = [
    "card_to_index",
    "check_win",
    "count_waiting_tiles",
    "discard_reward_for_action",
    "discard_rewards_for_actions",
    "discard_reward_candidates",
    "generate_supervised_dataset",
    "hand_potential",
    "index_to_card",
    "winning_draw_indices",
]
