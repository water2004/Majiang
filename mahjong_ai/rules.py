"""Rule and tile-conversion helpers backed by the compiled Rust extension."""

from mahjong_ai._rules import (
    analyze_hand,
    card_to_index,
    check_win,
    count_waiting_tiles,
    evaluate_hand,
    index_to_card,
    is_near_win,
    winning_draw_indices,
)

__all__ = [
    "analyze_hand",
    "card_to_index",
    "check_win",
    "count_waiting_tiles",
    "evaluate_hand",
    "index_to_card",
    "is_near_win",
    "winning_draw_indices",
]
