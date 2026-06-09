"""Slow Python reference implementation for the Rust rule extension."""

import numpy as np


ORPHAN_INDICES = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def check_win(tiles):
    tiles = np.asarray(tiles, dtype=np.int32).copy()
    if int(tiles.sum()) != 14:
        return False
    if _is_seven_pairs(tiles) or _is_thirteen_orphans(tiles):
        return True

    for pair_index in range(34):
        if tiles[pair_index] >= 2:
            tiles[pair_index] -= 2
            if _is_complete_sets(tiles):
                tiles[pair_index] += 2
                return True
            tiles[pair_index] += 2
    return False


def count_waiting_tiles(hand):
    hand = np.asarray(hand, dtype=np.int32).copy()
    total_tiles = int(hand.sum())
    count = 0

    if total_tiles % 3 == 1:
        for draw_index in range(34):
            if hand[draw_index] < 4:
                hand[draw_index] += 1
                if check_win(hand):
                    count += 1
                hand[draw_index] -= 1
        return count

    possible_draws = [draw_index for draw_index in range(34) if hand[draw_index] < 4]
    for discard_index in range(34):
        if hand[discard_index] == 0:
            continue
        hand[discard_index] -= 1
        for draw_index in possible_draws:
            hand[draw_index] += 1
            if check_win(hand):
                count += 1
            hand[draw_index] -= 1
        hand[discard_index] += 1
    return count


def evaluate_hand(hand):
    hand = np.asarray(hand, dtype=np.int32)
    score = 0.0

    score += float(np.count_nonzero(hand == 2)) * 0.1
    score += float(np.count_nonzero(hand >= 3)) * 0.3

    for start in (0, 9, 18):
        for index in range(start, start + 7):
            if hand[index] > 0 and hand[index + 1] > 0 and hand[index + 2] > 0:
                score += 0.2

    for index in range(34):
        if hand[index] == 2:
            score += 1.0
        if index <= 24 and index % 9 <= 6:
            if hand[index] > 0 and hand[index + 1] > 0:
                score += 0.05
            if hand[index] > 0 and hand[index + 2] > 0:
                score += 0.02
    return score


def is_near_win(hand):
    hand = np.asarray(hand, dtype=np.int32)
    if int(np.count_nonzero(hand == 2)) >= 5:
        return True

    sequences = 0
    for index in range(27):
        if index % 9 <= 6 and hand[index] > 0 and hand[index + 1] > 0 and hand[index + 2] > 0:
            sequences += 1

    triplets = int(np.count_nonzero(hand >= 3))
    return sequences + triplets >= 3


def analyze_hand(hand):
    return count_waiting_tiles(hand), evaluate_hand(hand), is_near_win(hand)


def winning_draw_indices(hand, rest):
    hand = np.asarray(hand, dtype=np.int32).copy()
    rest = np.asarray(rest, dtype=np.int32)
    draws = []
    for draw_index in range(34):
        if rest[draw_index] <= 0:
            continue
        hand[draw_index] += 1
        if check_win(hand):
            draws.append(draw_index)
        hand[draw_index] -= 1
    return draws


def _is_complete_sets(tiles):
    if np.all(tiles == 0):
        return True

    for index in range(34):
        if tiles[index] >= 3:
            tiles[index] -= 3
            if _is_complete_sets(tiles):
                tiles[index] += 3
                return True
            tiles[index] += 3

    for index in range(25):
        if index < 7 or 9 <= index < 16 or 18 <= index < 25:
            if tiles[index] > 0 and tiles[index + 1] > 0 and tiles[index + 2] > 0:
                tiles[index] -= 1
                tiles[index + 1] -= 1
                tiles[index + 2] -= 1
                if _is_complete_sets(tiles):
                    tiles[index] += 1
                    tiles[index + 1] += 1
                    tiles[index + 2] += 1
                    return True
                tiles[index] += 1
                tiles[index + 1] += 1
                tiles[index + 2] += 1
    return False


def _is_seven_pairs(tiles):
    return int(tiles.sum()) == 14 and int(np.count_nonzero(tiles == 2)) == 7


def _is_thirteen_orphans(tiles):
    if int(tiles.sum()) != 14:
        return False

    has_pair = False
    for index in ORPHAN_INDICES:
        if tiles[index] == 0 or tiles[index] > 2:
            return False
        if tiles[index] == 2:
            if has_pair:
                return False
            has_pair = True
    return has_pair
