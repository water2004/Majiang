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


def hand_potential(hand, rest=None):
    hand = np.asarray(hand, dtype=np.int32).copy()
    if rest is None:
        rest = np.maximum(np.full(34, 4, dtype=np.int32) - hand, 0)
    else:
        rest = np.asarray(rest, dtype=np.int32)

    waits = count_waiting_tiles(hand)
    if waits > 0:
        live_waits = winning_draw_indices(hand, rest)
        return 0, len(live_waits), int(sum(max(0, rest[index]) for index in live_waits))

    useful_draws = []
    for draw_index in np.flatnonzero(rest > 0):
        hand[draw_index] += 1
        if check_win(hand):
            useful_draws.append(int(draw_index))
        else:
            best_waits = 0
            for discard_index in np.flatnonzero(hand > 0):
                hand[discard_index] -= 1
                best_waits = max(best_waits, count_waiting_tiles(hand))
                hand[discard_index] += 1
            if best_waits > waits:
                useful_draws.append(int(draw_index))
        hand[draw_index] -= 1

    useful_copies = int(sum(max(0, rest[index]) for index in useful_draws))
    return 1, len(useful_draws), useful_copies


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
