"""Slow Python reference implementation for the Rust rule extension."""

from functools import lru_cache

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

    for discard_index in range(34):
        if hand[discard_index] == 0:
            continue
        hand[discard_index] -= 1
        for draw_index in range(34):
            if hand[draw_index] < 4:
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

    shanten = hand_shanten(hand)
    if shanten < 0:
        return shanten, 0, 0

    if shanten == 0:
        live_waits = winning_draw_indices(hand, rest)
        return 0, len(live_waits), int(sum(max(0, rest[index]) for index in live_waits))

    useful_draws = []
    for draw_index in np.flatnonzero(rest > 0):
        hand[draw_index] += 1
        if check_win(hand):
            best_shanten = -1
        else:
            best_shanten = _best_post_discard_shanten(hand)
        if best_shanten < shanten:
            useful_draws.append(int(draw_index))
        hand[draw_index] -= 1

    useful_copies = int(sum(max(0, rest[index]) for index in useful_draws))
    return shanten, len(useful_draws), useful_copies


def hand_shanten(hand):
    key = tuple(int(value) for value in np.asarray(hand, dtype=np.int32))
    return _hand_shanten_key(key)


@lru_cache(maxsize=None)
def _hand_shanten_key(key):
    return min(
        _standard_shanten_key(key),
        _seven_pairs_shanten_key(key),
        _thirteen_orphans_shanten_key(key),
    )


@lru_cache(maxsize=None)
def _standard_shanten_key(key):
    return _decompose_shanten_key(key, 0, 0, False)


@lru_cache(maxsize=None)
def _decompose_shanten_key(key, melds, taatsu, has_pair):
    if melds > 4:
        return 8

    tiles = list(key)
    index = next((tile_index for tile_index, count in enumerate(tiles) if count > 0), None)
    if index is None:
        effective_taatsu = min(taatsu, max(0, 4 - melds))
        return 8 - 2 * melds - effective_taatsu - int(has_pair)

    best = 8

    if tiles[index] >= 3:
        tiles[index] -= 3
        best = min(best, _decompose_shanten_key(tuple(tiles), melds + 1, taatsu, has_pair))
        tiles[index] += 3

    if _is_sequence_start(index) and tiles[index + 1] > 0 and tiles[index + 2] > 0:
        tiles[index] -= 1
        tiles[index + 1] -= 1
        tiles[index + 2] -= 1
        best = min(best, _decompose_shanten_key(tuple(tiles), melds + 1, taatsu, has_pair))
        tiles[index] += 1
        tiles[index + 1] += 1
        tiles[index + 2] += 1

    if tiles[index] >= 2 and not has_pair:
        tiles[index] -= 2
        best = min(best, _decompose_shanten_key(tuple(tiles), melds, taatsu, True))
        tiles[index] += 2

    if tiles[index] >= 2 and taatsu < 4:
        tiles[index] -= 2
        best = min(best, _decompose_shanten_key(tuple(tiles), melds, taatsu + 1, has_pair))
        tiles[index] += 2

    if _is_adjacent_taatsu_start(index) and tiles[index + 1] > 0 and taatsu < 4:
        tiles[index] -= 1
        tiles[index + 1] -= 1
        best = min(best, _decompose_shanten_key(tuple(tiles), melds, taatsu + 1, has_pair))
        tiles[index] += 1
        tiles[index + 1] += 1

    if _is_gap_taatsu_start(index) and tiles[index + 2] > 0 and taatsu < 4:
        tiles[index] -= 1
        tiles[index + 2] -= 1
        best = min(best, _decompose_shanten_key(tuple(tiles), melds, taatsu + 1, has_pair))
        tiles[index] += 1
        tiles[index + 2] += 1

    tiles[index] -= 1
    best = min(best, _decompose_shanten_key(tuple(tiles), melds, taatsu, has_pair))

    return best


def _is_sequence_start(index):
    return index < 27 and index % 9 <= 6


def _is_adjacent_taatsu_start(index):
    return index < 27 and index % 9 <= 7


def _is_gap_taatsu_start(index):
    return index < 27 and index % 9 <= 6


def _seven_pairs_shanten_key(key):
    pairs = sum(1 for count in key if count >= 2)
    unique = sum(1 for count in key if count > 0)
    return 6 - pairs + max(0, 7 - unique)


def _thirteen_orphans_shanten_key(key):
    unique = sum(1 for index in ORPHAN_INDICES if key[index] > 0)
    has_pair = any(key[index] >= 2 for index in ORPHAN_INDICES)
    return 13 - unique - int(has_pair)


def discard_reward(hand_before, hand_after):
    before_score = _best_post_discard_score(hand_before)
    after_score = _potential_score(hand_after)
    return float(np.clip(after_score - before_score - 0.01, -8.0, 8.0))


def _potential_score(hand):
    shanten, useful_types, useful_copies = hand_potential(hand)
    return -float(shanten) + 0.05 * float(useful_types) + 0.01 * float(useful_copies)


def _best_post_discard_score(hand):
    hand = np.asarray(hand, dtype=np.int32).copy()
    scores = []
    for discard_index in np.flatnonzero(hand > 0):
        hand[discard_index] -= 1
        scores.append(_potential_score(hand))
        hand[discard_index] += 1
    return max(scores) if scores else _potential_score(hand)


def _best_post_discard_shanten(hand):
    hand = np.asarray(hand, dtype=np.int32).copy()
    best_shanten = 8
    for discard_index in np.flatnonzero(hand > 0):
        hand[discard_index] -= 1
        best_shanten = min(best_shanten, hand_shanten(hand))
        hand[discard_index] += 1
    return best_shanten if best_shanten != 8 else hand_shanten(hand)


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
