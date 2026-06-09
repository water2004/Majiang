import random

import numpy as np

from mahjong_ai.rules import card_to_index, index_to_card


class TileCounter:
    """34-slot tile count vector.

    Index layout:
    - 0-8: characters/w1-w9
    - 9-17: bamboo/l1-l9
    - 18-26: dots/o1-o9
    - 27-30: east/south/west/north
    - 31-33: red/green/white dragons
    """

    def __init__(self):
        self.data = np.zeros(34, dtype=np.int32)

    def add_card(self, card):
        self.data[card_to_index(card)] += 1

    def remove_card(self, card):
        card_index = card_to_index(card)
        if self.data[card_index] <= 0:
            raise ValueError(f"cannot remove missing card: {card}")
        self.data[card_index] -= 1

    def add_index(self, index):
        self.data[index] += 1

    def remove_index(self, index):
        if self.data[index] <= 0:
            raise ValueError(f"cannot remove missing card index: {index}")
        self.data[index] -= 1

    def get_num_card(self, card):
        return self.data[card_to_index(card)]

    def get_available_cards(self):
        return [index_to_card(i) for i in self.get_available_indices()]

    def get_available_indices(self):
        return np.flatnonzero(self.data > 0).astype(np.int64)

    def copy(self):
        counter = TileCounter()
        counter.data = self.data.copy()
        return counter


class TileWall:
    """Wall and discard pile for one simplified Mahjong game."""

    def __init__(self):
        self.rest = TileCounter()
        self.discarded = TileCounter()
        self.rest.data.fill(4)

    def draw(self):
        tile_index = self._sample_rest_index()
        if tile_index is None:
            return None
        self.rest.remove_index(tile_index)
        return index_to_card(tile_index)

    def empty(self):
        return bool(np.all(self.rest.data == 0))

    def _sample_rest_index(self):
        total = int(np.sum(self.rest.data))
        if total == 0:
            return None

        sample = random.randrange(total)
        for tile_index, count in enumerate(self.rest.data):
            sample -= int(count)
            if sample < 0:
                return tile_index
        raise RuntimeError("tile wall sampling failed")
