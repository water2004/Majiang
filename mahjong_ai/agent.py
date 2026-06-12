import numpy as np
import torch

from mahjong_ai.features import (
    ACTION_AN_GANG,
    ACTION_DISCARD,
    ACTION_HU,
    ACTION_MING_GANG,
    ACTION_PASS,
    ACTION_PENG,
    ACTION_READY,
    NO_TILE,
    PHASE_CLAIM,
    PHASE_TURN,
    build_action_states,
    claim_actions,
    turn_actions,
)
from mahjong_ai.game import TileCounter
from mahjong_ai.model import device
from mahjong_ai.rules import card_to_index, check_win_with_melds, index_to_card


class MahjongAgent:
    """Policy wrapper around the unified action-value model."""

    def __init__(self):
        self.model = None
        self.hand = TileCounter()
        self.discards = TileCounter()
        self.melds = []
        self.ready = False
        self.drawn_index = NO_TILE

    def update_model(self, model):
        self.model = model
        if self.model.training:
            self.model.eval()

    @property
    def meld_count(self):
        return len(self.melds)

    @property
    def meld_tile_counts(self):
        counts = np.zeros(34, dtype=np.int32)
        for meld_type, tile_index in self.melds:
            counts[tile_index] += 4 if "gang" in meld_type else 3
        return counts

    def draw_tile(self, card):
        self.drawn_index = card_to_index(card)
        self.hand.add_card(card)
        return self.ready and check_win_with_melds(self.hand.data, self.meld_count)

    def legal_turn_actions(self):
        return turn_actions(self.hand.data, self.meld_count, self.ready, self.drawn_index)

    def legal_claim_actions(self, discard_card):
        tile_index = card_to_index(discard_card)
        claimed = self.hand.copy()
        claimed.add_card(discard_card)
        can_hu = self.ready and check_win_with_melds(claimed.data, self.meld_count)
        return claim_actions(self.hand.data, tile_index, self.meld_count, self.ready, can_hu)

    def choose_turn_action(self, visible_counts, epsilon=0.0):
        actions = self.legal_turn_actions()
        return self.choose_action(actions, visible_counts, PHASE_TURN, epsilon=epsilon)

    def choose_discard_action(self, visible_counts, epsilon=0.0):
        actions = [action for action in self.legal_turn_actions() if action[0] in (ACTION_DISCARD, ACTION_READY)]
        return self.choose_action(actions, visible_counts, PHASE_TURN, epsilon=epsilon)

    def choose_claim_action(self, discard_card, visible_counts, epsilon=0.0):
        actions = self.legal_claim_actions(discard_card)
        tile_index = card_to_index(discard_card)
        return self.choose_action(actions, visible_counts, PHASE_CLAIM, epsilon=epsilon, last_discard=tile_index)

    def choose_action(self, actions, visible_counts, phase, epsilon=0.0, last_discard=NO_TILE):
        if not actions:
            return None, -np.inf
        if epsilon > 0 and np.random.random() < epsilon:
            action = actions[np.random.randint(len(actions))]
            return action, 0.0

        states = build_action_states(
            self.hand.data,
            visible_counts,
            actions,
            phase=phase,
            meld_count=self.meld_count,
            ready=self.ready,
            drawn_index=self.drawn_index,
            last_discard=last_discard,
            meld_counts=self.meld_tile_counts,
        )
        with torch.no_grad():
            values = self.model(torch.as_tensor(states, dtype=torch.float32, device=device)).detach().cpu().numpy().reshape(-1)
        best = int(np.argmax(values))
        return actions[best], float(values[best])

    def get_best_action(self, hand, visible_counts):
        old_hand = self.hand
        self.hand = hand
        try:
            action, value = self.choose_turn_action(visible_counts)
            if not action or action[0] not in (ACTION_DISCARD, ACTION_READY):
                return None, value
            return index_to_card(action[1]), value
        finally:
            self.hand = old_hand

    def choose_and_discard(self, visible_counts, epsilon=0.0):
        action, value = self.choose_turn_action(visible_counts, epsilon=epsilon)
        result = self.apply_turn_action(action)
        return result, value

    def explore_and_discard(self, visible_counts):
        return self.choose_and_discard(visible_counts, epsilon=1.0)

    def apply_turn_action(self, action):
        if action is None:
            return None
        action_type, tile_index = int(action[0]), int(action[1])
        if action_type == ACTION_READY:
            self.ready = True
            return self.discard_index(tile_index)
        if action_type == ACTION_DISCARD:
            return self.discard_index(tile_index)
        if action_type == ACTION_AN_GANG:
            self.hand.data[tile_index] -= 4
            self.melds.append(("angang", tile_index))
            self.drawn_index = NO_TILE
            return {"type": "angang", "tile": tile_index}
        raise ValueError(f"cannot apply turn action: {action}")

    def apply_claim_action(self, action, discard_card, visible_counts):
        if action is None:
            return None
        action_type, tile_index = int(action[0]), int(action[1])
        if action_type == ACTION_PASS:
            return {"type": "pass"}
        if action_type == ACTION_HU:
            self.hand.add_card(discard_card)
            return {"type": "hu"}
        if action_type == ACTION_MING_GANG:
            self.hand.data[tile_index] -= 3
            self.melds.append(("ming_gang", tile_index))
            self.drawn_index = NO_TILE
            return {"type": "gang"}
        if action_type == ACTION_PENG:
            self.hand.data[tile_index] -= 2
            self.melds.append(("peng", tile_index))
            self.drawn_index = NO_TILE
            discard_action, _ = self.choose_discard_action(visible_counts)
            discard = self.apply_turn_action(discard_action)
            return {"type": "peng", "discard": discard}
        raise ValueError(f"cannot apply claim action: {action}")

    def available_claim(self, discard_card, visible_counts):
        action, _ = self.choose_claim_action(discard_card, visible_counts)
        if not action or action[0] == ACTION_PASS:
            return None
        return self._claim_dict(action)

    def claim_discard(self, discard_card, visible_counts):
        action, _ = self.choose_claim_action(discard_card, visible_counts)
        result = self.apply_claim_action(action, discard_card, visible_counts)
        if not result or result["type"] == "pass":
            return None
        return result

    def discard_index(self, action_index):
        self.hand.remove_index(action_index)
        self.discards.add_index(action_index)
        self.drawn_index = NO_TILE
        return index_to_card(action_index)

    def _claim_dict(self, action):
        action_type, tile_index = int(action[0]), int(action[1])
        if action_type == ACTION_HU:
            return {"type": "hu"}
        if action_type == ACTION_MING_GANG:
            return {"type": "gang"}
        if action_type == ACTION_PENG:
            return {"type": "peng"}
        return None
