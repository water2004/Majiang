import numpy as np
import torch

from mahjong_ai.features import build_action_state
from mahjong_ai.game import TileCounter
from mahjong_ai.model import device
from mahjong_ai.rules import card_to_index, check_win, index_to_card


class MahjongAgent:
    """Policy wrapper around a discard-value model."""

    def __init__(self, allow_melds=False):
        self.model = None
        self.allow_melds = allow_melds
        self.hand = TileCounter()
        self.discards = TileCounter()

    def update_model(self, model):
        self.model = model
        if self.model.training:
            self.model.eval()

    def draw_tile(self, card):
        self.hand.add_card(card)
        return check_win(self.hand.data)

    def get_best_action(self, hand, discard_counts):
        available_actions = hand.get_available_cards()
        if not available_actions:
            return None, -np.inf

        values = self._evaluate_actions(hand, discard_counts, available_actions)
        best_idx = int(np.argmax(values))
        return available_actions[best_idx], float(values[best_idx])

    def choose_and_discard(self, discard_counts):
        action, action_value = self.get_best_action(self.hand, discard_counts)
        self._discard(action)
        return action, action_value

    def explore_and_discard(self, discard_counts):
        available_actions = self.hand.get_available_cards()
        if not available_actions:
            return None, -np.inf

        values = self._evaluate_actions(self.hand, discard_counts, available_actions)
        selected_idx = np.random.randint(len(available_actions))
        action = available_actions[selected_idx]
        self._discard(action)
        return action, float(values[selected_idx])

    def claim_discard(self, discard_card, discard_counts):
        claimed_hand = self.hand.copy()
        claimed_hand.add_card(discard_card)
        if check_win(claimed_hand.data):
            self.hand = claimed_hand
            return "hu"

        # The current model state does not encode open melds, so non-winning
        # peng/gang is off by default to keep hand-size invariants correct.
        if not self.allow_melds:
            return None

        card_num = self.hand.get_num_card(discard_card)
        if card_num < 2:
            return None

        if card_num == 3:
            self.hand = claimed_hand
            return "gang"

        best_action, _ = self.get_best_action(claimed_hand, discard_counts)
        if best_action == discard_card:
            return None

        self.hand = claimed_hand
        self._discard(best_action)
        return best_action

    def _discard(self, action):
        self.hand.remove_card(action)
        self.discards.add_card(action)

    def discard_index(self, action_index):
        self.hand.remove_index(action_index)
        self.discards.add_index(action_index)
        return index_to_card(action_index)

    def _evaluate_actions(self, hand, discard_counts, actions):
        input_vec = np.stack(
            [build_action_state(hand.data, discard_counts, card_to_index(action)) for action in actions]
        )
        input_tensor = torch.as_tensor(input_vec, dtype=torch.float32, device=device)
        with torch.no_grad():
            return self.model(input_tensor).detach().cpu().numpy().reshape(-1)
