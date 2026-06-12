import json
from pathlib import Path

import numpy as np
import torch

from mahjong_ai.features import build_action_states
from mahjong_ai.model import DiscardValueNetwork, device
from mahjong_ai.paths import CHECKPOINT_DIR


def main():
    checkpoint = CHECKPOINT_DIR / "self_play_model.pth"
    model = DiscardValueNetwork().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    hand = np.zeros(34, dtype=np.float32)
    for idx in [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 13, 14]:
        hand[idx] += 1

    discards = np.zeros(34, dtype=np.float32)
    for idx in [4, 4, 5, 6, 9, 9, 10, 27]:
        discards[idx] += 1

    actions = np.flatnonzero(hand > 0).astype(np.int64)
    states = build_action_states(hand, discards, actions)
    with torch.no_grad():
        expected = (
            model(torch.as_tensor(states, dtype=torch.float32, device=device))
            .squeeze(-1)
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

    payload = {
        "hand": hand.astype(int).tolist(),
        "discards": discards.astype(int).tolist(),
        "actions": actions.astype(int).tolist(),
        "expected": expected,
    }
    output_path = Path("artifacts") / "web_model_verify_payload.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
