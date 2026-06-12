import json
from pathlib import Path

import numpy as np
import torch

from mahjong_ai.features import ACTION_DISCARD, build_action_states
from mahjong_ai.model import ActionValueNetwork, device


def main():
    checkpoint = Path("artifacts") / "web_model_verify_model.pth"
    model = ActionValueNetwork().to(device)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    model.eval()

    hand = np.zeros(34, dtype=np.float32)
    for idx in [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 13, 14]:
        hand[idx] += 1

    discards = np.zeros(34, dtype=np.float32)
    for idx in [4, 4, 5, 6, 9, 9, 10, 27]:
        discards[idx] += 1

    action_tiles = np.flatnonzero(hand > 0).astype(np.int64)
    actions = [(ACTION_DISCARD, int(index)) for index in action_tiles]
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
        "actions": [[int(action_type), int(tile)] for action_type, tile in actions],
        "expected": expected,
    }
    output_path = Path("artifacts") / "web_model_verify_payload.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
