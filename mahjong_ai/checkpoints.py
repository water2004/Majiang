from pathlib import Path

import torch


def training_state_path(output_checkpoint):
    path = Path(output_checkpoint)
    return path.with_name(f"{path.stem}.resume.pth")


def save_training_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_training_state(path, map_location):
    return torch.load(Path(path), map_location=map_location, weights_only=False)
