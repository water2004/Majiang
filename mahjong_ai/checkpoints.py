from pathlib import Path
import os

import torch


def training_state_path(output_checkpoint):
    path = Path(output_checkpoint)
    return path.with_name(f"{path.stem}.resume.pth")


def backup_checkpoint_path(path):
    return Path(f"{Path(path)}.bak")


def atomic_torch_save(obj, path, keep_backup=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    backup_path = backup_checkpoint_path(path)
    original_moved = False

    try:
        torch.save(obj, temp_path)

        if keep_backup and path.exists():
            os.replace(path, backup_path)
            original_moved = True

        os.replace(temp_path, path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        if original_moved and not path.exists() and backup_path.exists():
            os.replace(backup_path, path)
        raise


def save_training_state(path, state):
    atomic_torch_save(state, path)


def load_training_state(path, map_location):
    path = Path(path)
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:
        backup_path = backup_checkpoint_path(path)
        if backup_path.exists():
            try:
                print(f"Checkpoint {path} is not readable; trying backup {backup_path}.")
                return torch.load(backup_path, map_location=map_location, weights_only=False)
            except Exception:
                pass
        raise RuntimeError(
            f"failed to load training checkpoint {path}. The file is probably incomplete "
            "or corrupted, often because the process was interrupted while saving. "
            "If no readable .bak file exists, restart from the latest model weights with "
            "--base-checkpoint instead of --resume-from."
        ) from exc
