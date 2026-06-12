import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mahjong_ai.model import ActionValueNetwork
from mahjong_ai.paths import CHECKPOINT_DIR


DEFAULT_WEB_MODEL_DIR = Path("mahjong_ai") / "assets" / "web" / "model"


def _tensor_entry(name, tensor, offset):
    array = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    return {
        "name": name,
        "shape": list(array.shape),
        "offset": offset,
        "length": int(array.size),
    }, array.reshape(-1)


def load_model_state_dict(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
        return checkpoint["model"]
    return checkpoint


def export_web_model(checkpoint_path, output_dir):
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = ActionValueNetwork().cpu()
    state = load_model_state_dict(checkpoint_path)
    model.load_state_dict(state)
    model.eval()

    state_dict = model.state_dict()
    entries = []
    chunks = []
    offset = 0
    for name, tensor in state_dict.items():
        entry, chunk = _tensor_entry(name, tensor, offset)
        entries.append(entry)
        chunks.append(chunk)
        offset += entry["length"]

    weights = np.concatenate(chunks).astype("<f4", copy=False)
    weights_path = output_dir / "weights.bin"
    manifest_path = output_dir / "manifest.json"
    weights.tofile(weights_path)

    try:
        source_checkpoint = str(checkpoint_path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        source_checkpoint = str(checkpoint_path)

    manifest = {
        "format": "mahjong-ai-action-value-network",
        "version": 3,
        "sourceCheckpoint": source_checkpoint,
        "dtype": "float32",
        "totalFloats": int(weights.size),
        "weightsFile": weights_path.name,
        "architecture": {
            "inputFeatures": 109,
            "actionTypes": 7,
            "phases": 2,
            "tileEmbedding": 12,
            "hiddenWidth": 256,
            "residualBlocks": 3,
            "valueHiddenWidth": 128,
        },
        "tensors": entries,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path, weights_path


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Export a PyTorch Mahjong model for browser-side JS inference.")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "self_play_model.pth"))
    parser.add_argument("--output-dir", default=str(DEFAULT_WEB_MODEL_DIR))
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    manifest_path, weights_path = export_web_model(args.checkpoint, args.output_dir)
    print(f"Exported web model manifest: {manifest_path}")
    print(f"Exported web model weights: {weights_path}")


if __name__ == "__main__":
    main()
