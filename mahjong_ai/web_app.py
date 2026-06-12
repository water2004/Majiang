import argparse
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import torch

from mahjong_ai.features import build_action_states, predict_state_values
from mahjong_ai.model import DiscardValueNetwork, device
from mahjong_ai.paths import CHECKPOINT_DIR
from mahjong_ai.rules import count_waiting_tiles, index_to_card, winning_draw_indices


TILE_LABELS = [
    "1m",
    "2m",
    "3m",
    "4m",
    "5m",
    "6m",
    "7m",
    "8m",
    "9m",
    "1s",
    "2s",
    "3s",
    "4s",
    "5s",
    "6s",
    "7s",
    "8s",
    "9s",
    "1p",
    "2p",
    "3p",
    "4p",
    "5p",
    "6p",
    "7p",
    "8p",
    "9p",
    "east",
    "south",
    "west",
    "north",
    "red",
    "green",
    "white",
]


def _score_to_confidence(value):
    return float(1.0 / (1.0 + np.exp(-(value - 3.0) * 2.0)))


def _counts_from_payload(payload, key):
    counts = np.asarray(payload.get(key, []), dtype=np.int32)
    if counts.shape != (34,):
        raise ValueError(f"{key} must be a 34-item count array")
    if np.any(counts < 0):
        raise ValueError(f"{key} cannot contain negative counts")
    if np.any(counts > 4):
        raise ValueError(f"{key} cannot contain counts above 4")
    return counts


def validate_counts(hand_counts, discard_counts):
    hand = np.asarray(hand_counts, dtype=np.int32)
    discards = np.asarray(discard_counts, dtype=np.int32)
    if hand.shape != (34,) or discards.shape != (34,):
        raise ValueError("hand and discards must be 34-item count arrays")
    if np.any(hand < 0) or np.any(discards < 0):
        raise ValueError("tile counts cannot be negative")
    if np.any(hand > 4) or np.any(discards > 4):
        raise ValueError("one tile type cannot appear more than four times")
    if np.any(hand + discards > 4):
        raise ValueError("hand plus visible discards cannot exceed four copies of a tile")
    return hand, discards


class ModelAdvisor:
    def __init__(self, checkpoint_path):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {self.checkpoint_path}")

        self.model = DiscardValueNetwork().to(device)
        state = torch.load(self.checkpoint_path, map_location=device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.lock = threading.Lock()

    def recommend(self, hand_counts, discard_counts):
        hand, discards = validate_counts(hand_counts, discard_counts)
        actions = np.flatnonzero(hand > 0).astype(np.int64)
        if len(actions) == 0:
            return {
                "recommendations": [],
                "waitingTiles": 0,
                "winningDraws": [],
                "message": "empty hand",
                "device": str(device),
                "checkpoint": str(self.checkpoint_path),
            }

        states = build_action_states(hand, discards, actions)
        with self.lock:
            values = predict_state_values(self.model, states, device)

        order = np.argsort(values)[::-1]
        recommendations = []
        for rank, value_index in enumerate(order, start=1):
            tile_index = int(actions[int(value_index)])
            value = float(values[int(value_index)])
            recommendations.append(
                {
                    "rank": rank,
                    "index": tile_index,
                    "code": index_to_card(tile_index),
                    "label": TILE_LABELS[tile_index],
                    "value": value,
                    "confidence": _score_to_confidence(value),
                    "count": int(hand[tile_index]),
                }
            )

        rest_counts = np.maximum(4 - hand - discards, 0).astype(np.int32)
        waiting_tiles = int(count_waiting_tiles(hand))
        winning_draws = [
            {
                "index": int(tile_index),
                "code": index_to_card(int(tile_index)),
                "label": TILE_LABELS[int(tile_index)],
                "remaining": int(rest_counts[int(tile_index)]),
            }
            for tile_index in winning_draw_indices(hand, rest_counts)
        ]

        return {
            "recommendations": recommendations,
            "waitingTiles": waiting_tiles,
            "winningDraws": winning_draws,
            "device": str(device),
            "checkpoint": str(self.checkpoint_path),
        }


class WebAppServer(ThreadingHTTPServer):
    def __init__(self, server_address, request_handler_class, advisor, static_root):
        super().__init__(server_address, request_handler_class)
        self.advisor = advisor
        self.static_root = Path(static_root)


class WebRequestHandler(BaseHTTPRequestHandler):
    server_version = "MahjongAIWeb/1.0"

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            self._send_json(
                {
                    "ok": True,
                    "device": str(device),
                    "checkpoint": str(self.server.advisor.checkpoint_path),
                }
            )
            return

        requested = "index.html" if parsed.path in ("", "/") else unquote(parsed.path.lstrip("/"))
        self._serve_static(requested)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/recommend":
            self._send_json({"error": "not found"}, status=404)
            return

        try:
            payload = self._read_json()
            hand = _counts_from_payload(payload, "hand")
            discards = _counts_from_payload(payload, "discards")
            self._send_json(self.server.advisor.recommend(hand, discards))
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}")

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        return json.loads(data.decode("utf-8")) if data else {}

    def _serve_static(self, requested):
        root = self.server.static_root.resolve()
        path = (root / requested).resolve()
        if not path.is_file() or root not in path.parents:
            self._send_json({"error": "not found"}, status=404)
            return

        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
            content_type = f"{content_type}; charset=utf-8"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload, status=200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run the local Mahjong AI web interface.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "self_play_model.pth"))
    parser.add_argument("--open", action="store_true")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    static_root = Path(__file__).resolve().parent / "assets" / "web"
    advisor = ModelAdvisor(args.checkpoint)
    server = WebAppServer((args.host, args.port), WebRequestHandler, advisor, static_root)
    url = f"http://{args.host}:{server.server_port}/"
    print(f"Mahjong AI web interface: {url}")
    print(f"Checkpoint: {advisor.checkpoint_path}")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("web interface stopped")


if __name__ == "__main__":
    main()
