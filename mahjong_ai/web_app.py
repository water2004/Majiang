import argparse
import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from mahjong_ai.web_model_export import DEFAULT_WEB_MODEL_DIR


def validate_counts(hand_counts, discard_counts):
    import numpy as np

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


class WebAppServer(ThreadingHTTPServer):
    def __init__(self, server_address, request_handler_class, static_root, model_dir):
        super().__init__(server_address, request_handler_class)
        self.static_root = Path(static_root)
        self.model_dir = Path(model_dir)


class WebRequestHandler(BaseHTTPRequestHandler):
    server_version = "MahjongAIWeb/1.0"

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            manifest = self.server.model_dir / "manifest.json"
            weights = self.server.model_dir / "weights.bin"
            self._send_json(
                {
                    "ok": True,
                    "inference": "browser-js",
                    "modelReady": manifest.exists() and weights.exists(),
                    "manifest": "./model/manifest.json",
                    "weights": "./model/weights.bin",
                }
            )
            return

        requested = "index.html" if parsed.path in ("", "/") else unquote(parsed.path.lstrip("/"))
        self._serve_static(requested)

    def do_POST(self):
        self._send_json({"error": "browser-side inference is used; /api/recommend is not available"}, status=404)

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
    parser.add_argument("--model-dir", default=str(DEFAULT_WEB_MODEL_DIR))
    parser.add_argument("--open", action="store_true")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    static_root = Path(__file__).resolve().parent / "assets" / "web"
    server = WebAppServer((args.host, args.port), WebRequestHandler, static_root, args.model_dir)
    url = f"http://{args.host}:{server.server_port}/"
    print(f"Mahjong AI web interface: {url}")
    print(f"Browser model directory: {args.model_dir}")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("web interface stopped")


if __name__ == "__main__":
    main()
