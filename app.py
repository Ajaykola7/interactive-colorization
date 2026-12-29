"""Colour photos in the browser, on your own computer.

    python3 app.py          then open http://127.0.0.1:8000

Click on the photo, pick one of the suggested colours, and the model works out the rest.
Photos stay on this machine: the server only answers to it and keeps images in memory.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import threading
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image, ImageOps

from colorize.checkpoint import Predictor
from colorize.color import lab_to_rgb, rgb_to_lab
from colorize.photo import Painter

HERE = os.path.dirname(os.path.abspath(__file__))
LARGEST_UPLOAD = 30 * 1024 * 1024               # bytes
LARGEST_SIDE = 1600                             # pixels; bigger photos are scaled down
KEEP = 8                                        # photos held in memory
Image.MAX_IMAGE_PIXELS = 80_000_000             # refuse files that unpack to something enormous
SAMPLES = ("temple.jpg", "dahlia.jpg")


class BadRequest(Exception):
    pass


def to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(round(255 * float(c))) for c in rgb)


class Studio:
    """The open photos and the model. One request uses the model at a time."""

    def __init__(self, painter: Painter):
        self.painter, self.photos, self.lock = painter, OrderedDict(), threading.Lock()

    def open(self, data: bytes) -> dict:
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.width * image.height > Image.MAX_IMAGE_PIXELS:     # Pillow itself only refuses at twice the limit
                    raise Image.DecompressionBombError("too many pixels")
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((LARGEST_SIDE, LARGEST_SIDE), Image.LANCZOS)
                pixels = np.array(image)
        except Image.DecompressionBombError:
            raise BadRequest("that image has too many pixels")
        except Exception:
            raise BadRequest("that file is not an image this can read")
        if min(pixels.shape[:2]) < 8:
            raise BadRequest("that image is too small")
        key = uuid.uuid4().hex
        with self.lock:
            self.photos[key] = pixels
            while len(self.photos) > KEEP:
                self.photos.popitem(last=False)
        return {"id": key, "width": pixels.shape[1], "height": pixels.shape[0]}

    def _photo(self, key) -> np.ndarray:
        if not isinstance(key, str) or key not in self.photos:
            raise BadRequest("this photo is no longer open; open it again")
        self.photos.move_to_end(key)
        return self.photos[key]

    @staticmethod
    def _fraction(value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise BadRequest("positions and settings must be numbers between 0 and 1")
        return float(value)

    def _hints(self, rows) -> list:
        if not isinstance(rows, list) or len(rows) > 200:
            raise BadRequest("hints must be a list of at most 200")
        hints = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("color"), str):
                raise BadRequest("a hint needs x, y and color")
            try:
                digits = row["color"].lstrip("#")
                rgb = [int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
            except ValueError:
                raise BadRequest("a colour looks like #b03020")
            _, a, b = rgb_to_lab(torch.tensor(rgb).view(3, 1, 1)).flatten().tolist()
            hints.append((self._fraction(row.get("x")), self._fraction(row.get("y")), a, b))
        return hints

    def paint(self, request: dict) -> bytes:
        hints, vividness = self._hints(request.get("hints", [])), self._fraction(request.get("vividness", self.painter.predictor.vividness))
        with self.lock:
            photo = self._photo(request.get("id"))
            result = np.repeat(self.gray(photo)[:, :, None], 3, axis=2) if request.get("gray") else self.painter.colorize(photo, hints, vividness)
        out = io.BytesIO()
        Image.fromarray(result).save(out, "PNG", compress_level=1)
        return out.getvalue()

    @staticmethod
    def gray(photo: np.ndarray) -> np.ndarray:
        """The photo as the model sees it: lightness only."""
        lightness = rgb_to_lab(torch.from_numpy(photo).permute(2, 0, 1).float() / 255.0)[:1]
        rgb = lab_to_rgb(torch.cat([lightness, torch.zeros(2, *lightness.shape[1:])]))
        return (255.0 * rgb[0]).round().byte().numpy()

    def suggest(self, request: dict) -> dict:
        x, y, hints = self._fraction(request.get("x")), self._fraction(request.get("y")), self._hints(request.get("hints", []))
        with self.lock:
            photo = self._photo(request.get("id"))
            found = self.painter.suggest(photo, x, y, hints)
        height, width = photo.shape[:2]
        row, col = min(int(y * height), height - 1), min(int(x * width), width - 1)
        patch = photo[max(0, row - 3):row + 4, max(0, col - 3):col + 4].reshape(-1, 3).mean(0) / 255.0
        lightness = rgb_to_lab(torch.tensor(patch, dtype=torch.float32).view(3, 1, 1))[0].item()
        shown = min(max(lightness, 25.0), 85.0)             # in deep shadow or bright light all swatches would look the same
        return {"colors": [to_hex(lab_to_rgb(torch.tensor([shown, a, b]).view(3, 1, 1)).flatten()) for a, b, _ in found]}


def handler(studio: Studio, port: int):
    hosts = {"127.0.0.1:%d" % port, "localhost:%d" % port}

    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "colorize", ""

        def send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
                                                        "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status: int = 200) -> None:
            self.send(status, json.dumps(value).encode(), "application/json")

        def refuse(self, message: str, status: int) -> None:
            """Say no to a request whose body has not been read. Hanging up on a browser that is still sending would
            show it a broken connection instead of the message, so the body is read and thrown away first."""
            length = self.headers.get("Content-Length", "")
            left = min(int(length), 8 * LARGEST_UPLOAD) if length.isdigit() else 0
            while left > 0:
                left -= len(self.rfile.read(min(left, 1 << 16))) or left
            self.close_connection = True
            self.send_json({"error": message}, status)

        def allowed(self) -> bool:
            """Only pages served from here may talk to this server. Other websites open in the same browser may not."""
            origin = self.headers.get("Origin")
            ok = self.headers.get("Host") in hosts and (origin is None or origin in {"http://" + h for h in hosts})
            if not ok:
                self.refuse("not allowed", 403)
            return ok

        def do_GET(self) -> None:
            if not self.allowed():
                return
            if self.path == "/":
                with open(os.path.join(HERE, "web", "index.html"), "rb") as f:
                    self.send(200, f.read(), "text/html; charset=utf-8")
            elif self.path.startswith("/samples/") and self.path[9:] in SAMPLES:
                with open(os.path.join(HERE, "samples", self.path[9:]), "rb") as f:
                    self.send(200, f.read(), "image/jpeg")
            else:
                self.send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self.allowed():
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self.send_json({"error": "length required"}, 411)
            if not 0 <= size <= LARGEST_UPLOAD:
                return self.refuse("that file is larger than 30 MB", 413)
            body = self.rfile.read(size)
            try:
                if self.path == "/open":
                    return self.send_json(studio.open(body))
                if self.path not in ("/paint", "/suggest"):
                    return self.send_json({"error": "not found"}, 404)
                try:
                    request = json.loads(body)
                except (ValueError, RecursionError):                    # RecursionError: nested too deeply to read
                    raise BadRequest("expected JSON")
                if not isinstance(request, dict):
                    raise BadRequest("expected a JSON object")
                if self.path == "/paint":
                    return self.send(200, studio.paint(request), "image/png")
                return self.send_json(studio.suggest(request))
            except BadRequest as error:
                self.send_json({"error": str(error)}, 400)

        def log_message(self, *_args) -> None:
            pass

    return Handler


def serve(port: int = 8000, weights: str = os.path.join(HERE, "weights", "ours.pt")) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    server.RequestHandlerClass = handler(Studio(Painter(Predictor.load(weights))), server.server_address[1])
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    server = serve(arguments.port)
    print("open http://127.0.0.1:%d   (Ctrl+C to stop)" % server.server_address[1], flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
