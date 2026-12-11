"""A small stdlib HTTP server: one page, three endpoints, no upload path."""

from __future__ import annotations

import json
import mimetypes
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlparse

import cv2

from . import config
from .engine.base import InspectRequest, PredictorError
from .engine.registry import Engines
from .render import fit, heatmap_data_url, png_data_url


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engines: Engines, web_root: Path):
        super().__init__(address, DemoHandler)
        self.engines = engines
        self.web_root = Path(web_root)
        self.lock = threading.Lock()


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "VisADemo/0.2"
    server: DemoServer

    # -- plumbing ----------------------------------------------------------
    def log_message(self, fmt, *args):
        # Keep the console clean; real failures go through traceback below.
        return

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str):
        self._json(status, {"ok": False, "error": {"message": message}})

    def _file(self, path: Path):
        if not path.is_file():
            self._error(404, f"Not found: {path.name}")
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(200, path.read_bytes(), content_type)

    # -- GET ---------------------------------------------------------------
    def do_GET(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path in ("/", "/index.html"):
                self._file(self.server.web_root / "index.html")
            elif parsed.path.startswith("/static/"):
                name = parsed.path.removeprefix("/static/")
                if "/" in name or "\\" in name or name.startswith("."):
                    self._error(404, "Not found")
                    return
                self._file(self.server.web_root / name)
            elif parsed.path == "/api/meta":
                self._json(200, {"ok": True, **self.server.engines.meta()})
            elif parsed.path == "/api/samples":
                self._samples(parse_qs(parsed.query))
            elif parsed.path == "/api/image":
                self._dataset_image(parse_qs(parsed.query))
            else:
                self._error(404, "Not found")
        except PredictorError as exc:
            self._error(422, str(exc))
        except Exception:
            traceback.print_exc()
            self._error(500, "Internal error")

    def _samples(self, query: dict):
        category = self._choice(query, "category", list(config.CATEGORIES))
        self._json(200, {"ok": True, "items": self.server.engines.samples(category)})

    def _dataset_image(self, query: dict):
        raw = (query.get("path") or [""])[0]
        relative = PurePosixPath(raw)
        if (len(relative.parts) != 4 or relative.parts[0] not in config.CATEGORIES
                or relative.parts[1] != "test" or relative.parts[2] not in ("good", "bad")):
            self._error(400, "Unsupported image path")
            return
        root = config.DATA_ROOT.resolve()
        path = (root / Path(*relative.parts)).resolve()
        if root not in path.parents or not path.is_file():
            self._error(404, "Image not found")
            return
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            self._error(404, "Image not found")
            return
        ok, buffer = cv2.imencode(".png", fit(image))
        if not ok:
            self._error(500, "Cannot encode preview")
            return
        self._send(200, buffer.tobytes(), "image/png")

    @staticmethod
    def _choice(query: dict, name: str, allowed):
        value = (query.get(name) or [""])[0]
        if value not in allowed:
            raise PredictorError(f"Invalid {name}: {value!r}")
        return value

    @staticmethod
    def _int(query: dict, name: str, allowed):
        raw = (query.get(name) or [""])[0]
        try:
            value = int(raw)
        except ValueError as exc:
            raise PredictorError(f"Invalid {name}: {raw!r}") from exc
        if value not in allowed:
            raise PredictorError(f"Invalid {name}: {value}")
        return value

    # -- POST --------------------------------------------------------------
    def do_POST(self):
        if urlparse(self.path).path != "/api/inspect":
            self._error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > config.MAX_REQUEST_BYTES:
            self._error(413, "Request is empty or too large")
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._error(400, "Body must be JSON")
            return

        try:
            request = self._parse(payload)
            with self.server.lock:
                prediction = self.server.engines.inspect(request)
            print(f"{prediction.method:<13} {request.category}/{request.image_id.rsplit('/', 1)[-1]}"
                  f"  {prediction.mode:<6} latency={prediction.latency_ms:8.1f} ms"
                  f"  setup={prediction.setup_ms:8.1f} ms", flush=True)
            self._json(200, {"ok": True, "result": self._serialise(prediction, request)})
        except PredictorError as exc:
            self._error(422, str(exc))
        except Exception:
            traceback.print_exc()
            self._error(500, "Internal error")

    def _parse(self, payload: dict) -> InspectRequest:
        if not isinstance(payload, dict):
            raise PredictorError("Body must be a JSON object")
        method = payload.get("method")
        if method not in config.METHODS:
            raise PredictorError(f"Unknown method: {method!r}")
        category = payload.get("category")
        if category not in config.CATEGORIES:
            raise PredictorError(f"Unknown category: {category!r}")
        try:
            shots = int(payload.get("shots"))
            seed = int(payload.get("seed"))
        except (TypeError, ValueError) as exc:
            raise PredictorError("shots and seed must be integers") from exc
        if shots not in config.SHOTS or seed not in config.SEEDS:
            raise PredictorError("Unsupported shots or seed")
        image_id = payload.get("imageId")
        if not isinstance(image_id, str) or not image_id:
            raise PredictorError("Missing imageId")
        if not image_id.startswith(f"{category}/"):
            raise PredictorError("imageId does not belong to the selected category")
        return InspectRequest(method=method, category=category, shots=shots,
                              seed=seed, image_id=image_id)

    def _serialise(self, prediction, request: InspectRequest) -> dict:
        spec = config.METHODS[prediction.method]
        path = config.DATA_ROOT / request.image_id
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise PredictorError(f"Cannot read {request.image_id}")
        preview = fit(image)
        height, width = preview.shape[:2]
        return {
            "method": prediction.method,
            "label": spec["label"],
            "mode": prediction.mode,
            "category": prediction.category,
            "shots": prediction.shots,
            "seed": prediction.seed,
            "score": prediction.score,
            "threshold": prediction.threshold,
            "decision": prediction.decision,
            "unit": spec["unit"],
            "displayMax": spec["display_max"],
            "latencyMs": round(prediction.latency_ms, 1),
            "setupMs": round(prediction.setup_ms, 1),
            "filename": Path(request.image_id).name,
            "source": prediction.source,
            "notes": prediction.notes,
            "width": width,
            "height": height,
            "image": png_data_url(preview),
            "heatmap": heatmap_data_url(prediction.anomaly_map, (width, height),
                                        float(spec["display_max"])),
        }
