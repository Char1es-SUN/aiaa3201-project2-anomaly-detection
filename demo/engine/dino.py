"""Live AnomalyDINO inference for one dataset image.

Uses the official implementation through `project2.anomalydino`:

- the frozen DINOv2 ViT-S/14 backbone at a 448 px short edge,
- "agnostic" preprocessing (background masking, eight rotated reference views),
- an exact 1-NN memory bank of normal patch features,
- the same 95th-percentile calibration threshold as the sweep.

The backbone and one memory bank per (category, shots, seed) are cached, so the
first inspection pays the setup cost and later ones only pay feature extraction
and search. Everything runs in the `.venv-anomalydino` environment; without it
the demo reports the method as unavailable and falls back to exported runs.
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from time import perf_counter

import numpy as np

from ..config import DATA_ROOT, MANIFEST, ROOT
from ..data_io import read_json
from .base import InspectRequest, Prediction, PredictorError

MASKING = True
ROTATION = True
CPU_THREADS = 2

# The full-bank and the 25%-bank methods differ only in the memory bank. They
# share one loaded backbone, so switching methods never reloads the weights.
_SHARED_MODELS: dict[str, object] = {}
_SHARED_MODEL_LOCK = threading.Lock()


def _shared_model(api, device: str):
    with _SHARED_MODEL_LOCK:
        model = _SHARED_MODELS.get(device)
        if model is None:
            api.limit_cpu_threads(CPU_THREADS)
            model = api.load_model(device)
            _SHARED_MODELS[device] = model
        return model


def environment_report() -> dict:
    """Pieces the live adapter needs, surfaced through /api/meta."""
    checks = {}
    for module in ("torch", "faiss", "timm"):
        try:
            checks[module] = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            checks[module] = False
    checks["weights"] = (ROOT / "checkpoints" / "dinov2_vits14_pretrain.pth").is_file()
    checks["vendor"] = (ROOT / "vendor" / "AnomalyDINO" / "src").is_dir()
    return checks


class AnomalyDINOLive:
    """Shared implementation for the full and the compressed feature bank."""

    def __init__(self, method: str, keep_ratio: float | None = None,
                 data_root: Path = DATA_ROOT, manifest_path: Path = MANIFEST,
                 device: str | None = None):
        self.method = method
        self.keep_ratio = keep_ratio
        self.data_root = Path(data_root)
        self.manifest_path = Path(manifest_path)
        self.requested_device = device
        self._lock = threading.RLock()
        self._status: tuple[bool, str] | None = None
        self._model = None
        self._model_device = ""
        self._manifest: dict | None = None
        self._banks: dict[tuple[str, int, int], dict] = {}
        self._thresholds: dict[tuple[str, int, int], float] = {}

    # -- availability ------------------------------------------------------
    def available(self) -> tuple[bool, str]:
        if self._status is None:
            report = environment_report()
            missing = [name for name, ok in report.items() if not ok]
            hint = (" Install the AnomalyDINO environment: see the README "
                    "(.venv-anomalydino).")
            self._status = (not missing, ", ".join(missing) + "." + hint if missing else "")
        return self._status

    def _api(self):
        try:
            from project2 import anomalydino as api
        except Exception as exc:  # pragma: no cover - environment dependent
            raise PredictorError(f"Cannot import project2.anomalydino: {exc}") from exc
        return api

    def _require(self):
        ok, reason = self.available()
        if not ok:
            raise PredictorError(
                "Live AnomalyDINO is unavailable: missing " + reason +
                " Switch to an exported run, or finish that environment first."
            )
        return self._api()

    # -- model and bank ----------------------------------------------------
    def _ensure_model(self):
        with self._lock:
            if self._model is not None:
                return self._model
            api = self._require()
            device = self.requested_device
            if device is None:
                device = "cuda:0" if api._cuda_available() else "cpu"
            self._model = _shared_model(api, device)
            self._model_device = device
            return self._model

    def _split(self) -> dict:
        if self._manifest is None:
            if not self.manifest_path.is_file():
                raise PredictorError(
                    f"Reference manifest not found: {self.manifest_path}. "
                    "Run: python -m project2.manifest"
                )
            self._manifest = read_json(self.manifest_path)
        return self._manifest

    def _references(self, category: str, shots: int, seed: int) -> list[Path]:
        try:
            ids = self._split()[category]["references"][str(shots)][str(seed)]
        except KeyError as exc:
            raise PredictorError(
                f"No reference selection for {category}, {shots}-shot, seed {seed}."
            ) from exc
        return [self.data_root / image_id for image_id in ids]

    def _bank(self, category: str, shots: int, seed: int) -> dict:
        key = (category, shots, seed)
        with self._lock:
            if key in self._banks:
                return self._banks[key]
            api = self._require()
            model = self._ensure_model()
            backend = api.resolve_search_backend(None)
            start = perf_counter()
            index, bank_size, full_size = api.build_index(
                model,
                self._references(category, shots, seed),
                MASKING,
                ROTATION,
                self.keep_ratio,
                seed,
                {},
                backend,
                0,
            )
            bank = {
                "index": index,
                "bank_size": bank_size,
                "full_size": full_size,
                "search_backend": backend,
                "build_ms": 1000 * (perf_counter() - start),
            }
            self._banks[key] = bank
            return bank

    def _threshold(self, category: str, shots: int, seed: int) -> float:
        key = (category, shots, seed)
        with self._lock:
            if key in self._thresholds:
                return self._thresholds[key]
            api = self._require()
            model = self._ensure_model()
            bank = self._bank(category, shots, seed)
            score_fn = api.load_score_function()
            try:
                calibration = self._split()[category]["calibration"]
            except KeyError as exc:
                raise PredictorError(
                    f"Category {category} is not in the reference manifest.") from exc
            scores = [
                api.score_one(model, bank["index"], self.data_root / image_id,
                              MASKING, score_fn)[0]
                for image_id in calibration
            ]
            threshold = float(np.percentile(scores, 95))
            self._thresholds[key] = threshold
            return threshold

    # -- inference ---------------------------------------------------------
    def inspect(self, request: InspectRequest) -> Prediction:
        api = self._require()
        image_id = request.image_id
        if not image_id.startswith(f"{request.category}/"):
            raise PredictorError(f"{image_id} does not belong to {request.category}.")
        path = self.data_root / image_id
        if not path.is_file():
            raise PredictorError(f"Dataset image not found: {image_id}")

        # One-time setup (weights, memory bank, calibration threshold) is timed
        # separately: the report protocol reports inference latency without
        # reference-bank construction, so it must not pollute latency_ms.
        setup_start = perf_counter()
        try:
            model = self._ensure_model()
            bank = self._bank(request.category, request.shots, request.seed)
            threshold = self._threshold(request.category, request.shots, request.seed)
            score_fn = api.load_score_function()
        except PredictorError:
            raise
        except Exception as exc:
            raise PredictorError(f"AnomalyDINO setup failed: {exc}") from exc
        setup_ms = 1000 * (perf_counter() - setup_start)

        start = perf_counter()
        try:
            score, anomaly_map = api.score_one(
                model, bank["index"], path, MASKING, score_fn)
        except Exception as exc:
            raise PredictorError(f"AnomalyDINO inference failed: {exc}") from exc
        latency_ms = 1000 * (perf_counter() - start)

        label = ("full bank" if self.keep_ratio is None
                 else f"{self.keep_ratio:.0%} bank")
        notes = (f"{label}: {bank['bank_size']} patch vectors "
                 f"from {bank['full_size']}, search on {bank['search_backend']}, "
                 f"device {self._model_device}.")
        if setup_ms > 250:
            notes += f" First call built the bank/threshold in {setup_ms / 1000:.1f} s."
        return Prediction(
            method=self.method,
            mode="live",
            category=request.category,
            shots=request.shots,
            seed=request.seed,
            score=float(score),
            threshold=float(threshold),
            anomaly_map=anomaly_map,
            latency_ms=latency_ms,
            setup_ms=setup_ms,
            source=image_id,
            notes=notes,
        )

    def prewarm(self, category: str, shots: int, seed: int) -> None:
        """Build the model, bank and threshold ahead of the first click."""
        with self._lock:
            self._ensure_model()
            self._bank(category, shots, seed)
            self._threshold(category, shots, seed)
