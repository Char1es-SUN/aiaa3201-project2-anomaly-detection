"""Live template-difference inference for a dataset image.

The maths is the project baseline, imported from `project2.template` rather than
copied, so the demo and the reported numbers cannot drift apart. Thresholds come
from the same 20 reserved calibration images per category at the 95th percentile.
"""

from __future__ import annotations

import threading
from pathlib import Path
from time import perf_counter

import numpy as np

from ..config import DATA_ROOT, MANIFEST
from ..data_io import read_json
from .base import InspectRequest, Prediction, PredictorError


def _template_api():
    try:
        from project2 import template as api
    except Exception as exc:  # pragma: no cover - environment dependent
        raise PredictorError(
            "The template baseline needs numpy and opencv. Activate the project "
            f"environment (.venv) and retry. Import error: {exc}"
        ) from exc
    return api


class TemplatePredictor:
    method = "template"
    live = True

    def __init__(self, data_root: Path = DATA_ROOT, manifest_path: Path = MANIFEST):
        self.data_root = Path(data_root)
        self.manifest_path = Path(manifest_path)
        self._lock = threading.Lock()
        self._manifest: dict | None = None
        self._references: dict[tuple[str, int, int], list] = {}
        self._thresholds: dict[tuple[str, int, int], float] = {}

    def available(self) -> tuple[bool, str]:
        try:
            _template_api()
        except PredictorError as exc:
            return False, str(exc)
        return True, ""

    def _split(self) -> dict:
        if self._manifest is None:
            if not self.manifest_path.is_file():
                raise PredictorError(
                    f"Reference manifest not found: {self.manifest_path}. "
                    "Run: python -m project2.manifest"
                )
            self._manifest = read_json(self.manifest_path)
        return self._manifest

    def _reference_ids(self, category: str, shots: int, seed: int) -> list[str]:
        try:
            return list(self._split()[category]["references"][str(shots)][str(seed)])
        except KeyError as exc:
            raise PredictorError(
                f"No reference selection for {category}, {shots}-shot, seed {seed}."
            ) from exc

    def references(self, category: str, shots: int, seed: int) -> list:
        key = (category, shots, seed)
        with self._lock:
            if key not in self._references:
                api = _template_api()
                self._references[key] = [
                    api.resize_short_edge(api.read_color(self.data_root / image_id))
                    for image_id in self._reference_ids(category, shots, seed)
                ]
            return self._references[key]

    def threshold(self, category: str, shots: int, seed: int) -> float:
        """95th percentile of the reserved calibration images' scores."""
        key = (category, shots, seed)
        with self._lock:
            if key in self._thresholds:
                return self._thresholds[key]
        api = _template_api()
        try:
            calibration = self._split()[category]["calibration"]
        except KeyError as exc:
            raise PredictorError(f"Category {category} is not in the reference manifest.") from exc
        references = self.references(category, shots, seed)
        scores = [
            api.predict(api.resize_short_edge(api.read_color(self.data_root / image_id)),
                        references)[0]
            for image_id in calibration
        ]
        threshold = float(np.percentile(scores, 95))
        with self._lock:
            self._thresholds[key] = threshold
        return threshold

    def inspect(self, request: InspectRequest) -> Prediction:
        api = _template_api()
        image_id = request.image_id
        if not image_id.startswith(f"{request.category}/"):
            raise PredictorError(f"{image_id} does not belong to {request.category}.")
        path = self.data_root / image_id
        if not path.is_file():
            raise PredictorError(f"Dataset image not found: {image_id}")
        setup_start = perf_counter()
        references = self.references(request.category, request.shots, request.seed)
        threshold = self.threshold(request.category, request.shots, request.seed)
        setup_ms = 1000 * (perf_counter() - setup_start)
        start = perf_counter()
        score, anomaly_map = api.predict(
            api.resize_short_edge(api.read_color(path)), references)
        latency_ms = 1000 * (perf_counter() - start)
        return Prediction(
            method=self.method,
            mode="live",
            category=request.category,
            shots=request.shots,
            seed=request.seed,
            score=float(score),
            threshold=threshold,
            anomaly_map=anomaly_map,
            latency_ms=latency_ms,
            setup_ms=setup_ms,
            source=image_id,
            notes="Template difference computed on this image with the shared references.",
        )
