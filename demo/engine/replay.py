"""Serve predictions that were already exported by an experiment run.

This is the only backend that works for every method today: it needs no torch,
no GPU and no reference images, just the `outputs/<run>` tree the sweep wrote.
Replay is what the recorded demo and the report figures can rely on.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from ..data_io import read_json
from .base import Prediction, PredictorError


def map_path(run_dir: Path, image_id: str) -> Path:
    """Same convention as `project2.data.anomaly_map_path`."""
    relative = Path(*Path(image_id).parts[1:])
    return run_dir / "maps" / relative.with_suffix(relative.suffix + ".npy")


class ReplayPredictor:
    method = "replay"

    def __init__(self, root: Path, method: str):
        self.root = Path(root)
        self.method = method
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int, int], dict] = {}

    def run_dir(self, category: str, shots: int, seed: int) -> Path:
        return self.root / f"shot-{shots}" / f"seed-{seed}" / category

    def is_available(self, category: str, shots: int, seed: int) -> bool:
        return (self.run_dir(category, shots, seed) / "predictions.json").is_file()

    def predictions(self, category: str, shots: int, seed: int) -> dict:
        key = (category, shots, seed)
        with self._lock:
            if key not in self._cache:
                path = self.run_dir(category, shots, seed) / "predictions.json"
                if not path.is_file():
                    raise PredictorError(
                        f"No exported run for {self.method} / {category} / {shots}-shot / seed {seed}."
                    )
                self._cache[key] = read_json(path)
            return self._cache[key]

    def inspect(self, image_id: str, category: str, shots: int, seed: int) -> Prediction:
        predictions = self.predictions(category, shots, seed)
        scores = predictions["scores"]
        if image_id not in scores:
            raise PredictorError(f"{image_id} is not part of this exported run.")
        if not image_id.startswith(f"{category}/"):
            raise PredictorError(f"{image_id} does not belong to category {category}.")
        path = map_path(self.run_dir(category, shots, seed), image_id)
        if not path.is_file():
            raise PredictorError(f"Missing exported anomaly map: {path}")
        anomaly_map = np.load(path, allow_pickle=False)
        if anomaly_map.ndim != 2:
            raise PredictorError(f"Expected a 2-D anomaly map in {path}")
        return Prediction(
            method=self.method,
            mode="replay",
            category=category,
            shots=shots,
            seed=seed,
            score=float(scores[image_id]),
            threshold=float(predictions["threshold"]),
            anomaly_map=np.nan_to_num(anomaly_map),
            latency_ms=0.0,
            source=image_id,
            notes="Served from an exported run; no inference was performed.",
        )
