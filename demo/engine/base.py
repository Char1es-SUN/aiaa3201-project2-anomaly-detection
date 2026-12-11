"""The contract every demo backend implements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class PredictorError(RuntimeError):
    """A failure that should be shown to the user, not raised as a 500."""


@dataclass(slots=True)
class InspectRequest:
    method: str
    category: str
    shots: int
    seed: int
    image_id: str


@dataclass(slots=True)
class Prediction:
    """One inspection result.

    `anomaly_map` is a 2-D float array, either aligned with the image or with the
    method's native grid (AnomalyDINO returns its patch grid). Rendering resizes
    it; scoring never does.
    """

    method: str
    mode: str
    category: str
    shots: int
    seed: int
    score: float
    threshold: float
    anomaly_map: np.ndarray
    latency_ms: float = 0.0
    setup_ms: float = 0.0
    source: str = ""
    notes: str = ""

    @property
    def decision(self) -> str:
        return "NG" if self.score > self.threshold else "OK"
