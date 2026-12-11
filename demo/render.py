"""Turn a prediction into small PNGs the browser can stack."""

from __future__ import annotations

import base64

import cv2
import numpy as np

from .config import PREVIEW_MAX_EDGE


def fit(image: np.ndarray, max_edge: int = PREVIEW_MAX_EDGE) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(height, width))
    if scale >= 1.0:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def png_data_url(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")



def heatmap_data_url(anomaly_map: np.ndarray, size: tuple[int, int], display_max: float) -> str:
    """Opaque inferno heatmap at exactly the preview size.

    The browser crossfades this layer with the photo, so both layers must have
    the same pixel grid. An opaque map keeps the blend linear: the slider controls
    photo_alpha + heat_alpha = 1 instead of only the overlay strength.

    `display_max` is fixed per method, so one colour means one value across
    samples. It is a display choice only and never touches the score.
    """
    width, height = size
    values = np.nan_to_num(np.asarray(anomaly_map, dtype=np.float32))
    values = cv2.resize(values, (width, height), interpolation=cv2.INTER_LINEAR)
    unit = np.clip(values / max(display_max, 1e-6), 0.0, 1.0)
    # Gamma lifts mid-range distances so weak anomalies are visible without
    # changing the order of values or the per-method scale.
    unit = np.power(unit, 0.7)
    colored = cv2.applyColorMap(np.rint(unit * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return png_data_url(colored)
