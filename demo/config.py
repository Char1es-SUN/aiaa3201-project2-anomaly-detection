"""Paths and display constants shared by the demo server and engines.

Everything here mirrors the experiment protocol in `project2.data`; the demo
deliberately keeps its own copy so it can be reviewed and run in isolation.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "VisA_pytorch" / "1cls"
MANIFEST = ROOT / "experiments" / "visa_references.json"
WEB_ROOT = Path(__file__).resolve().parent / "web"

CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)

# One entry per method shown in the UI. `display_max` is a FIXED colour scale,
# not a per-image normalisation: the report protocol forbids rescaling scores
# per test image, and a fixed scale keeps two samples visually comparable.
METHODS = {
    "template": {
        "label": "Template difference",
        "short": "Template",
        "prediction_root": ROOT / "outputs" / "template-full",
        "display_max": 128.0,
        "unit": "gray difference (0-255)",
        "live": True,
        "keep_ratio": None,
        "notes": "Closest normal reference, smoothed absolute difference.",
    },
    "anomalydino": {
        "label": "AnomalyDINO",
        "short": "AnomalyDINO",
        "prediction_root": ROOT / "outputs" / "anomalydino",
        "display_max": 0.5,
        "unit": "cosine distance",
        "live": True,
        "keep_ratio": None,
        "notes": "DINOv2 ViT-S/14, 448 px, agnostic preprocessing, 1-NN bank.",
    },
    "compressed": {
        "label": "Ours - 25% bank",
        "short": "Ours 25%",
        "prediction_root": ROOT / "outputs" / "compressed25",
        "display_max": 0.5,
        "unit": "cosine distance",
        "live": True,
        "keep_ratio": 0.25,
        "notes": "AnomalyDINO with a greedy k-center coreset of the patch bank.",
    },
}

# AnomalyDINO is the headline method and its maps localise far better than the
# template baseline, so the demo opens on it. Template stays one click away.
DEFAULTS = {"method": "anomalydino", "category": "capsules", "shots": 1, "seed": 0}

PREVIEW_MAX_EDGE = 768
MAX_REQUEST_BYTES = 1024 * 1024
