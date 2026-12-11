"""Prediction backends for the demo.

`base` defines the contract, `template` and `dino` run live inference, and
`replay` serves exported runs when a live environment is not available.
"""

from .base import InspectRequest, Prediction, PredictorError

__all__ = ["InspectRequest", "Prediction", "PredictorError"]
