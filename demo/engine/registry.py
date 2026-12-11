"""Pick a backend for a request and expose what the UI may offer."""

from __future__ import annotations

from pathlib import Path

from ..config import CATEGORIES, DEFAULTS, METHODS, SEEDS, SHOTS
from .base import InspectRequest, Prediction, PredictorError
from .dino import AnomalyDINOLive, environment_report
from .replay import ReplayPredictor
from .template import TemplatePredictor


class Engines:
    def __init__(self):
        self.replay: dict[str, ReplayPredictor] = {}
        for method, spec in METHODS.items():
            root = Path(spec["prediction_root"])
            if root.is_dir():
                self.replay[method] = ReplayPredictor(root, method)

        # Live backends are constructed eagerly but stay lazy internally: nothing
        # imports torch until the first AnomalyDINO request.
        self.live = {
            "template": TemplatePredictor(),
            "anomalydino": AnomalyDINOLive("anomalydino", keep_ratio=None),
            "compressed": AnomalyDINOLive(
                "compressed", keep_ratio=METHODS["compressed"]["keep_ratio"]),
        }
        self._live_status: dict[str, tuple[bool, str]] = {}

    # -- discovery ---------------------------------------------------------
    def _live_status_for(self, method: str) -> tuple[bool, str]:
        if method not in self._live_status:
            predictor = self.live.get(method)
            if predictor is None:
                self._live_status[method] = (False, "no live backend")
            else:
                self._live_status[method] = predictor.available()
        return self._live_status[method]

    def _replay_available(self, method: str) -> bool:
        predictor = self.replay.get(method)
        if predictor is None:
            return False
        return predictor.is_available(DEFAULTS["category"], DEFAULTS["shots"], DEFAULTS["seed"])

    def meta(self) -> dict:
        methods = []
        for method, spec in METHODS.items():
            live_ok, live_reason = self._live_status_for(method)
            replay_ok = self._replay_available(method)
            methods.append({
                "id": method,
                "label": spec["label"],
                "short": spec["short"],
                "unit": spec["unit"],
                "displayMax": spec["display_max"],
                "notes": spec["notes"],
                "replay": replay_ok,
                "live": live_ok,
                "liveReason": live_reason or None,
                "enabled": live_ok or replay_ok,
            })
        return {
            "categories": list(CATEGORIES),
            "shots": list(SHOTS),
            "seeds": list(SEEDS),
            "methods": methods,
            "defaults": DEFAULTS,
            "dataset": self.live["template"].data_root.is_dir(),
            "dino_environment": environment_report(),
        }

    def samples(self, category: str, limit: int = 24) -> list[dict]:
        """Balanced good/bad test images, read from the prepared split.

        The strip must work even when no exported run exists, so it lists the
        dataset rather than the predictions.
        """
        from ..config import DATA_ROOT

        root = Path(DATA_ROOT) / category / "test"
        try:
            good = sorted(path.name for path in (root / "good").iterdir()
                          if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"))
            bad = sorted(path.name for path in (root / "bad").iterdir()
                         if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"))
        except OSError as exc:
            raise PredictorError(f"Cannot list test images for {category}: {exc}") from exc
        if not good and not bad:
            raise PredictorError(f"No test images found for {category} under {root}.")
        ordered: list[dict] = []
        for index in range(max(len(good), len(bad))):
            if index < len(good):
                ordered.append({"id": f"{category}/test/good/{good[index]}", "label": "OK"})
            if index < len(bad):
                ordered.append({"id": f"{category}/test/bad/{bad[index]}", "label": "NG"})
        return ordered[:limit]

    def prewarm(self) -> None:
        """Build the default method's model, bank and threshold up front."""
        method = DEFAULTS["method"]
        predictor = self.live.get(method)
        if predictor is None or not self._live_status_for(method)[0]:
            return
        if hasattr(predictor, "prewarm"):
            predictor.prewarm(DEFAULTS["category"], DEFAULTS["shots"], DEFAULTS["seed"])

    # -- inference ---------------------------------------------------------
    def inspect(self, request: InspectRequest) -> Prediction:
        spec = METHODS.get(request.method)
        if spec is None:
            raise PredictorError(f"Unknown method: {request.method}")
        if request.category not in CATEGORIES:
            raise PredictorError(f"Unknown category: {request.category}")
        if not request.image_id:
            raise PredictorError("No image selected.")

        live_ok, live_reason = self._live_status_for(request.method)
        if live_ok:
            return self.live[request.method].inspect(request)

        replay = self.replay.get(request.method)
        if replay is not None and replay.is_available(
                request.category, request.shots, request.seed):
            return replay.inspect(request.image_id, request.category,
                                  request.shots, request.seed)

        raise PredictorError(
            f"{spec['short']} cannot score this image: live inference is unavailable "
            f"({live_reason}) and no exported run matches this selection."
        )
