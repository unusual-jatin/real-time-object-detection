"""Thin wrapper around the Mirage on-device vision model.

Mirage (by Cactus Compute) is a ~22 MB model that runs locally, so no internet
connection is needed for inference once the model has been downloaded.

This module hides the raw model output behind a small, typed API:

    detector = MirageDetector(min_confidence=0.3)
    detections = detector.detect(frame_rgb)   # -> list[Detection]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


BOX_SCALE = 1000.0#scale in 0-1000


@dataclass(frozen=True)
class Detection:
    #box in *pixel* coordinates
    label: str
    score: Optional[float]
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    @property
    def caption(self) -> str:
        if self.score is None:
            return self.label
        return f"{self.label} {self.score:.2f}"

class MirageDetector:
    """Runs Mirage on RGB frames and returns parsed detections."""

    def __init__(self, min_confidence: float = 0.30, max_objects: int = 20) -> None:
        try:
            import cactus  # imported lazily so the rest of the project stays importable
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "The 'cactus-compute' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        self.min_confidence = min_confidence
        self.max_objects = max_objects
        self._model = cactus.Mirage()  # loads the locally cached model

    def detect(self, frame_rgb: np.ndarray) -> List[Detection]:
        """Detect objects in an RGB image (H x W x 3, uint8)."""
        height, width = frame_rgb.shape[:2]
        result = self._model.describe(
            frame_rgb,
            sections=["objects"],
            fields=["bbox", "score"],
            conf=self.min_confidence,
            max_objects=self.max_objects,
        )
        return self._parse(result, width, height)

    def _parse(self, result: Dict[str, Any], width: int, height: int) -> List[Detection]:
        detections: List[Detection] = []
        for obj in (result or {}).get("objects", []) or []:
            if not isinstance(obj, dict):
                continue

            label = _extract_label(obj)
            score = _extract_score(obj)
            if score is not None and score < self.min_confidence:
                continue

            for box in _extract_boxes(obj):
                detections.append(
                    Detection(label=label, score=score, box=_to_pixels(box, width, height))
                )
        return detections


def _extract_label(obj: Dict[str, Any]) -> str:
    return str(obj.get("name") or obj.get("label") or obj.get("id") or "object")


def _extract_score(obj: Dict[str, Any]) -> Optional[float]:
    score = obj.get("score")
    try:
        return None if score is None else float(score)
    except (TypeError, ValueError):
        return None


def _extract_boxes(obj: Dict[str, Any]) -> List[Sequence[float]]:
    boxes = obj.get("bbox") or obj.get("bboxes") or obj.get("box")
    if not boxes:
        return []
    # A single box is a flat list of 4 numbers; several boxes are a list of lists.
    if not isinstance(boxes[0], (list, tuple)):
        boxes = [boxes]
    return [b for b in boxes if len(b) >= 4]


def _to_pixels(box: Sequence[float], width: int, height: int) -> Tuple[int, int, int, int]:
    x1 = int(box[0] * width / BOX_SCALE)
    y1 = int(box[1] * height / BOX_SCALE)
    x2 = int(box[2] * width / BOX_SCALE)
    y2 = int(box[3] * height / BOX_SCALE)
    # Clamp to the frame so drawing never goes out of bounds.
    x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
    y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
    return x1, y1, x2, y2
