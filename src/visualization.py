"""Drawing helpers: bounding boxes, labels and the on-screen HUD."""

from __future__ import annotations

import colorsys
import hashlib
from typing import Iterable, Tuple

import cv2
import numpy as np

from detector import Detection

FONT = cv2.FONT_HERSHEY_SIMPLEX
Color = Tuple[int, int, int]


def color_for_label(label: str) -> Color:
    """Return a stable, visually distinct BGR colour for each label."""
    digest = hashlib.md5(label.encode("utf-8")).digest()
    hue = digest[0] / 255.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_detections(frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    """Draw boxes and caption tags onto ``frame`` (in place) and return it."""
    for det in detections:
        x1, y1, x2, y2 = det.box
        color = color_for_label(det.label)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (tw, th), baseline = cv2.getTextSize(det.caption, FONT, 0.6, 2)
        tag_top = max(y1 - th - baseline - 6, 0)
        tag_bottom = tag_top + th + baseline + 6
        cv2.rectangle(frame, (x1, tag_top), (x1 + tw + 8, tag_bottom), color, -1)
        cv2.putText(
            frame, det.caption, (x1 + 4, tag_bottom - baseline - 3),
            FONT, 0.6, (0, 0, 0), 2, cv2.LINE_AA,
        )
    return frame


def draw_hud(frame: np.ndarray, fps: float, object_count: int) -> np.ndarray:
    """Draw FPS, object count and key hints in the top-left corner."""
    lines = [
        f"{fps:5.1f} FPS | {object_count} object(s)",
        "q: quit   s: save snapshot",
    ]
    for i, line in enumerate(lines):
        y = 24 + i * 22
        cv2.putText(frame, line, (10, y), FONT, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
