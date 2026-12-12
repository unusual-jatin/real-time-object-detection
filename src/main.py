"""Real-time object detection with Mirage.

Examples

    python src/main.py                        # default webcam
    python src/main.py --source 1             # second camera
    python src/main.py --source clip.mp4      # video file
    python src/main.py --save-video results/out.mp4 --headless
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import cv2

from detector import MirageDetector
from visualization import draw_detections, draw_hud

LOG = logging.getLogger("mirage-demo")
WINDOW_NAME = "Mirage real-time detection"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time object detection using Mirage.")
    p.add_argument("--source", default="0",
                   help="Camera index (e.g. 0) or path to a video file. Default: 0")
    p.add_argument("--conf", type=float, default=0.30, help="Minimum confidence (default: 0.30)")
    p.add_argument("--max-objects", type=int, default=20, help="Max objects per frame (default: 20)")
    p.add_argument("--width", type=int, default=None, help="Request camera frame width")
    p.add_argument("--height", type=int, default=None, help="Request camera frame height")
    p.add_argument("--save-video", type=str, default=None, help="Write the annotated stream to this file (.mp4)")
    p.add_argument("--headless", action="store_true", help="Do not open a preview window")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (useful for tests)")
    return p.parse_args(argv)


def open_source(source: str, width: Optional[int], height: Optional[int]) -> cv2.VideoCapture:
    src: Union[int, str] = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source '{source}'. For cameras, try --source 1.")
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def make_writer(path: str, cap: cv2.VideoCapture) -> cv2.VideoWriter:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    if fps <= 1 or fps > 120:
        fps = 20.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def save_snapshot(frame) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"detection_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    cv2.imwrite(str(path), frame)
    return path


def run(args: argparse.Namespace) -> int:
    detector = MirageDetector(min_confidence=args.conf, max_objects=args.max_objects)
    cap = open_source(args.source, args.width, args.height)
    writer = None
    fps, prev, frames = 0.0, time.perf_counter(), 0

    LOG.info("Running. Press 'q' in the window to quit, 's' to save a snapshot.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                LOG.info("End of stream.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                detections = detector.detect(rgb)
            except Exception as exc:  # keep the stream alive on a bad frame
                LOG.warning("Detection failed on a frame: %s", exc)
                detections = []

            draw_detections(frame, detections)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6)) if fps else 1.0 / max(now - prev, 1e-6)
            prev = now
            draw_hud(frame, fps, len(detections))

            if args.save_video:
                if writer is None:
                    writer = make_writer(args.save_video, cap)
                writer.write(frame)

            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break

            if not args.headless:
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    LOG.info("Saved snapshot: %s", save_snapshot(frame))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            LOG.info("Saved video: %s", args.save_video)
        if not args.headless:
            cv2.destroyAllWindows()
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
