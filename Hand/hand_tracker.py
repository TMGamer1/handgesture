"""MediaPipe hand landmark detection (Tasks API, mediapipe >= 0.10 / 1.x).

Wraps ``HandLandmarker`` in VIDEO mode, converts results into plain numpy
arrays and exposes the skeleton connections so the rest of the application
never has to touch MediaPipe directly.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from settings import DEFAULT_MODEL_PATH

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MIN_MODEL_BYTES = 500_000


class ModelMissingError(RuntimeError):
    """Raised when the hand landmark model file is missing and cannot be fetched."""


def ensure_model(model_path: Optional[os.PathLike | str] = None, allow_download: bool = True) -> Path:
    """Return the path to a usable ``hand_landmarker.task`` file.

    The model is a free, openly hosted Google MediaPipe asset (no account or
    API key). If it is missing and ``allow_download`` is true it is fetched
    once and cached in ``models/``.
    """
    path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if path.is_file() and path.stat().st_size >= MIN_MODEL_BYTES:
        return path
    if not allow_download:
        raise ModelMissingError(
            f"Hand landmark model not found at {path}. Run: python hand_tracker.py --download"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".download")
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "PalmControl/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as fh:
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        if tmp.stat().st_size < MIN_MODEL_BYTES:
            raise OSError("downloaded model file is unexpectedly small")
        os.replace(tmp, path)
    except Exception as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise ModelMissingError(
            f"Hand landmark model is missing at {path} and could not be downloaded: {exc}"
        ) from exc
    return path


@dataclass
class HandObservation:
    """One detected hand in normalized image coordinates."""

    label: str                 # "Left" or "Right" (user's hand, mirrored input)
    score: float               # handedness classification confidence
    landmarks: np.ndarray      # (21, 3) float32, x/y normalized to [0, 1], z relative depth


def _load_connections() -> List[tuple]:
    try:
        from mediapipe.tasks.python import vision
        conns = vision.HandLandmarksConnections.HAND_CONNECTIONS
        return [(int(c.start), int(c.end)) for c in conns]
    except Exception:  # pragma: no cover - fallback for API changes
        return [
            (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
            (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
        ]


HAND_CONNECTIONS: List[tuple] = _load_connections()


class HandTracker:
    """Detects up to ``num_hands`` hands and returns their 21 landmarks."""

    def __init__(self, model_path: Optional[os.PathLike | str] = None, *,
                 num_hands: int = 2, min_detection: float = 0.6,
                 min_presence: float = 0.6, min_tracking: float = 0.6,
                 allow_download: bool = True) -> None:
        from mediapipe.tasks.python import BaseOptions, vision
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions

        path = ensure_model(model_path, allow_download=allow_download)
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max(1, min(2, int(num_hands))),
            min_hand_detection_confidence=float(min_detection),
            min_hand_presence_confidence=float(min_presence),
            min_tracking_confidence=float(min_tracking),
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._mp = None
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[HandObservation]:
        """Run detection on a BGR frame. ``timestamp_ms`` must be non-decreasing."""
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return []
        import mediapipe as mp

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(timestamp_ms)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)

        observations: List[HandObservation] = []
        all_landmarks = result.hand_landmarks or []
        all_handedness = result.handedness or []
        for i, landmarks in enumerate(all_landmarks):
            if landmarks is None or len(landmarks) < 21:
                continue
            arr = np.array([[lm.x, lm.y, lm.z] for lm in landmarks[:21]], dtype=np.float32)
            label, score = "Right", 0.0
            if i < len(all_handedness) and all_handedness[i]:
                category = all_handedness[i][0]
                label = getattr(category, "category_name", None) or "Right"
                score = float(getattr(category, "score", 0.0) or 0.0)
            observations.append(HandObservation(label=str(label), score=score, landmarks=arr))
        return observations

    def close(self) -> None:
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass


if __name__ == "__main__":  # pragma: no cover - manual asset download helper
    import sys

    if "--download" in sys.argv:
        target = ensure_model()
        print(f"Model ready: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    else:
        print("Usage: python hand_tracker.py --download")
