"""Hand-gesture recognition from MediaPipe's 21 hand landmarks.

Recognition works on geometry only (joint angles, reach from the palm centre,
pinch distance and finger spread) and never touches the cursor pipeline, so
palm-based cursor tracking and gesture classification stay independent.

Ambiguous poses are separated by finger spread:
  * two fingers together  -> right click, two fingers spread in a V -> peace
  * five fingers together -> open palm, five fingers splayed       -> five fingers
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from palm_tracker import palm_center, palm_radius

# Joint chains: (mcp, pip, dip, tip).  Thumb: (cmc, mcp, ip, tip).
FINGER_JOINTS: Dict[str, Tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
FOUR_FINGERS: Tuple[str, ...] = ("index", "middle", "ring", "pinky")
OTHER_FINGERS: Tuple[str, ...] = ("middle", "ring", "pinky")

# Gestures that keep the palm-driven cursor live while they are held.
CURSOR_ACTIVATION_GESTURES: Tuple[str, ...] = ("index_point", "pinch", "right_click")
# Gestures that can start a swipe sweep.
SWIPE_GESTURES: Tuple[str, ...] = ("open_palm", "five_fingers")


@dataclass(frozen=True)
class GestureThresholds:
    """Tunable recognition thresholds (overridable from settings)."""

    pinch_ratio: float = 0.55          # thumb-tip to index-tip distance / palm radius
    finger_reach: float = 1.9          # fingertip reach from palm centre / palm radius
    thumb_reach: float = 1.55          # thumb-tip reach from palm centre / palm radius
    pip_extended_deg: float = 135.0
    dip_extended_deg: float = 125.0
    thumb_ip_deg: float = 110.0
    five_spread_deg: float = 28.0      # index-to-pinky spread: open palm vs five fingers
    peace_spread_deg: float = 12.0     # index-to-middle spread: right click vs peace

    @classmethod
    def from_mapping(cls, mapping: Optional[dict]) -> "GestureThresholds":
        base = cls()
        if not mapping:
            return base

        def value(key: str, fallback: float) -> float:
            try:
                return float(mapping.get(key, fallback))
            except (TypeError, ValueError):
                return fallback

        return cls(
            pinch_ratio=value("pinch_ratio", base.pinch_ratio),
            finger_reach=value("finger_reach", base.finger_reach),
            thumb_reach=value("thumb_reach", base.thumb_reach),
            five_spread_deg=value("five_spread_deg", base.five_spread_deg),
            peace_spread_deg=value("peace_spread_deg", base.peace_spread_deg),
        )


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at point ``b`` formed by segments ``b->a`` and ``b->c``."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cosang = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


def _vector_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cosang = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


@dataclass
class HandFeatures:
    """Geometric description of one detected hand."""

    label: str
    score: float
    landmarks: np.ndarray                  # (21, 3) normalized image coordinates
    palm_center: np.ndarray                # (x, y) normalized image coordinates
    palm_radius: float                     # aspect-corrected normalized units
    extended: Dict[str, bool] = field(default_factory=dict)
    reach: Dict[str, float] = field(default_factory=dict)
    angles: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    pinch_ratio: float = 1.0
    index_middle_spread_deg: float = 0.0
    index_pinky_spread_deg: float = 0.0
    thumb_direction: str = "up"
    gesture: str = "none"


class GestureRecognizer:
    """Stateless per-hand classifier plus two-hand helpers."""

    def analyze_hand(self, observation, aspect: float,
                     thresholds: Optional[GestureThresholds] = None) -> HandFeatures:
        th = thresholds or GestureThresholds()
        raw = np.asarray(observation.landmarks, dtype=np.float64)
        pts = raw[:, :2].copy()
        pts[:, 0] *= aspect  # aspect-corrected space for rotation/scale math

        center = palm_center(pts)
        radius = palm_radius(pts, center)
        normalized_center = palm_center(raw)  # raw normalized frame coordinates

        reach: Dict[str, float] = {}
        angles: Dict[str, Tuple[float, float]] = {}
        extended: Dict[str, bool] = {}

        for name, (mcp, pip, dip, tip) in FINGER_JOINTS.items():
            reach[name] = float(np.linalg.norm(pts[tip] - center) / radius)
            a_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
            a_dip = _angle_deg(pts[pip], pts[dip], pts[tip])
            angles[name] = (a_pip, a_dip)
            if name == "thumb":
                extended[name] = (
                    reach[name] >= th.thumb_reach and a_dip >= th.thumb_ip_deg
                )
            else:
                extended[name] = (
                    reach[name] >= th.finger_reach
                    and a_pip >= th.pip_extended_deg
                    and a_dip >= th.dip_extended_deg
                )

        pinch_ratio = float(np.linalg.norm(pts[4] - pts[8]) / radius)
        index_dir = pts[8] - pts[5]
        middle_dir = pts[12] - pts[9]
        pinky_dir = pts[20] - pts[17]
        spread_im = _vector_angle_deg(index_dir, middle_dir)
        spread_ip = _vector_angle_deg(index_dir, pinky_dir)

        thumb_vec = pts[4] - pts[2]  # thumb MCP -> thumb tip
        if abs(thumb_vec[1]) >= abs(thumb_vec[0]):
            thumb_dir = "up" if thumb_vec[1] < 0 else "down"
        else:
            thumb_dir = "right" if thumb_vec[0] > 0 else "left"

        features = HandFeatures(
            label=observation.label,
            score=float(observation.score),
            landmarks=raw,
            palm_center=normalized_center,
            palm_radius=radius,
            extended=extended,
            reach=reach,
            angles=angles,
            pinch_ratio=pinch_ratio,
            index_middle_spread_deg=spread_im,
            index_pinky_spread_deg=spread_ip,
            thumb_direction=thumb_dir,
        )
        features.gesture = self.classify(features, th)
        return features

    def classify(self, f: HandFeatures, thresholds: Optional[GestureThresholds] = None) -> str:
        th = thresholds or GestureThresholds()
        ext = f.extended
        count = sum(1 for name in FOUR_FINGERS if ext.get(name, False))
        others = sum(1 for name in OTHER_FINGERS if ext.get(name, False))

        # --- pinch family: thumb tip and index tip touching ------------------
        if f.pinch_ratio <= th.pinch_ratio:
            if others == 3:
                return "ok_sign"
            if others <= 1:
                return "pinch"
            return "none"

        # --- rock: index + pinky out, middle + ring curled -------------------
        if ext.get("index") and ext.get("pinky") and not ext.get("middle") and not ext.get("ring"):
            return "rock_sign"

        # --- thumb-only family: thumbs up / down / thumb left / right --------
        if ext.get("thumb") and count == 0:
            if f.thumb_direction == "up":
                return "thumbs_up"
            if f.thumb_direction == "down":
                return "thumbs_down"
            return "thumb_left" if f.thumb_direction == "left" else "thumb_right"

        # --- four fingers (+ thumb decides four vs five/open palm) -----------
        if count == 4:
            if ext.get("thumb"):
                if f.index_pinky_spread_deg >= th.five_spread_deg:
                    return "five_fingers"
                return "open_palm"
            return "four_fingers"

        if count == 3:
            if ext.get("index") and ext.get("middle") and ext.get("ring"):
                return "three_fingers"
            return "none"

        if count == 2:
            if ext.get("index") and ext.get("middle"):
                if f.index_middle_spread_deg >= th.peace_spread_deg:
                    return "peace"
                return "right_click"
            return "none"

        if count == 1:
            return "index_point" if ext.get("index") else "none"

        if count == 0:
            return "fist"
        return "none"


def two_hand_zoom_metric(hand_a: HandFeatures, hand_b: HandFeatures, aspect: float) -> float:
    """Distance between the two pinch points (thumb/index tip midpoints)."""
    scale = np.array([aspect, 1.0], dtype=np.float64)
    a = hand_a.landmarks
    b = hand_b.landmarks
    pa = ((a[4, :2] + a[8, :2]) * 0.5) * scale
    pb = ((b[4, :2] + b[8, :2]) * 0.5) * scale
    return float(np.linalg.norm(pa - pb))


class SwipeDetector:
    """Detects a fast horizontal sweep of an open palm over a short window."""

    def __init__(self) -> None:
        self._samples: Deque[Tuple[float, float, float]] = deque()
        self._last_fire = -1e9

    def reset(self) -> None:
        self._samples.clear()

    def update(self, point, now: float, window_s: float = 0.22, distance: float = 0.16,
               max_vertical: float = 0.16, cooldown_s: float = 0.7) -> Optional[str]:
        """Feed the palm centre; returns ``"swipe_left"``, ``"swipe_right"`` or ``None``."""
        self._samples.append((float(now), float(point[0]), float(point[1])))
        cutoff = now - window_s * 1.6
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        if len(self._samples) < 2 or (now - self._last_fire) < cooldown_s:
            return None
        reference = None
        for sample in self._samples:
            if now - sample[0] <= window_s + 1e-6 and now - sample[0] >= window_s * 0.35:
                reference = sample
                break
        if reference is None:
            reference = self._samples[0]
        dx = float(point[0]) - reference[1]
        dy = float(point[1]) - reference[2]
        if abs(dx) >= distance and abs(dy) <= max_vertical:
            self._last_fire = now
            self._samples.clear()
            return "swipe_right" if dx > 0 else "swipe_left"
        return None


class ZoomTracker:
    """Converts two-hand pinch distance changes into discrete zoom steps."""

    def __init__(self, alpha: float = 0.45) -> None:
        self._alpha = float(alpha)
        self._smoothed: Optional[float] = None
        self._accum = 0.0

    def reset(self) -> None:
        self._smoothed = None
        self._accum = 0.0

    def update(self, distance: float, step: float = 0.018, max_steps: int = 3) -> int:
        """Returns positive steps to zoom in, negative to zoom out, 0 otherwise."""
        step = max(1e-4, float(step))
        d = float(distance)
        if self._smoothed is None:
            self._smoothed = d
            return 0
        delta = d - self._smoothed
        self._smoothed += self._alpha * delta
        self._accum += delta
        steps = 0
        while abs(self._accum) >= step and abs(steps) < max_steps:
            sign = 1 if self._accum > 0 else -1
            steps += sign
            self._accum -= sign * step
        # Don't let the accumulator run away while at the step cap.
        limit = step * max_steps
        self._accum = max(-limit, min(limit, self._accum))
        return steps

