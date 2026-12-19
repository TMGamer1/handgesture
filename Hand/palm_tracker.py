"""Palm-centre cursor tracking.

Cursor positioning is derived exclusively from the stable centre of the palm
(a weighted centroid of the wrist and the four knuckle landmarks 0, 5, 9, 13,
17) — never from the index fingertip.  The pulse of the index finger only
*activates* the cursor; it does not decide where the cursor goes.

Pipeline per frame::

    raw landmarks -> palm centre -> One Euro filter -> region remap
                  -> sensitivity gain -> clamp to screen -> jump limiter
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

# Landmarks that define the palm: wrist + the four finger MCP ("knuckle") joints.
PALM_LANDMARK_IDS: Tuple[int, ...] = (0, 5, 9, 13, 17)
# The wrist carries a little less weight than the knuckles so the centroid sits
# in the fleshy middle of the palm rather than at the base of the fingers.
PALM_WEIGHTS: Tuple[float, ...] = (0.30, 0.15, 0.20, 0.18, 0.17)
MCP_LANDMARK_IDS: Tuple[int, ...] = (5, 9, 13, 17)

DEFAULT_REGION = {"left": 0.12, "right": 0.12, "top": 0.14, "bottom": 0.12}


def palm_center(landmarks: np.ndarray) -> np.ndarray:
    """Weighted centroid of the stable palm landmarks -> ``(x, y)``."""
    pts = np.asarray(landmarks, dtype=np.float64)[list(PALM_LANDMARK_IDS), :2]
    weights = np.asarray(PALM_WEIGHTS, dtype=np.float64)
    return (pts * weights[:, None]).sum(axis=0) / weights.sum()


def palm_radius(landmarks: np.ndarray, center: Optional[np.ndarray] = None) -> float:
    """Mean distance from the palm centre to the four knuckles.

    Used as a scale reference so pinch / finger-reach thresholds stay valid
    regardless of how far the hand is from the camera.
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    c = palm_center(pts) if center is None else np.asarray(center, dtype=np.float64)
    mcp = pts[list(MCP_LANDMARK_IDS), :2]
    return float(np.mean(np.linalg.norm(mcp - c[None, :], axis=1))) or 1e-6


def map_palm_to_screen(point: Tuple[float, float], *, sensitivity: float = 1.0,
                       region: Optional[dict] = None,
                       screen_size: Tuple[int, int] = (1920, 1080)) -> Tuple[float, float]:
    """Map a normalized palm centre to screen pixels.

    ``region`` defines the active camera sub-rectangle that spans the screen.
    ``sensitivity`` scales travel around the screen centre (1.0 = edge to edge,
    larger values reach the edges with smaller hand motion).
    """
    r = dict(DEFAULT_REGION)
    if region:
        r.update({k: float(region.get(k, r[k])) for k in r})
    width, height = screen_size

    span_x = max(1e-3, (1.0 - r["right"]) - r["left"])
    span_y = max(1e-3, (1.0 - r["bottom"]) - r["top"])
    u = (float(point[0]) - r["left"]) / span_x
    v = (float(point[1]) - r["top"]) / span_y

    u = 0.5 + (u - 0.5) * float(sensitivity)
    v = 0.5 + (v - 0.5) * float(sensitivity)
    u = min(1.0, max(0.0, u))
    v = min(1.0, max(0.0, v))
    return (u * (width - 1), v * (height - 1))


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al. 2012).

    Low speeds get heavy smoothing (no jitter); fast moves raise the cutoff
    automatically so the cursor never feels sluggish.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.5, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x: Optional[np.ndarray] = None
        self._dx: Optional[np.ndarray] = None
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x = None
        self._dx = None
        self._t = None

    def filter(self, value, timestamp: float) -> np.ndarray:
        x = np.asarray(value, dtype=np.float64)
        if self._x is None or self._t is None:
            self._x = x.copy()
            self._dx = np.zeros_like(x)
            self._t = float(timestamp)
            return x.copy()
        dt = float(timestamp) - self._t
        if dt <= 1e-6:
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-3))) / dt)
        x_hat = a * x + (1.0 - a) * self._x
        self._x, self._dx, self._t = x_hat, dx_hat, float(timestamp)
        return x_hat.copy()


@dataclass
class PalmCursorState:
    """Result of one palm-tracking update."""

    position: Optional[Tuple[float, float]]   # screen pixels when cursor is active
    smooth_norm: Optional[Tuple[float, float]]  # smoothed normalized palm centre
    active: bool = False


class PalmCursorTracker:
    """Turns per-frame palm centres into a smooth, jump-free screen cursor."""

    def __init__(self, screen_size: Tuple[int, int] = (1920, 1080)) -> None:
        self.screen_size = (int(screen_size[0]), int(screen_size[1]))
        self.sensitivity = 1.0
        self.smoothing = 0.55
        self.region = dict(DEFAULT_REGION)
        self.jump_limit_px = 220.0
        self.lost_timeout_s = 0.4

        self._filters: Dict[str, OneEuroFilter] = {}
        self._smooth: Dict[str, np.ndarray] = {}
        self._last_t: Dict[str, float] = {}
        self._active = False
        self._active_label: Optional[str] = None
        self._last_pos: Optional[Tuple[float, float]] = None
        self._last_pos_t: Optional[float] = None
        self._seen_label: Optional[str] = None

    # -- configuration -------------------------------------------------------
    def configure(self, *, sensitivity: Optional[float] = None,
                  smoothing: Optional[float] = None,
                  region: Optional[dict] = None,
                  jump_limit_px: Optional[float] = None,
                  lost_timeout_s: Optional[float] = None,
                  screen_size: Optional[Tuple[int, int]] = None) -> None:
        if sensitivity is not None:
            self.sensitivity = max(0.1, float(sensitivity))
        if smoothing is not None and abs(float(smoothing) - self.smoothing) > 1e-9:
            self.smoothing = min(1.0, max(0.0, float(smoothing)))
            # Cutoff changes take effect immediately on existing filters.
            for f in self._filters.values():
                f.min_cutoff, f.beta = self._filter_params()
        if region is not None:
            merged = dict(DEFAULT_REGION)
            merged.update({k: float(region.get(k, merged[k])) for k in merged})
            self.region = merged
        if jump_limit_px is not None:
            self.jump_limit_px = max(10.0, float(jump_limit_px))
        if lost_timeout_s is not None:
            self.lost_timeout_s = max(0.05, float(lost_timeout_s))
        if screen_size is not None:
            self.screen_size = (int(screen_size[0]), int(screen_size[1]))

    def _filter_params(self) -> Tuple[float, float]:
        s = min(1.0, max(0.0, self.smoothing))
        min_cutoff = 2.4 - 2.05 * s       # 0 -> 2.4 Hz (snappy), 1 -> 0.35 Hz (silk)
        beta = 0.35 + 0.65 * (1.0 - s)    # speed-adaptive response
        return min_cutoff, beta

    # -- state ---------------------------------------------------------------
    def reset(self, label: Optional[str] = None) -> None:
        if label is None:
            self._filters.clear()
            self._smooth.clear()
            self._last_t.clear()
        else:
            self._filters.pop(label, None)
            self._smooth.pop(label, None)
            self._last_t.pop(label, None)

    def _new_filter(self) -> OneEuroFilter:
        min_cutoff, beta = self._filter_params()
        return OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=1.0)

    def _filter(self, label: str, point: np.ndarray, timestamp: float,
                dt_since_last: Optional[float]) -> np.ndarray:
        # Re-acquire from scratch after the hand was lost for a while so old
        # filter history cannot drag the cursor toward a stale position.
        if dt_since_last is not None and dt_since_last > self.lost_timeout_s:
            self.reset(label)
        flt = self._filters.get(label)
        if flt is None:
            flt = self._new_filter()
            self._filters[label] = flt
        smooth = flt.filter(point, timestamp)
        self._smooth[label] = smooth
        self._last_t[label] = timestamp
        return smooth

    # -- update --------------------------------------------------------------
    def update(self, label: Optional[str], palm_norm: Optional[Tuple[float, float]],
               timestamp: float, active: bool) -> PalmCursorState:
        """Feed one frame of palm data.

        ``label``/``palm_norm`` describe the hand chosen to drive the cursor
        (``None`` when no hand is visible). ``active`` is true while the cursor
        activation gesture (index point / pinch / two-finger right click) is
        held.  Position is only returned while active; the cursor simply stays
        where it was when the gesture is released.
        """
        if label is None or palm_norm is None:
            self._seen_label = None
            self._active = False
            self._active_label = None
            self._last_pos = None
            self._last_pos_t = None
            return PalmCursorState(None, None, False)

        point = np.asarray(palm_norm[:2], dtype=np.float64)
        previous_t = self._last_t.get(label)
        dt_prev = None if previous_t is None else (timestamp - previous_t)

        if not active:
            # Keep a smoothed palm position for the UI indicator only.
            smooth = self._filter(label, point, timestamp, dt_prev)
            self._seen_label = label
            self._active = False
            self._active_label = None
            self._last_pos = None
            self._last_pos_t = None
            return PalmCursorState(None, (float(smooth[0]), float(smooth[1])), False)

        fresh_acquisition = (
            not self._active
            or self._active_label != label
            or self._seen_label != label
            or self._last_pos is None
        )
        if fresh_acquisition:
            self.reset(label)
            self._last_pos = None
            self._last_pos_t = None
            dt_prev = None
        smooth = self._filter(label, point, timestamp, dt_prev)
        self._seen_label = label
        self._active = True
        self._active_label = label

        mapped = map_palm_to_screen(
            (float(smooth[0]), float(smooth[1])),
            sensitivity=self.sensitivity,
            region=self.region,
            screen_size=self.screen_size,
        )

        if self._last_pos is None or self._last_pos_t is None:
            pos = mapped
        else:
            dt = max(0.0, timestamp - self._last_pos_t)
            if dt > self.lost_timeout_s:
                pos = mapped  # re-acquired after a gap: allow repositioning
            else:
                max_step = self.jump_limit_px * min(2.0, max(0.4, dt * 30.0))
                dx = mapped[0] - self._last_pos[0]
                dy = mapped[1] - self._last_pos[1]
                dist = math.hypot(dx, dy)
                if dist > max_step > 0:
                    scale = max_step / dist
                    pos = (self._last_pos[0] + dx * scale, self._last_pos[1] + dy * scale)
                else:
                    pos = mapped

        self._last_pos = (float(pos[0]), float(pos[1]))
        self._last_pos_t = timestamp
        return PalmCursorState(self._last_pos, (float(smooth[0]), float(smooth[1])), True)
