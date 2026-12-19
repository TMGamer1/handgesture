"""Synthetic MediaPipe-style hand landmarks for deterministic unit tests.

Landmarks are built in an aspect-corrected "hand unit" space (hand length
normalised to 1.0, wrist at the origin, fingers pointing up / -y) and then
projected into normalized image coordinates.
"""
from __future__ import annotations

import numpy as np

from hand_tracker import HandObservation

ASPECT = 640.0 / 480.0
PALM_SCALE = 0.30  # hand length as a fraction of the frame height

# (mcp, s1, s2, s3) finger segment lengths in hand units
FINGER_GEOMETRY = {
    "index": ((-0.20, -0.45), (0.20, 0.13, 0.10)),
    "middle": ((-0.04, -0.50), (0.22, 0.14, 0.11)),
    "ring": ((0.11, -0.48), (0.19, 0.12, 0.09)),
    "pinky": ((0.25, -0.43), (0.15, 0.10, 0.08)),
}
MCP_UNITS = {
    "index": (-0.20, -0.45),
    "middle": (-0.04, -0.50),
    "ring": (0.11, -0.48),
    "pinky": (0.25, -0.43),
}
# Palm centroid in hand units (matches palm_tracker weights) used to place the palm.
_PALM_ESTIMATE = np.array([0.0243, -0.327])
PALM_RADIUS_UNITS = 0.216

THUMB_POSES = {
    "tuck": [(0.10, -0.10), (0.14, -0.22), (0.10, -0.31), (0.05, -0.37)],
    "up": [(0.15, -0.10), (0.18, -0.26), (0.21, -0.45), (0.24, -0.66)],
    "down": [(0.14, -0.12), (0.18, -0.04), (0.20, 0.12), (0.21, 0.28)],
    "left": [(0.05, -0.12), (-0.10, -0.16), (-0.26, -0.20), (-0.42, -0.23)],
    "right": [(0.10, -0.12), (0.25, -0.16), (0.41, -0.20), (0.57, -0.23)],
    "pinch": [(0.06, -0.10), (0.02, -0.24), (-0.03, -0.40), (-0.06, -0.62)],
    "ok": [(0.06, -0.12), (0.04, -0.28), (-0.01, -0.44), (-0.075, -0.685)],
}

# Per-pose finger configuration: direction vector for extended fingers,
# "curl" for folded fingers.
FINGER_POSES = {
    "open_palm": {"index": (-0.04, -1), "middle": (0, -1), "ring": (0.03, -1), "pinky": (0.07, -1), "thumb": "right"},
    "five_fingers": {"index": (-0.30, -1), "middle": (-0.05, -1), "ring": (0.20, -1), "pinky": (0.45, -1), "thumb": "up"},
    "fist": {"index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl", "thumb": "tuck"},
    "index_point": {"index": (0, -1), "middle": "curl", "ring": "curl", "pinky": "curl", "thumb": "tuck"},
    "pinch": {"index": "pinch_bend", "middle": "curl", "ring": "curl", "pinky": "curl", "thumb": "pinch"},
    "ok_sign": {"index": "ok_bend", "middle": (0, -1), "ring": (0.04, -1), "pinky": (0.08, -1), "thumb": "ok"},
    "right_click": {"index": (-0.03, -1), "middle": (0.03, -1), "ring": "curl", "pinky": "curl", "thumb": "tuck"},
    "peace": {"index": (-0.25, -1), "middle": (0.25, -1), "ring": "curl", "pinky": "curl", "thumb": "tuck"},
    "three_fingers": {"index": (-0.04, -1), "middle": (0, -1), "ring": (0.04, -1), "pinky": "curl", "thumb": "tuck"},
    "four_fingers": {"index": (-0.04, -1), "middle": (0, -1), "ring": (0.04, -1), "pinky": (0.08, -1), "thumb": "tuck"},
    "thumbs_up": {"index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl", "thumb": "up"},
    "thumbs_down": {"index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl", "thumb": "down"},
    "thumb_left": {"index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl", "thumb": "left"},
    "thumb_right": {"index": "curl", "middle": "curl", "ring": "curl", "pinky": "curl", "thumb": "right"},
    "rock_sign": {"index": (-0.05, -1), "middle": "curl", "ring": "curl", "pinky": (0.10, -1), "thumb": "tuck"},
    "rock_sign_thumb": {"index": (-0.05, -1), "middle": "curl", "ring": "curl", "pinky": (0.10, -1), "thumb": "right"},
}

# Bent-index chains (mcp, pip, dip, tip) in hand units for pinch / OK poses.
BENT_INDEX = {
    "pinch_bend": [(-0.20, -0.45), (-0.20, -0.62), (-0.14, -0.70), (-0.06, -0.64)],
    "ok_bend": [(-0.20, -0.45), (-0.21, -0.60), (-0.16, -0.70), (-0.08, -0.70)],
}


def _unit(vec):
    v = np.asarray(vec, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def hand_points_units(pose: str):
    """Return 21 (x, y) points in hand units (wrist at origin, y up = -y)."""
    cfg = FINGER_POSES[pose]
    pts = np.zeros((21, 2), dtype=np.float64)
    pts[0] = (0.0, 0.0)
    finger_slots = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
                    "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
    for name, (mcp, lengths) in FINGER_GEOMETRY.items():
        base = np.asarray(mcp, dtype=np.float64)
        spec = cfg[name]
        idx = finger_slots[name]
        if isinstance(spec, str):
            if spec in BENT_INDEX:
                chain = BENT_INDEX[spec]
                for k, slot in enumerate(idx):
                    pts[slot] = chain[k]
                continue
            # curled: PIP rises a little then folds back toward the palm
            d = _unit((base[0] - 0.02, -1.0))
            pip = base + d * lengths[0] * 0.78
            inward = -np.sign(base[0] - 0.02) if abs(base[0] - 0.02) > 1e-6 else 0.0
            fold = _unit((inward * 0.25, 0.97))
            dip = pip + fold * lengths[1]
            tip = dip + fold * lengths[2] * 0.9
            pts[list(idx)] = np.stack((base, pip, dip, tip))
        else:
            d = _unit(spec)
            pip = base + d * lengths[0]
            dip = pip + d * lengths[1]
            tip = dip + d * lengths[2]
            pts[list(idx)] = np.stack((base, pip, dip, tip))
    thumb = THUMB_POSES[cfg["thumb"]]
    for slot, point in zip((1, 2, 3, 4), thumb):
        pts[slot] = point
    return pts


def make_landmarks(pose: str, *, palm_at=(0.5, 0.55), scale: float = PALM_SCALE,
                   aspect: float = ASPECT) -> np.ndarray:
    """Project a pose so that its palm centre lands at ``palm_at`` (normalized)."""
    pts = hand_points_units(pose)
    # palm centroid of the synthetic pose (same weights as the application)
    weights = np.array([0.30, 0.15, 0.20, 0.18, 0.17])
    palm_units = (pts[[0, 5, 9, 13, 17]] * weights[:, None]).sum(axis=0)
    tx, ty = palm_at
    corrected = np.empty((21, 2), dtype=np.float64)
    corrected[:, 0] = tx * aspect + (pts[:, 0] - palm_units[0]) * scale
    corrected[:, 1] = ty + (pts[:, 1] - palm_units[1]) * scale
    out = np.zeros((21, 3), dtype=np.float32)
    out[:, 0] = corrected[:, 0] / aspect
    out[:, 1] = corrected[:, 1]
    return out


def make_hand(pose: str, *, palm_at=(0.5, 0.55), label: str = "Right",
              score: float = 0.98, scale: float = PALM_SCALE, aspect: float = ASPECT) -> HandObservation:
    return HandObservation(label=label, score=score,
                           landmarks=make_landmarks(pose, palm_at=palm_at, scale=scale, aspect=aspect))
