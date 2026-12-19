"""Persistent settings plus the gesture and action catalogs for Palm Control.

The engine and the UI both read from this module so the two sides never drift
apart. Settings are stored as JSON next to the application and deep-merged with
:data:`DEFAULTS` on load, keeping older settings files forward compatible.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

APP_NAME = "Palm Control"
APP_VERSION = "1.0.0"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = APP_DIR / "models" / "hand_landmarker.task"
DEFAULT_SETTINGS_PATH = APP_DIR / "settings.json"

# ---------------------------------------------------------------------------
# Catalogs
# ---------------------------------------------------------------------------

#: Every gesture the recognizer can produce, with its default action binding.
GESTURES: List[Dict[str, str]] = [
    {"id": "open_palm", "label": "Open Palm", "glyph": "✋", "default_action": "media_play_pause",
     "summary": "Play / resume media (fingers held together)"},
    {"id": "fist", "label": "Closed Fist", "glyph": "✊", "default_action": "media_stop",
     "summary": "Pause / stop media"},
    {"id": "index_point", "label": "Index Finger", "glyph": "☝", "default_action": "cursor_mode",
     "summary": "Activates palm-centre cursor tracking"},
    {"id": "pinch", "label": "Thumb + Index Pinch", "glyph": "🤏", "default_action": "left_click",
     "summary": "Left click at the cursor position"},
    {"id": "right_click", "label": "Index + Middle (together)", "glyph": "🖱", "default_action": "right_click",
     "summary": "Right click — keep the two fingers close together"},
    {"id": "three_fingers", "label": "Three Fingers", "glyph": "3", "default_action": "scroll_up",
     "summary": "Scroll up while held"},
    {"id": "four_fingers", "label": "Four Fingers", "glyph": "4", "default_action": "scroll_down",
     "summary": "Scroll down while held"},
    {"id": "thumbs_up", "label": "Thumbs Up", "glyph": "👍", "default_action": "volume_up",
     "summary": "Volume up while held"},
    {"id": "thumbs_down", "label": "Thumbs Down", "glyph": "👎", "default_action": "volume_down",
     "summary": "Volume down while held"},
    {"id": "peace", "label": "Peace Sign", "glyph": "✌", "default_action": "screenshot",
     "summary": "Take a screenshot — two fingers spread in a V"},
    {"id": "swipe_left", "label": "Swipe Left", "glyph": "⬅", "default_action": "previous_action",
     "summary": "Previous action — sweep an open hand left"},
    {"id": "swipe_right", "label": "Swipe Right", "glyph": "➡", "default_action": "next_action",
     "summary": "Next action — sweep an open hand right"},
    {"id": "ok_sign", "label": "OK Sign", "glyph": "👌", "default_action": "enter",
     "summary": "Enter / confirm — thumb and index form a ring"},
    {"id": "rock_sign", "label": "Rock Sign", "glyph": "🤘", "default_action": "fullscreen",
     "summary": "Toggle full screen (F11)"},
    {"id": "five_fingers", "label": "Five Fingers", "glyph": "🖐", "default_action": "show_desktop",
     "summary": "Show desktop — all five fingers spread wide"},
    {"id": "two_hand_pinch", "label": "Two-Hand Pinch", "glyph": "🔍", "default_action": "zoom",
     "summary": "Zoom — pinch with both hands and move them apart / together"},
    {"id": "thumb_left", "label": "Thumb Left", "glyph": "👈", "default_action": "snap_left",
     "summary": "Snap the active window to the left half"},
    {"id": "thumb_right", "label": "Thumb Right", "glyph": "👉", "default_action": "snap_right",
     "summary": "Snap the active window to the right half"},
]

#: Everything a gesture can be mapped to. ``continuous`` actions repeat while
#: the gesture is held; ``repeat_ms`` controls the repeat interval.
ACTIONS: List[Dict[str, Any]] = [
    {"id": "cursor_mode", "label": "Activate palm cursor", "continuous": False, "repeat_ms": 0},
    {"id": "left_click", "label": "Left click", "continuous": False, "repeat_ms": 0},
    {"id": "right_click", "label": "Right click", "continuous": False, "repeat_ms": 0},
    {"id": "double_click", "label": "Double click", "continuous": False, "repeat_ms": 0},
    {"id": "scroll_up", "label": "Scroll up", "continuous": True, "repeat_ms": 110},
    {"id": "scroll_down", "label": "Scroll down", "continuous": True, "repeat_ms": 110},
    {"id": "zoom", "label": "Zoom in / out", "continuous": True, "repeat_ms": 70},
    {"id": "volume_up", "label": "Volume up", "continuous": True, "repeat_ms": 180},
    {"id": "volume_down", "label": "Volume down", "continuous": True, "repeat_ms": 180},
    {"id": "mute", "label": "Mute / unmute", "continuous": False, "repeat_ms": 0},
    {"id": "media_play_pause", "label": "Play / pause media", "continuous": False, "repeat_ms": 0},
    {"id": "media_stop", "label": "Stop / pause media", "continuous": False, "repeat_ms": 0},
    {"id": "media_next", "label": "Next track", "continuous": False, "repeat_ms": 0},
    {"id": "media_prev", "label": "Previous track", "continuous": False, "repeat_ms": 0},
    {"id": "enter", "label": "Enter / confirm", "continuous": False, "repeat_ms": 0},
    {"id": "fullscreen", "label": "Toggle full screen (F11)", "continuous": False, "repeat_ms": 0},
    {"id": "show_desktop", "label": "Show desktop (Win + D)", "continuous": False, "repeat_ms": 0},
    {"id": "snap_left", "label": "Snap window left (Win + ←)", "continuous": False, "repeat_ms": 0},
    {"id": "snap_right", "label": "Snap window right (Win + →)", "continuous": False, "repeat_ms": 0},
    {"id": "previous_action", "label": "Previous action (Alt + ←)", "continuous": False, "repeat_ms": 0},
    {"id": "next_action", "label": "Next action (Alt + →)", "continuous": False, "repeat_ms": 0},
    {"id": "screenshot", "label": "Take screenshot", "continuous": False, "repeat_ms": 0},
    {"id": "none", "label": "Disabled / no action", "continuous": False, "repeat_ms": 0},
]

GESTURE_BY_ID: Dict[str, Dict[str, str]] = {g["id"]: g for g in GESTURES}
ACTION_BY_ID: Dict[str, Dict[str, Any]] = {a["id"]: a for a in ACTIONS}


def gesture_label(gesture_id: str) -> str:
    """Human readable name for a gesture id."""
    if gesture_id in ("none", "", None):
        return "No gesture"
    return GESTURE_BY_ID.get(gesture_id, {}).get("label", gesture_id)


def gesture_glyph(gesture_id: str) -> str:
    if gesture_id in ("none", "", None):
        return "·"
    return GESTURE_BY_ID.get(gesture_id, {}).get("glyph", "•")


def action_label(action_id: str) -> str:
    return ACTION_BY_ID.get(action_id, {}).get("label", action_id)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULTS: Dict[str, Any] = {
    "camera": {
        "index": 0,
        "width": 640,
        "height": 480,
        "fps": 30,
        "mirror": True,
    },
    "tracking": {
        "enabled": True,
        # "either" | "right" | "left" — preferred hand that drives the cursor
        "hand": "either",
        "sensitivity": 1.0,
        # 0 = raw / very responsive, 1 = heavily smoothed
        "smoothing": 0.55,
        # maximum cursor travel per 1/30 s step (anti-jump guard)
        "jump_limit_px": 220.0,
        "lost_timeout_s": 0.4,
        "region": {"left": 0.12, "right": 0.12, "top": 0.14, "bottom": 0.12},
        "show_landmarks": True,
        "show_palm_center": True,
    },
    "gestures": {
        "hold_ms": 120,
        "cooldown_ms": 450,
        "enabled": {g["id"]: True for g in GESTURES},
        "mapping": {g["id"]: g["default_action"] for g in GESTURES},
        "thresholds": {
            "pinch_ratio": 0.55,
            "finger_reach": 1.9,
            "thumb_reach": 1.55,
            "five_spread_deg": 28.0,
            "peace_spread_deg": 12.0,
        },
        "swipe": {
            "window_ms": 220,
            "distance": 0.16,
            "max_vertical": 0.16,
            "cooldown_ms": 700,
        },
    },
    "actions": {
        "scroll_clicks": 3,
        "zoom_step": 0.018,
        "screenshot_dir": "",
    },
    "recognition": {
        "num_hands": 2,
        "min_detection_confidence": 0.6,
        "min_presence_confidence": 0.6,
        "min_tracking_confidence": 0.6,
    },
}

def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``base`` with values from ``override`` merged in recursively."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class Settings:
    """Thread-safe JSON backed settings store with dotted-path access."""

    def __init__(self, path: Optional[os.PathLike | str] = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
        self._lock = threading.RLock()
        self._data: Dict[str, Any] = copy.deepcopy(DEFAULTS)
        self._listeners: List[Callable[[str, Any], None]] = []
        self.load()

    # -- persistence -----------------------------------------------------
    def load(self) -> None:
        loaded: Dict[str, Any] = {}
        try:
            if self.path.is_file():
                with open(self.path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                if isinstance(raw, dict):
                    loaded = raw
        except (OSError, ValueError):
            loaded = {}
        with self._lock:
            self._data = _deep_merge(DEFAULTS, loaded)

    def save(self) -> None:
        with self._lock:
            data = copy.deepcopy(self._data)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError:
            # A read-only install directory must not crash the controller.
            pass

    # -- access ------------------------------------------------------------
    def _resolve(self, data: Dict[str, Any], dotted: str) -> Any:
        node: Any = data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node

    def get(self, dotted: str, default: Any = None) -> Any:
        with self._lock:
            value = self._resolve(self._data, dotted)
            if value is None and default is None and dotted not in self._data:
                return default
            return copy.deepcopy(value) if isinstance(value, (dict, list)) else value

    def set(self, dotted: str, value: Any, *, save: bool = True) -> None:
        with self._lock:
            parts = dotted.split(".")
            node = self._data
            for part in parts[:-1]:
                nxt = node.get(part)
                if not isinstance(nxt, dict):
                    nxt = {}
                    node[part] = nxt
                node = nxt
            node[parts[-1]] = copy.deepcopy(value)
        if save:
            self.save()
        for listener in list(self._listeners):
            try:
                listener(dotted, value)
            except Exception:
                pass

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def reset(self, *, save: bool = True) -> None:
        with self._lock:
            self._data = copy.deepcopy(DEFAULTS)
        if save:
            self.save()
        for listener in list(self._listeners):
            try:
                listener("*", None)
            except Exception:
                pass

    def add_listener(self, callback: Callable[[str, Any], None]) -> None:
        self._listeners.append(callback)

    # -- convenience helpers used by the engine ---------------------------
    def action_for(self, gesture_id: str) -> str:
        if gesture_id in ("none", "", None):
            return "none"
        action = self.get(f"gestures.mapping.{gesture_id}", None)
        if action not in ACTION_BY_ID:
            action = GESTURE_BY_ID.get(gesture_id, {}).get("default_action", "none")
        return action

    def is_enabled(self, gesture_id: str) -> bool:
        return bool(self.get(f"gestures.enabled.{gesture_id}", True))

