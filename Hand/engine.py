"""Real-time controller engine.

Owns the worker thread that runs: camera -> MediaPipe landmarks -> gesture
recognition + palm-centre cursor tracking -> state machine -> action queue.
The UI only reads immutable snapshots, so the Qt thread never blocks.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from camera import Camera
from gesture_actions import ActionWorker, GestureActions
from gesture_recognition import (
    CURSOR_ACTIVATION_GESTURES,
    SWIPE_GESTURES,
    GestureRecognizer,
    GestureThresholds,
    HandFeatures,
    SwipeDetector,
    ZoomTracker,
    two_hand_zoom_metric,
)
from hand_tracker import HAND_CONNECTIONS, HandTracker
from keyboard_controller import KeyboardController
from mouse_controller import MouseController
from palm_tracker import PalmCursorTracker, map_palm_to_screen
from settings import (
    ACTION_BY_ID,
    DEFAULT_MODEL_PATH,
    Settings,
    gesture_label,
)

ACCENT_BGR = (255, 140, 108)   # indigo  #6C8CFF
TEAL_BGR = (238, 211, 34)      # cyan    #22D3EE
LIGHT_BGR = (245, 240, 232)
DARK_BGR = (38, 26, 18)


# ---------------------------------------------------------------------------
# Snapshot shared with the UI
# ---------------------------------------------------------------------------

@dataclass
class EngineSnapshot:
    status: str = "stopped"               # stopped | starting | running | error
    message: str = ""
    frame_rgb: Optional[np.ndarray] = None
    frame_size: Tuple[int, int] = (0, 0)
    fps: float = 0.0
    camera_fps: float = 0.0
    hands: Tuple[dict, ...] = ()
    gesture: str = "none"
    gesture_label: str = "No gesture"
    two_hand: bool = False
    cursor_active: bool = False
    cursor_pos: Optional[Tuple[int, int]] = None
    palm_preview_px: Optional[Tuple[float, float]] = None
    palm_screen: Optional[Tuple[int, int]] = None


# ---------------------------------------------------------------------------
# Gesture hold / cooldown state machine
# ---------------------------------------------------------------------------

@dataclass
class GestureEvent:
    gesture: str
    repeat: bool = False
    timestamp: float = 0.0


class GestureStateMachine:
    """Debounces gesture poses, enforces hold time, cooldown and repeat rate."""

    def __init__(self) -> None:
        self._current = "none"
        self._pending_since = 0.0
        self._armed = False
        self._suppressed: Optional[str] = None
        self._last_fire: Dict[str, float] = {}
        self._last_repeat = 0.0

    def reset(self) -> None:
        self._current = "none"
        self._pending_since = 0.0
        self._armed = False
        self._suppressed = None
        self._last_fire.clear()
        self._last_repeat = 0.0

    def suppress(self, gesture: str) -> None:
        """Block ``gesture`` until the hand leaves that pose (used after swipes)."""
        self._suppressed = gesture
        if self._current == gesture:
            self._current = "none"
        self._armed = False

    def update(self, gesture: str, now: float, hold_s: float, cooldown_s: float,
               continuous: bool = False, repeat_s: float = 0.0) -> List[GestureEvent]:
        if gesture != self._current:
            self._current = gesture
            self._pending_since = now
            self._armed = False
            if gesture != self._suppressed:
                self._suppressed = None
        if gesture == "none" or gesture == self._suppressed:
            return []
        if not self._armed:
            if now - self._pending_since < hold_s:
                return []
            if now - self._last_fire.get(gesture, -1e9) < cooldown_s:
                return []
            self._armed = True
            self._last_fire[gesture] = now
            self._last_repeat = now
            return [GestureEvent(gesture, False, now)]
        if continuous and repeat_s > 0 and (now - self._last_repeat) >= repeat_s:
            self._last_repeat = now
            self._last_fire[gesture] = now
            return [GestureEvent(gesture, True, now)]
        return []


# ---------------------------------------------------------------------------
# Hand selection helpers
# ---------------------------------------------------------------------------

def select_cursor_hand(feats: List[HandFeatures], preference: str) -> Optional[HandFeatures]:
    """Pick the hand that drives the palm cursor."""
    if not feats:
        return None
    pref = (preference or "either").lower()
    if pref in ("right", "left"):
        matching = [f for f in feats if f.label.lower() == pref]
        if matching:
            return max(matching, key=lambda f: f.score)
        # Only the other hand is visible: let it drive so the user is never stuck.
        return max(feats, key=lambda f: f.score)
    active = [f for f in feats if f.gesture in CURSOR_ACTIVATION_GESTURES]
    if active:
        return max(active, key=lambda f: f.score)
    return max(feats, key=lambda f: f.score)


def select_primary_gesture(feats: List[HandFeatures], cursor_feat: Optional[HandFeatures]) -> str:
    """Choose the single gesture that drives the action state machine."""
    if not feats:
        return "none"
    if cursor_feat is not None and cursor_feat.gesture in CURSOR_ACTIVATION_GESTURES:
        return cursor_feat.gesture
    if cursor_feat is not None and cursor_feat.gesture != "none":
        return cursor_feat.gesture
    for f in feats:
        if f.gesture != "none":
            return f.gesture
    return "none"


# ---------------------------------------------------------------------------
# Preview annotation
# ---------------------------------------------------------------------------

def annotate_frame(frame_bgr: np.ndarray, feats: List[HandFeatures], *, cursor_label: Optional[str],
                   cursor_active: bool, show_landmarks: bool, show_palm: bool) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    for f in feats:
        pts = np.empty((21, 2), dtype=np.int32)
        pts[:, 0] = np.clip(f.landmarks[:, 0] * w, 0, w - 1).astype(np.int32)
        pts[:, 1] = np.clip(f.landmarks[:, 1] * h, 0, h - 1).astype(np.int32)
        if show_landmarks:
            for a, b in HAND_CONNECTIONS:
                cv2.line(out, (int(pts[a, 0]), int(pts[a, 1])), (int(pts[b, 0]), int(pts[b, 1])),
                         DARK_BGR, 5, cv2.LINE_AA)
            for a, b in HAND_CONNECTIONS:
                cv2.line(out, (int(pts[a, 0]), int(pts[a, 1])), (int(pts[b, 0]), int(pts[b, 1])),
                         TEAL_BGR, 2, cv2.LINE_AA)
            for i in range(21):
                cv2.circle(out, (int(pts[i, 0]), int(pts[i, 1])), 3, LIGHT_BGR, -1, cv2.LINE_AA)
        hot = cursor_label is not None and f.label == cursor_label
        if show_palm:
            cx = int(np.clip(f.palm_center[0] * w, 0, w - 1))
            cy = int(np.clip(f.palm_center[1] * h, 0, h - 1))
            ring = ACCENT_BGR if (hot and cursor_active) else (TEAL_BGR if hot else LIGHT_BGR)
            cv2.circle(out, (cx, cy), 15, DARK_BGR, -1, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 13, ring, 2, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 4, ring, -1, cv2.LINE_AA)
            cv2.line(out, (cx - 20, cy), (cx - 15, cy), ring, 2, cv2.LINE_AA)
            cv2.line(out, (cx + 15, cy), (cx + 20, cy), ring, 2, cv2.LINE_AA)
            cv2.line(out, (cx, cy - 20), (cx, cy - 15), ring, 2, cv2.LINE_AA)
            cv2.line(out, (cx, cy + 15), (cx, cy + 20), ring, 2, cv2.LINE_AA)
        # label near the top of the hand bounding box
        x0 = int(max(6, min(w - 190, int(pts[:, 0].min()))))
        y0 = int(max(22, int(pts[:, 1].min()) - 10))
        text = f"{f.label} · {gesture_label(f.gesture)}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x0 - 6, y0 - th - 7), (x0 + tw + 8, y0 + 5), DARK_BGR, -1)
        cv2.putText(out, text, (x0, y0 - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, LIGHT_BGR, 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Controller engine
# ---------------------------------------------------------------------------

class ControllerEngine:
    """Runs capture + recognition on a worker thread and exposes snapshots."""

    def __init__(self, settings: Settings, *, mouse=None, keyboard=None,
                 actions: Optional[GestureActions] = None,
                 camera_factory: Optional[Callable] = None,
                 tracker_factory: Optional[Callable] = None,
                 model_path=None) -> None:
        self.settings = settings
        self.mouse = mouse if mouse is not None else MouseController()
        self.keyboard = keyboard if keyboard is not None else KeyboardController()
        self.actions = actions if actions is not None else GestureActions(self.mouse, self.keyboard, settings)
        self.worker = ActionWorker(self.actions)
        self._camera_factory = camera_factory or (lambda cfg: Camera(**cfg))
        self._tracker_factory = tracker_factory or (lambda **kw: HandTracker(**kw))
        self._model_path = model_path if model_path is not None else DEFAULT_MODEL_PATH

        self._lock = threading.Lock()
        self._snapshot = EngineSnapshot()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._camera = None
        self._tracker = None
        self._last_zoom_emit = -1e9
        self.worker.start()

    # -- public lifecycle ------------------------------------------------------
    def start(self) -> None:
        if self.is_running():
            return
        self._stop.clear()
        self._replace_snapshot(EngineSnapshot(status="starting", message="Opening camera and loading hand model…"))
        self._thread = threading.Thread(target=self._run, name="ControllerEngine", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 4.0) -> None:
        self._stop.set()
        camera = self._camera
        if camera is not None:
            try:
                camera.interrupt()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        self._thread = None

    def shutdown(self) -> None:
        self.stop()
        self.worker.stop()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def is_active(self) -> bool:
        return self.is_running()

    def snapshot(self) -> EngineSnapshot:
        with self._lock:
            return self._snapshot

    def drain_events(self) -> list:
        return self.worker.drain()

    # -- snapshot helpers --------------------------------------------------------
    def _replace_snapshot(self, snap: EngineSnapshot) -> None:
        with self._lock:
            self._snapshot = snap

    def _set(self, **fields) -> None:
        with self._lock:
            self._snapshot = replace(self._snapshot, **fields)

    # -- action dispatch -----------------------------------------------------------
    def _action_for(self, gesture: str) -> str:
        if gesture in ("none", "", None):
            return "none"
        if not self.settings.is_enabled(gesture):
            return "none"
        action = self.settings.action_for(gesture)
        meta = ACTION_BY_ID.get(action)
        if meta is None or action == "none":
            return "none"
        return action

    def _submit_gesture(self, gesture: str, action_id: str, repeat: bool, payload=None) -> None:
        if action_id in ("none", "", None, "cursor_mode"):
            return  # cursor_mode is handled continuously by the palm tracker
        if not self.settings.is_enabled(gesture):
            return
        meta = ACTION_BY_ID.get(action_id)
        if meta is None:
            return
        self.worker.submit(gesture, gesture_label(gesture), action_id, meta["label"], payload, repeat)

    def _fire_immediate(self, gesture: str) -> None:
        action_id = self._action_for(gesture)
        if action_id in ("none", "", None, "cursor_mode"):
            return
        meta = ACTION_BY_ID[action_id]
        self.worker.submit(gesture, gesture_label(gesture), action_id, meta["label"], None, False)

    def _dispatch_zoom(self, steps: int, now: float) -> None:
        action_id = self._action_for("two_hand_pinch")
        if action_id in ("none", "", None, "cursor_mode"):
            return
        meta = ACTION_BY_ID[action_id]
        repeat_s = max(0.03, float(meta.get("repeat_ms", 70)) / 1000.0)
        if now - self._last_zoom_emit < repeat_s:
            return
        repeat = (now - self._last_zoom_emit) < 0.4  # keep the activity log readable
        self._last_zoom_emit = now
        self.worker.submit("two_hand_pinch", gesture_label("two_hand_pinch"), action_id,
                           meta["label"], {"steps": int(steps)}, repeat)

    # -- worker ---------------------------------------------------------------------
    def _cleanup(self, camera, tracker) -> None:
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
        if tracker is not None:
            try:
                tracker.close()
            except Exception:
                pass

    def _run(self) -> None:
        camera = None
        tracker = None
        error_message: Optional[str] = None
        try:
            cam_cfg = self.settings.get("camera", {}) or {}
            cam_kwargs = {
                "index": int(cam_cfg.get("index", 0)),
                "width": int(cam_cfg.get("width", 640)),
                "height": int(cam_cfg.get("height", 480)),
                "fps": int(cam_cfg.get("fps", 30)),
            }
            camera = self._camera_factory(cam_kwargs)
            self._camera = camera
            camera.start()
            rec = self.settings.get("recognition", {}) or {}
            tracker = self._tracker_factory(
                model_path=self._model_path,
                num_hands=int(rec.get("num_hands", 2)),
                min_detection=float(rec.get("min_detection_confidence", 0.6)),
                min_presence=float(rec.get("min_presence_confidence", 0.6)),
                min_tracking=float(rec.get("min_tracking_confidence", 0.6)),
            )
            self._tracker = tracker
        except Exception as exc:
            error_message = str(exc) or type(exc).__name__
            self._set(status="error", message=error_message)
            self._cleanup(camera, tracker)
            self._camera = None
            self._tracker = None
            return

        self._set(status="running", message="")
        recognizer = GestureRecognizer()
        swipe = SwipeDetector()
        zoom = ZoomTracker()
        state = GestureStateMachine()
        screen_size = self._screen_size()
        palm = PalmCursorTracker(screen_size=screen_size)
        self._last_zoom_emit = -1e9

        last_cursor_pos: Optional[Tuple[int, int]] = None
        fps = 0.0
        last_frame_t: Optional[float] = None
        last_hand_info: dict = {}

        try:
            while not self._stop.is_set():
                frame, _ts = camera.read(timeout=0.25)
                if self._stop.is_set():
                    break
                cam_error = getattr(camera, "error", None)
                if cam_error:
                    error_message = str(cam_error)
                    self._set(status="error", message=error_message)
                    break
                if frame is None:
                    continue
                now = time.monotonic()
                if last_frame_t is not None:
                    dt_f = now - last_frame_t
                    if dt_f > 1e-4:
                        inst = 1.0 / dt_f
                        fps = inst if fps <= 0 else fps * 0.88 + inst * 0.12
                last_frame_t = now

                cam_cfg = self.settings.get("camera", {}) or {}
                track = self.settings.get("tracking", {}) or {}
                gcfg = self.settings.get("gestures", {}) or {}
                acfg = self.settings.get("actions", {}) or {}

                if cam_cfg.get("mirror", True):
                    frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                aspect = (w / float(h)) if h else 1.0

                # 1) landmarks -> hand features + per-hand gesture
                observations = tracker.detect(frame, int(now * 1000.0))
                thresholds = GestureThresholds.from_mapping(gcfg.get("thresholds", {}))
                feats: List[HandFeatures] = [recognizer.analyze_hand(obs, aspect, thresholds) for obs in observations]

                cursor_feat = select_cursor_hand(feats, str(track.get("hand", "either")))
                pinching = [f for f in feats if f.gesture == "pinch"]
                two_hand_active = len(feats) >= 2 and len(pinching) >= 2

                # 2) swipe detection on open-hand sweeps
                sw_cfg = gcfg.get("swipe", {}) or {}
                open_feat = next((f for f in feats if f.gesture in SWIPE_GESTURES), None)
                swipe_gesture = None
                if open_feat is not None and not two_hand_active:
                    swipe_gesture = swipe.update(
                        open_feat.palm_center, now,
                        window_s=max(0.05, float(sw_cfg.get("window_ms", 220)) / 1000.0),
                        distance=float(sw_cfg.get("distance", 0.16)),
                        max_vertical=float(sw_cfg.get("max_vertical", 0.16)),
                        cooldown_s=float(sw_cfg.get("cooldown_ms", 700)) / 1000.0,
                    )
                else:
                    swipe.reset()

                # 3) palm-centre cursor tracking (independent of gesture actions)
                palm.configure(
                    sensitivity=float(track.get("sensitivity", 1.0)),
                    smoothing=float(track.get("smoothing", 0.55)),
                    region=track.get("region"),
                    jump_limit_px=float(track.get("jump_limit_px", 220.0)),
                    lost_timeout_s=float(track.get("lost_timeout_s", 0.4)),
                )
                cursor_enabled = bool(track.get("enabled", True)) and not two_hand_active
                cursor_active = bool(
                    cursor_enabled and cursor_feat is not None
                    and cursor_feat.gesture in CURSOR_ACTIVATION_GESTURES
                )
                if cursor_feat is not None:
                    palm_state = palm.update(
                        cursor_feat.label,
                        (float(cursor_feat.palm_center[0]), float(cursor_feat.palm_center[1])),
                        now, cursor_active,
                    )
                else:
                    palm_state = palm.update(None, None, now, False)
                if cursor_active and palm_state.position is not None:
                    self.mouse.move_to(palm_state.position[0], palm_state.position[1])
                    last_cursor_pos = (int(round(palm_state.position[0])), int(round(palm_state.position[1])))

                # 4) gesture state machine -> action queue
                hold_s = max(0.0, float(gcfg.get("hold_ms", 120))) / 1000.0
                cool_s = max(0.0, float(gcfg.get("cooldown_ms", 450))) / 1000.0
                primary = "none"
                if two_hand_active:
                    primary = "two_hand_pinch"
                    state.update("none", now, hold_s, cool_s)
                    metric = two_hand_zoom_metric(pinching[0], pinching[1], aspect)
                    steps = zoom.update(metric, step=float(acfg.get("zoom_step", 0.018)))
                    if steps:
                        self._dispatch_zoom(steps, now)
                else:
                    zoom.reset()
                    if swipe_gesture is not None and open_feat is not None:
                        primary = swipe_gesture
                        state.suppress(open_feat.gesture)
                        self._fire_immediate(swipe_gesture)
                        state.update(open_feat.gesture, now, hold_s, cool_s)  # stays blocked
                    else:
                        primary = select_primary_gesture(feats, cursor_feat)
                        action_id = self._action_for(primary)
                        meta = ACTION_BY_ID.get(action_id)
                        continuous = bool(meta and meta.get("continuous"))
                        repeat_s = (float(meta.get("repeat_ms", 0)) / 1000.0) if meta else 0.0
                        for event in state.update(primary, now, hold_s, cool_s, continuous, repeat_s):
                            self._submit_gesture(event.gesture, action_id, event.repeat, None)

                # 5) annotated preview + snapshot for the UI
                show_lm = bool(track.get("show_landmarks", True))
                show_palm = bool(track.get("show_palm_center", True))
                annotated = annotate_frame(
                    frame, feats,
                    cursor_label=cursor_feat.label if cursor_feat is not None else None,
                    cursor_active=cursor_active,
                    show_landmarks=show_lm, show_palm=show_palm,
                )
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                hands_info = tuple(
                    {
                        "label": f.label,
                        "gesture": f.gesture,
                        "gesture_label": gesture_label(f.gesture),
                        "score": f.score,
                        "palm_px": (float(f.palm_center[0] * w), float(f.palm_center[1] * h)),
                    }
                    for f in feats
                )
                palm_prev = None
                palm_screen = None
                if cursor_feat is not None and palm_state.smooth_norm is not None:
                    sx, sy = palm_state.smooth_norm
                    palm_prev = (float(sx * w), float(sy * h))
                    mapped = map_palm_to_screen(
                        (sx, sy),
                        sensitivity=float(track.get("sensitivity", 1.0)),
                        region=track.get("region"),
                        screen_size=palm.screen_size,
                    )
                    palm_screen = (int(round(mapped[0])), int(round(mapped[1])))

                last_hand_info = {
                    "frame_rgb": rgb,
                    "frame_size": (w, h),
                    "fps": fps,
                    "camera_fps": float(getattr(camera, "measured_fps", 0.0) or 0.0),
                    "hands": hands_info,
                    "gesture": primary,
                    "gesture_label": gesture_label(primary),
                    "two_hand": two_hand_active,
                    "cursor_active": cursor_active,
                    "cursor_pos": last_cursor_pos,
                    "palm_preview_px": palm_prev,
                    "palm_screen": palm_screen,
                }
                self._replace_snapshot(EngineSnapshot(status="running", message="", **last_hand_info))
        except Exception as exc:  # pragma: no cover - defensive
            error_message = f"Engine error: {exc}"
            self._set(status="error", message=error_message)
        finally:
            self._cleanup(camera, tracker)
            self._camera = None
            self._tracker = None
            if error_message is None:
                self._set(status="stopped", message="", frame_rgb=None, hands=(), gesture="none",
                          gesture_label="No gesture", cursor_active=False, two_hand=False,
                          palm_preview_px=None, palm_screen=None)
            else:
                self._set(status="error", message=error_message, frame_rgb=None, hands=(),
                          gesture="none", gesture_label="No gesture", cursor_active=False,
                          two_hand=False, palm_preview_px=None, palm_screen=None)

    def _screen_size(self) -> Tuple[int, int]:
        try:
            size = self.mouse.screen_size()
            if size and size[0] > 0 and size[1] > 0:
                return (int(size[0]), int(size[1]))
        except Exception:
            pass
        return (1920, 1080)

