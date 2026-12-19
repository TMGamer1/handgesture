"""End-to-end engine tests.

Most tests drive ControllerEngine with a scripted fake camera + fake tracker
(real-time paced) and recording mouse/keyboard backends, so palm tracking,
gesture timing and actions are verified without touching the real cursor.
A final group exercises the real webcam + MediaPipe model when available.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from synth import ASPECT, make_hand, make_landmarks

from camera import Camera, CameraError
from engine import ControllerEngine
from gesture_actions import GestureActions
from hand_tracker import HandObservation, ModelMissingError
from palm_tracker import map_palm_to_screen
from settings import Settings


def wait_until(predicate, timeout=5.0, interval=0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class ScriptedCamera:
    """Delivers frames at 60 Hz; ``script(elapsed)`` supplies the visible hands."""

    def __init__(self, script, fps: float = 60.0) -> None:
        self._script = script
        self._fps = fps
        self._frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self._frame[:, :, 2] = 40
        self._t0 = None
        self._stop = threading.Event()
        self.error = None
        self.measured_fps = fps
        self.opened = True
        self.stopped = False
        self.interrupted = False

    def start(self) -> None:
        self._t0 = time.monotonic()

    def read(self, timeout: float = 0.25):
        if self._stop.is_set() or self._t0 is None:
            return None, time.monotonic()
        time.sleep(1.0 / self._fps)
        return self._frame, time.monotonic()

    def current_hands(self):
        if self._t0 is None:
            return []
        return self._script(time.monotonic() - self._t0)

    def interrupt(self) -> None:
        self.interrupted = True
        self._stop.set()

    def stop(self) -> None:
        self.stopped = True
        self._stop.set()


class ScriptedTracker:
    def __init__(self, camera: ScriptedCamera) -> None:
        self.camera = camera
        self.closed = False

    def detect(self, frame, timestamp_ms):
        return self.camera.current_hands()

    def close(self) -> None:
        self.closed = True


class RecordingMouse:
    def __init__(self) -> None:
        self.moves = []
        self.move_times = []
        self.clicks = []
        self.click_times = []
        self.scrolls = []
        self._pos = (0, 0)

    def move_to(self, x: float, y: float) -> None:
        self._pos = (int(round(x)), int(round(y)))
        self.moves.append(self._pos)
        self.move_times.append(time.monotonic())

    def position(self):
        return self._pos

    def screen_size(self):
        return (1920, 1080)

    def left_click(self) -> None:
        self.clicks.append("left")
        self.click_times.append(time.monotonic())

    def right_click(self) -> None:
        self.clicks.append("right")
        self.click_times.append(time.monotonic())

    def double_click(self) -> None:
        self.clicks.append("double")
        self.click_times.append(time.monotonic())

    def scroll(self, clicks: int) -> None:
        self.scrolls.append(int(clicks))


class RecordingKeyboard:
    def __init__(self) -> None:
        self.calls = []

    def press(self, key: str, presses: int = 1) -> None:
        self.calls.append(("press", key))

    def hotkey(self, *keys: str) -> None:
        self.calls.append(("hotkey",) + tuple(keys))

    def key_down(self, key: str) -> None:
        self.calls.append(("down", key))

    def key_up(self, key: str) -> None:
        self.calls.append(("up", key))

    def keys_pressed(self):
        return [c[1] for c in self.calls if c[0] == "press"]

    def hotkeys(self):
        return [c[1:] for c in self.calls if c[0] == "hotkey"]


class StubImage:
    def save(self, path) -> None:
        Path(path).write_bytes(b"fake-png")


class EngineTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(os.path.join(self.tmp.name, "settings.json"))
        self.settings.set("gestures.hold_ms", 80, save=False)
        self.settings.set("gestures.cooldown_ms", 250, save=False)
        self.mouse = RecordingMouse()
        self.keyboard = RecordingKeyboard()
        self.shots = Path(self.tmp.name) / "shots"
        self.actions = GestureActions(self.mouse, self.keyboard, self.settings,
                                      grabber=StubImage, screenshot_dir=self.shots)
        self.engine = None

    def start_engine(self, script, *, tracker_error=None):
        holder = {}

        def camera_factory(cfg):
            cam = ScriptedCamera(script)
            holder["camera"] = cam
            return cam

        def tracker_factory(**kw):
            if tracker_error is not None:
                raise tracker_error
            tr = ScriptedTracker(holder["camera"])
            holder["tracker"] = tr
            return tr

        engine = ControllerEngine(self.settings, mouse=self.mouse, keyboard=self.keyboard,
                                  actions=self.actions, camera_factory=camera_factory,
                                  tracker_factory=tracker_factory)
        self.engine = engine
        self.addCleanup(engine.shutdown)
        engine.start()
        self.assertTrue(wait_until(lambda: engine.snapshot().status in ("running", "error"), 5.0),
                        "engine did not reach running/error")
        return engine, holder

    def expected_screen(self, palm_norm):
        mapped = map_palm_to_screen(
            palm_norm,
            sensitivity=float(self.settings.get("tracking.sensitivity")),
            region=self.settings.get("tracking.region"),
            screen_size=(1920, 1080),
        )
        return (int(round(mapped[0])), int(round(mapped[1])))


class PalmCursorEngineTests(EngineTestBase):
    def test_cursor_follows_palm_center_not_index_fingertip(self):
        palm = (0.42, 0.48)
        base = make_landmarks("index_point", palm_at=palm)
        mcp = base[5, :2].astype(np.float64)

        def script(t):
            obs = np.array(base, dtype=np.float32, copy=True)
            # Rigidly swing the extended index finger (joints 6,7,8 = pip/dip/tip)
            # around its knuckle (joint 5) so the fingertip sweeps left and right
            # every frame while the palm stays perfectly still and the finger
            # stays fully extended (gesture stays "index_point").
            angle = 0.55 if int(t * 60) % 2 == 0 else -0.55
            c, s = math.cos(angle), math.sin(angle)
            for j in (6, 7, 8):
                vx = (base[j, 0] - mcp[0]) * ASPECT
                vy = base[j, 1] - mcp[1]
                obs[j, 0] = mcp[0] + (c * vx - s * vy) / ASPECT
                obs[j, 1] = mcp[1] + (s * vx + c * vy)
            return [HandObservation("Right", 0.99, obs)]

        engine, holder = self.start_engine(script)
        self.assertTrue(wait_until(lambda: len(self.mouse.moves) >= 15, 2.0))
        snap = engine.snapshot()
        self.assertTrue(snap.cursor_active)
        self.assertEqual(snap.gesture, "index_point")
        self.assertEqual(len(snap.hands), 1)
        self.assertEqual(snap.hands[0]["gesture"], "index_point")
        engine.stop()

        expected = self.expected_screen(palm)
        self.assertGreaterEqual(len(self.mouse.moves), 15)
        # Palm is stationary -> every single cursor move is the palm mapping.
        self.assertEqual(set(self.mouse.moves), {expected})
        # Sanity: the fingertip-wobbled spots map well away from the palm point.
        tip_span = 0.129 * math.sin(0.55) / ASPECT  # horizontal fingertip sweep (normalized)
        self.assertGreater(tip_span, 0.03)
        left_tip = self.expected_screen((palm[0] - tip_span, palm[1]))
        right_tip = self.expected_screen((palm[0] + tip_span, palm[1]))
        self.assertGreater(abs(left_tip[0] - expected[0]), 80)
        self.assertGreater(abs(right_tip[0] - expected[0]), 80)

    def test_cursor_smooths_palm_jitter_and_stays_bounded(self):
        rng = np.random.default_rng(11)

        def script(t):
            jitter_x = float(rng.normal(0, 0.010))
            return [make_hand("index_point", palm_at=(0.5 + jitter_x, 0.5))]

        engine, _ = self.start_engine(script)
        self.assertTrue(wait_until(lambda: len(self.mouse.moves) >= 30, 3.0))
        engine.stop()
        xs = np.array([m[0] for m in self.mouse.moves])
        steps = np.abs(np.diff(xs))
        # raw palm jitter of 1% of the screen width is ~19 px per frame; the
        # smoothed cursor must move noticeably less than that on average.
        self.assertLess(float(np.mean(steps)), 14.0)
        self.assertLess(float(np.max(steps)), 60.0)


class GestureEngineTests(EngineTestBase):
    def test_fist_triggers_media_stop_once_and_never_moves_cursor(self):
        engine, _ = self.start_engine(lambda t: [make_hand("fist", palm_at=(0.5, 0.5))])
        self.assertTrue(wait_until(lambda: "stop" in self.keyboard.keys_pressed(), 2.0))
        time.sleep(0.45)  # keep holding the fist
        snap = engine.snapshot()
        engine.stop()
        self.assertEqual(self.keyboard.keys_pressed().count("stop"), 1)
        self.assertEqual(self.mouse.moves, [])
        self.assertEqual(self.mouse.clicks, [])
        self.assertEqual(snap.gesture, "fist")
        self.assertFalse(snap.cursor_active)

    def test_pinch_left_clicks_once_per_pose_and_respects_cooldown(self):
        spot = (0.55, 0.5)

        def script(t):
            if t < 0.30:
                return [make_hand("pinch", palm_at=spot)]
            if t < 0.36:
                return []                       # release the pose briefly
            if t < 0.75:
                return [make_hand("pinch", palm_at=spot)]
            return []

        engine, _ = self.start_engine(script)
        self.assertTrue(wait_until(lambda: len(self.mouse.clicks) >= 2, 2.5))
        time.sleep(0.25)  # ensure no extra clicks arrive while pose is released
        engine.stop()
        self.assertEqual(self.mouse.clicks, ["left", "left"])
        self.assertGreaterEqual(self.mouse.click_times[1] - self.mouse.click_times[0], 0.24)
        # Cursor was positioned by the palm while pinching
        expected = self.expected_screen(spot)
        self.assertTrue(self.mouse.moves)
        self.assertEqual(set(self.mouse.moves), {expected})

    def test_disabled_gesture_is_ignored_and_custom_mapping_is_used(self):
        self.settings.set("gestures.enabled.pinch", False, save=False)
        self.settings.set("gestures.mapping.open_palm", "screenshot", save=False)

        def script(t):
            if t < 0.5:
                return [make_hand("open_palm", palm_at=(0.5, 0.5))]
            return [make_hand("pinch", palm_at=(0.5, 0.5))]

        engine, _ = self.start_engine(script)
        self.assertTrue(wait_until(lambda: any(self.shots.glob("Screenshot_*.png")), 2.0))
        time.sleep(0.45)  # pinch phase: disabled -> nothing
        engine.stop()
        files = list(self.shots.glob("Screenshot_*.png"))
        self.assertEqual(len(files), 1)
        self.assertNotIn("playpause", self.keyboard.keys_pressed())
        self.assertEqual(self.mouse.clicks, [])

    def test_two_hand_pinch_zooms_and_suppresses_single_hand_clicks(self):
        def script(t):
            if t < 0.45:
                # hands move apart -> zoom in
                right_x = 0.62 + min(0.15, t * 0.5)
                return [make_hand("pinch", palm_at=(0.38, 0.5), label="Left"),
                        make_hand("pinch", palm_at=(right_x, 0.5), label="Right")]
            # hands move together -> zoom out
            right_x = 0.77 - min(0.15, (t - 0.45) * 0.5)
            return [make_hand("pinch", palm_at=(0.38, 0.5), label="Left"),
                    make_hand("pinch", palm_at=(right_x, 0.5), label="Right")]

        engine, _ = self.start_engine(script)
        self.assertTrue(wait_until(lambda: any(s > 0 for s in self.mouse.scrolls), 2.0))
        self.assertTrue(wait_until(lambda: any(s < 0 for s in self.mouse.scrolls), 2.0))
        snap = engine.snapshot()
        engine.stop()
        self.assertTrue(snap.two_hand)
        self.assertEqual(snap.gesture, "two_hand_pinch")
        self.assertEqual(self.mouse.clicks, [], "two-hand pinch must not fire single-hand left clicks")
        downs = [c for c in self.keyboard.calls if c == ("down", "ctrl")]
        ups = [c for c in self.keyboard.calls if c == ("up", "ctrl")]
        self.assertTrue(downs)
        self.assertEqual(len(downs), len(ups))
        self.assertTrue(any(s > 0 for s in self.mouse.scrolls))
        self.assertTrue(any(s < 0 for s in self.mouse.scrolls))

    def test_swipe_right_fires_next_action_and_cancels_open_palm(self):
        self.settings.set("gestures.hold_ms", 180, save=False)

        def script(t):
            if t < 0.10:
                return []
            if t < 0.30:
                x = 0.30 + (t - 0.10) * 3.0
                return [make_hand("open_palm", palm_at=(min(x, 0.86), 0.5))]
            return [make_hand("open_palm", palm_at=(0.86, 0.5))]

        engine, _ = self.start_engine(script)
        self.assertTrue(wait_until(lambda: ("alt", "right") in self.keyboard.hotkeys(), 2.0))
        time.sleep(0.55)  # open palm still held: must stay suppressed
        engine.stop()
        self.assertEqual(self.keyboard.hotkeys().count(("alt", "right")), 1)
        self.assertNotIn("playpause", self.keyboard.keys_pressed())
        self.assertEqual(self.mouse.clicks, [])


class EngineLifecycleTests(EngineTestBase):
    def test_camera_failure_reports_error_gracefully(self):
        engine = ControllerEngine(self.settings, mouse=self.mouse, keyboard=self.keyboard,
                                  actions=self.actions,
                                  camera_factory=lambda cfg: (_ for _ in ()).throw(CameraError("no camera here")),
                                  tracker_factory=lambda **kw: None)
        self.addCleanup(engine.shutdown)
        engine.start()
        self.assertTrue(wait_until(lambda: engine.snapshot().status == "error", 3.0))
        self.assertIn("no camera here", engine.snapshot().message)
        self.assertTrue(wait_until(lambda: not engine.is_running(), 2.0))

    def test_model_failure_releases_camera(self):
        engine, holder = self.start_engine(lambda t: [],
                                           tracker_error=ModelMissingError("model missing"))
        self.assertTrue(wait_until(lambda: engine.snapshot().status == "error", 2.0))
        self.assertIn("model missing", engine.snapshot().message)
        self.assertTrue(wait_until(lambda: not engine.is_running(), 2.0))
        self.assertTrue(holder["camera"].stopped, "camera must be released when the tracker fails")

    def test_start_stop_releases_resources_and_can_restart(self):
        engine, holder = self.start_engine(lambda t: [make_hand("fist", palm_at=(0.5, 0.5))])
        first_cam, first_tracker = holder["camera"], holder["tracker"]
        self.assertEqual(engine.snapshot().status, "running")
        t0 = time.monotonic()
        engine.stop()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.0, "stop() should return promptly")
        self.assertFalse(engine.is_running())
        self.assertTrue(holder["camera"].stopped)
        self.assertTrue(holder["tracker"].closed)
        self.assertEqual(engine.snapshot().status, "stopped")

        # restart creates a fresh camera/tracker pair
        engine.start()
        self.assertTrue(wait_until(lambda: engine.snapshot().status == "running", 3.0))
        self.assertIsNot(holder["camera"], first_cam)
        self.assertIsNot(holder["tracker"], first_tracker)
        engine.stop()
        self.assertEqual(engine.snapshot().status, "stopped")

    def test_events_are_drained_and_repeats_flagged(self):
        self.settings.set("gestures.hold_ms", 60, save=False)
        engine, _ = self.start_engine(lambda t: [make_hand("three_fingers", palm_at=(0.5, 0.5))])
        self.assertTrue(wait_until(lambda: any(s > 0 for s in self.mouse.scrolls), 2.0))
        time.sleep(0.35)
        events = engine.drain_events()
        engine.stop()
        self.assertTrue(events)
        self.assertEqual(events[0].action, "scroll_up")
        self.assertEqual(events[0].gesture, "three_fingers")
        self.assertFalse(events[0].repeat)
        self.assertTrue(all(e.ok for e in events))
        self.assertGreater(len(self.mouse.scrolls), 1, "scroll should repeat while held")
        self.assertFalse(engine.drain_events(), "drain empties the buffer")


class RealPipelineTests(unittest.TestCase):
    """Uses the actual webcam and MediaPipe model when present on this machine."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(os.path.join(self.tmp.name, "settings.json"))

    def test_missing_camera_raises_camera_error(self):
        cam = Camera(index=7, width=640, height=480)
        try:
            with self.assertRaises(CameraError):
                cam.start()
        finally:
            cam.stop()
        self.assertFalse(cam.opened)

    def test_real_camera_camera_class_lifecycle(self):
        import cv2
        probe = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        available = probe.isOpened()
        probe.release()
        if not available:
            self.skipTest("no webcam available on this machine")
        cam = Camera(index=0, width=640, height=480, fps=30)
        cam.start()
        try:
            frame, ts = cam.read(timeout=2.0)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape[2], 3)
            self.assertGreater(ts, 0)
            self.assertTrue(cam.opened)
        finally:
            cam.stop()
        self.assertFalse(cam.opened)
        self.assertEqual(cam.read(timeout=0.05)[0], None)

    def test_real_camera_with_engine_and_mediapipe_model(self):
        import cv2
        probe = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        available = probe.isOpened()
        probe.release()
        if not available:
            self.skipTest("no webcam available on this machine")
        mouse, keyboard = RecordingMouse(), RecordingKeyboard()
        actions = GestureActions(mouse, keyboard, self.settings)
        engine = ControllerEngine(self.settings, mouse=mouse, keyboard=keyboard, actions=actions)
        engine.start()
        try:
            self.assertTrue(wait_until(lambda: engine.snapshot().status == "running", 15.0),
                            f"engine failed: {engine.snapshot().message}")
            self.assertTrue(wait_until(lambda: engine.snapshot().frame_rgb is not None, 3.0))
            time.sleep(0.4)
            snap = engine.snapshot()
            self.assertEqual(snap.status, "running")
            self.assertEqual(snap.frame_size, (640, 480))
            self.assertEqual(snap.frame_rgb.shape, (480, 640, 3))
            self.assertGreater(snap.fps, 5.0)
            self.assertGreater(snap.camera_fps, 5.0)
        finally:
            t0 = time.monotonic()
            engine.stop()
            stop_elapsed = time.monotonic() - t0
            engine.shutdown()
        self.assertFalse(engine.is_running())
        self.assertEqual(engine.snapshot().status, "stopped")
        self.assertLess(stop_elapsed, 3.0)
        # camera was released properly -> reopening succeeds immediately
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        try:
            self.assertTrue(cap.isOpened())
        finally:
            cap.release()


if __name__ == "__main__":
    unittest.main()
