"""Unit tests for Palm Control core logic (no camera or screen needed).

Run with:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from synth import ASPECT, FINGER_POSES, make_hand, make_landmarks

from gesture_actions import ActionWorker, GestureActions
from gesture_recognition import (
    CURSOR_ACTIVATION_GESTURES, GestureRecognizer, GestureThresholds,
    SwipeDetector, ZoomTracker, two_hand_zoom_metric,
)
from palm_tracker import (
    PALM_LANDMARK_IDS, PALM_WEIGHTS, OneEuroFilter, PalmCursorTracker,
    map_palm_to_screen, palm_center, palm_radius,
)
from settings import (
    ACTION_BY_ID, DEFAULTS, GESTURES, GESTURE_BY_ID, Settings,
)


def make_settings(tmpdir: str) -> Settings:
    return Settings(os.path.join(tmpdir, "settings.json"))


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_catalogs_are_consistent(self):
        self.assertEqual(len(GESTURES), 18)
        ids = [g["id"] for g in GESTURES]
        self.assertEqual(len(ids), len(set(ids)), "gesture ids must be unique")
        expected_ids = {
            "open_palm", "fist", "index_point", "pinch", "right_click", "three_fingers",
            "four_fingers", "thumbs_up", "thumbs_down", "peace", "swipe_left",
            "swipe_right", "ok_sign", "rock_sign", "five_fingers", "two_hand_pinch",
            "thumb_left", "thumb_right",
        }
        self.assertEqual(set(ids), expected_ids)
        for gesture in GESTURES:
            self.assertIn(gesture["default_action"], ACTION_BY_ID, gesture["id"])
        self.assertEqual(set(DEFAULTS["gestures"]["enabled"]), set(ids))
        self.assertEqual(set(DEFAULTS["gestures"]["mapping"]), set(ids))
        for gid, action in DEFAULTS["gestures"]["mapping"].items():
            self.assertIn(action, ACTION_BY_ID, gid)
        # the gestures called out in the specification keep their behaviour
        expected = {
            "open_palm": "media_play_pause", "fist": "media_stop", "index_point": "cursor_mode",
            "pinch": "left_click", "right_click": "right_click", "three_fingers": "scroll_up",
            "four_fingers": "scroll_down", "thumbs_up": "volume_up", "thumbs_down": "volume_down",
            "peace": "screenshot", "swipe_left": "previous_action", "swipe_right": "next_action",
            "ok_sign": "enter", "rock_sign": "fullscreen", "five_fingers": "show_desktop",
            "two_hand_pinch": "zoom", "thumb_left": "snap_left", "thumb_right": "snap_right",
        }
        for gid, action in expected.items():
            self.assertEqual(DEFAULTS["gestures"]["mapping"][gid], action, gid)

    def test_set_get_roundtrip_persists(self):
        s = make_settings(self.tmp.name)
        s.set("camera.index", 2)
        s.set("tracking.smoothing", 0.8)
        s.set("gestures.enabled.fist", False)
        s.set("gestures.mapping.open_palm", "screenshot")
        s2 = make_settings(self.tmp.name)
        self.assertEqual(s2.get("camera.index"), 2)
        self.assertAlmostEqual(s2.get("tracking.smoothing"), 0.8)
        self.assertFalse(s2.is_enabled("fist"))
        self.assertEqual(s2.action_for("open_palm"), "screenshot")
        self.assertTrue(s2.is_enabled("open_palm"))

    def test_deep_merge_keeps_new_defaults(self):
        path = Path(self.tmp.name) / "settings.json"
        path.write_text(json.dumps({"camera": {"index": 3}, "tracking": {"region": {"left": 0.2}}}), encoding="utf-8")
        s = Settings(path)
        self.assertEqual(s.get("camera.index"), 3)
        self.assertEqual(s.get("camera.width"), 640)
        self.assertTrue(s.get("camera.mirror"))
        self.assertAlmostEqual(s.get("tracking.region.left"), 0.2)
        self.assertAlmostEqual(s.get("tracking.region.right"), 0.12)  # default kept
        self.assertTrue(s.is_enabled("pinch"))

    def test_corrupt_file_falls_back_to_defaults(self):
        path = Path(self.tmp.name) / "settings.json"
        path.write_text("{not valid json", encoding="utf-8")
        s = Settings(path)
        self.assertEqual(s.get("camera.index"), 0)
        self.assertAlmostEqual(s.get("tracking.sensitivity"), 1.0)

    def test_reset_restores_defaults(self):
        s = make_settings(self.tmp.name)
        s.set("camera.index", 4)
        s.set("gestures.mapping.pinch", "none")
        seen = []
        s.add_listener(lambda path, value: seen.append(path))
        s.reset()
        self.assertEqual(s.get("camera.index"), 0)
        self.assertEqual(s.action_for("pinch"), "left_click")
        self.assertIn("*", seen)

    def test_unknown_action_falls_back_to_default(self):
        s = make_settings(self.tmp.name)
        s.set("gestures.mapping.pinch", "definitely_not_an_action")
        self.assertEqual(s.action_for("pinch"), "left_click")
        self.assertEqual(s.action_for("none"), "none")


class PalmCenterTests(unittest.TestCase):
    def test_weighted_centroid_formula(self):
        lm = np.zeros((21, 2))
        for i in range(21):
            lm[i] = (i * 0.01, i * 0.02)
        expected = sum(lm[i] * w for i, w in zip(PALM_LANDMARK_IDS, PALM_WEIGHTS)) / sum(PALM_WEIGHTS)
        np.testing.assert_allclose(palm_center(lm), expected, atol=1e-12)

    def test_center_ignores_finger_pose(self):
        # Every pose has exactly the same palm at (0.42, 0.58) even though the
        # fingers point in totally different directions.
        centers = []
        for pose in FINGER_POSES:
            lm = make_landmarks(pose, palm_at=(0.42, 0.58))
            centers.append(palm_center(lm))
        centers = np.array(centers)
        np.testing.assert_allclose(centers, np.tile([0.42, 0.58], (len(centers), 1)), atol=1e-6)
        self.assertLess(float(np.ptp(centers[:, 0])), 1e-9)
        self.assertLess(float(np.ptp(centers[:, 1])), 1e-9)

    def test_center_is_not_the_index_tip(self):
        lm = make_landmarks("index_point", palm_at=(0.5, 0.5))
        c = palm_center(lm)
        tip = lm[8, :2]
        self.assertGreater(float(np.linalg.norm(c - tip)), 0.15)
        self.assertAlmostEqual(float(c[0]), 0.5, places=6)

    def test_moving_index_tip_does_not_move_center(self):
        lm = make_landmarks("index_point", palm_at=(0.5, 0.5)).astype(np.float64)
        before = palm_center(lm)
        lm2 = lm.copy()
        lm2[[6, 7, 8], 0] += 0.12   # swing the index finger sideways
        lm2[[6, 7, 8], 1] -= 0.05
        np.testing.assert_allclose(palm_center(lm2), before, atol=1e-12)

    def test_palm_radius_scales_with_hand_size(self):
        small = make_landmarks("open_palm", palm_at=(0.5, 0.55), scale=0.20)
        big = make_landmarks("open_palm", palm_at=(0.5, 0.55), scale=0.40)
        r_small, r_big = palm_radius(small), palm_radius(big)
        self.assertGreater(r_small, 0.0)
        self.assertAlmostEqual(r_big / r_small, 2.0, places=2)

    def test_left_and_right_hands_use_same_math(self):
        left = make_hand("open_palm", palm_at=(0.35, 0.5), label="Left")
        right = make_hand("open_palm", palm_at=(0.65, 0.5), label="Right")
        np.testing.assert_allclose(palm_center(left.landmarks), [0.35, 0.5], atol=1e-6)
        np.testing.assert_allclose(palm_center(right.landmarks), [0.65, 0.5], atol=1e-6)


class OneEuroTests(unittest.TestCase):
    def test_first_sample_passthrough_and_constant_signal(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.5)
        self.assertAlmostEqual(float(f.filter([0.3], 0.0)[0]), 0.3, places=12)
        for i in range(1, 30):
            out = float(f.filter([0.3], i / 60.0)[0])
        self.assertAlmostEqual(out, 0.3, places=6)

    def test_reduces_jitter_while_stationary(self):
        rng = np.random.default_rng(7)
        noisy = 0.5 + rng.normal(0, 0.02, size=240)
        f = OneEuroFilter(min_cutoff=0.6, beta=0.4)
        out = np.array([float(f.filter([x], i / 60.0)[0]) for i, x in enumerate(noisy)])
        self.assertLess(np.std(out[30:]), np.std(noisy[30:]) * 0.45)

    def test_tracks_fast_movement(self):
        f = OneEuroFilter(min_cutoff=0.6, beta=0.9)
        f.filter([0.0], 0.0)
        out = 0.0
        for i in range(1, 15):
            out = float(f.filter([1.0], i / 60.0)[0])
        self.assertGreater(out, 0.85)

    def test_reset_clears_history(self):
        f = OneEuroFilter()
        f.filter([0.0], 0.0)
        f.filter([0.0], 0.1)
        f.reset()
        self.assertAlmostEqual(float(f.filter([0.9], 0.2)[0]), 0.9, places=12)


class MappingTests(unittest.TestCase):
    SCREEN = (1920, 1080)
    REGION = {"left": 0.1, "right": 0.1, "top": 0.2, "bottom": 0.2}

    def test_center_maps_to_screen_center(self):
        x, y = map_palm_to_screen((0.5, 0.5), sensitivity=1.0, region=self.REGION, screen_size=self.SCREEN)
        self.assertAlmostEqual(x, 1919 / 2, places=6)
        self.assertAlmostEqual(y, 1079 / 2, places=6)

    def test_active_region_edges_map_to_screen_edges(self):
        x0, y0 = map_palm_to_screen((0.1, 0.2), region=self.REGION, screen_size=self.SCREEN)
        x1, y1 = map_palm_to_screen((0.9, 0.8), region=self.REGION, screen_size=self.SCREEN)
        self.assertAlmostEqual(x0, 0.0, places=6)
        self.assertAlmostEqual(y0, 0.0, places=6)
        self.assertAlmostEqual(x1, 1919.0, places=6)
        self.assertAlmostEqual(y1, 1079.0, places=6)

    def test_points_outside_region_are_clamped(self):
        x, y = map_palm_to_screen((0.0, 1.0), region=self.REGION, screen_size=self.SCREEN)
        self.assertEqual((x, y), (0.0, 1079.0))

    def test_sensitivity_scales_travel_around_center(self):
        base = map_palm_to_screen((0.6, 0.5), sensitivity=1.0, region=self.REGION, screen_size=self.SCREEN)[0]
        boosted = map_palm_to_screen((0.6, 0.5), sensitivity=1.5, region=self.REGION, screen_size=self.SCREEN)[0]
        self.assertAlmostEqual((base - 959.5) * 1.5, boosted - 959.5, places=5)
        self.assertGreater(boosted, base)

    def test_full_frame_sensitivity_one(self):
        x, y = map_palm_to_screen((1.0, 1.0), sensitivity=1.0, region={"left": 0, "right": 0, "top": 0, "bottom": 0},
                                  screen_size=self.SCREEN)
        self.assertEqual((x, y), (1919.0, 1079.0))


class PalmCursorTrackerTests(unittest.TestCase):
    SCREEN = (1920, 1080)

    def make_tracker(self, **kw):
        tracker = PalmCursorTracker(self.SCREEN)
        tracker.configure(region={"left": 0.1, "right": 0.1, "top": 0.1, "bottom": 0.1},
                          sensitivity=1.0, smoothing=0.55, jump_limit_px=200.0,
                          lost_timeout_s=0.4)
        tracker.configure(**kw)
        return tracker

    def test_inactive_returns_no_position(self):
        tr = self.make_tracker()
        state = tr.update("Right", (0.5, 0.5), 0.0, active=False)
        self.assertFalse(state.active)
        self.assertIsNone(state.position)
        self.assertIsNotNone(state.smooth_norm)

    def test_no_hand_returns_empty_state(self):
        tr = self.make_tracker()
        state = tr.update(None, None, 0.0, active=False)
        self.assertFalse(state.active)
        self.assertIsNone(state.position)
        self.assertIsNone(state.smooth_norm)

    def test_active_maps_palm_center_to_screen(self):
        tr = self.make_tracker()
        state = tr.update("Right", (0.5, 0.5), 0.0, active=True)
        self.assertTrue(state.active)
        ex, ey = map_palm_to_screen((0.5, 0.5), sensitivity=1.0,
                                    region={"left": 0.1, "right": 0.1, "top": 0.1, "bottom": 0.1},
                                    screen_size=self.SCREEN)
        self.assertAlmostEqual(state.position[0], ex, places=4)
        self.assertAlmostEqual(state.position[1], ey, places=4)

    def test_jump_limiter_bounds_single_frame_step(self):
        tr = self.make_tracker(jump_limit_px=180.0)
        a = tr.update("Right", (0.30, 0.5), 0.0, active=True)
        b = tr.update("Right", (0.95, 0.5), 1 / 30.0, active=True)
        step = math.hypot(b.position[0] - a.position[0], b.position[1] - a.position[1])
        self.assertLessEqual(step, 180.0 + 1e-6)
        self.assertGreater(step, 100.0)
        # following frames keep closing the gap without teleporting
        prev = b.position
        for i in range(2, 8):
            nxt = tr.update("Right", (0.95, 0.5), i / 30.0, active=True)
            step = math.hypot(nxt.position[0] - prev[0], nxt.position[1] - prev[1])
            self.assertLessEqual(step, 180.0 + 1e-6)
            prev = nxt.position

    def test_small_moves_pass_without_clamp_and_smoothing_reduces_jitter(self):
        rng = np.random.default_rng(3)
        raw = [(0.5 + rng.normal(0, 0.012), 0.5 + rng.normal(0, 0.012)) for _ in range(180)]
        tr = self.make_tracker(smoothing=0.7, jump_limit_px=400.0)
        xs = []
        for i, p in enumerate(raw):
            state = tr.update("Right", p, i / 60.0, active=True)
            xs.append(state.position[0])
        mapped_raw = [map_palm_to_screen(p, sensitivity=1.0,
                                         region={"left": 0.1, "right": 0.1, "top": 0.1, "bottom": 0.1},
                                         screen_size=self.SCREEN)[0] for p in raw]
        self.assertLess(np.std(np.diff(xs[30:])), np.std(np.diff(mapped_raw[30:])) * 0.5)

    def test_reactivation_after_release_is_fresh(self):
        tr = self.make_tracker()
        a = tr.update("Right", (0.30, 0.5), 0.0, active=True)
        tr.update("Right", (0.30, 0.5), 1 / 30.0, active=False)  # gesture released
        b = tr.update("Right", (0.80, 0.5), 2 / 30.0, active=True)  # re-activated elsewhere
        expected = map_palm_to_screen((0.80, 0.5), sensitivity=1.0,
                                      region={"left": 0.1, "right": 0.1, "top": 0.1, "bottom": 0.1},
                                      screen_size=self.SCREEN)
        self.assertAlmostEqual(b.position[0], expected[0], places=4)
        self.assertNotAlmostEqual(a.position[0], b.position[0], places=1)

    def test_left_and_right_hand_filters_are_independent(self):
        tr = self.make_tracker()
        r = tr.update("Right", (0.3, 0.4), 0.0, active=True)
        self.assertTrue(r.active)
        # switch controlling hand mid-gesture -> fresh acquisition, not blended
        l = tr.update("Left", (0.7, 0.6), 1 / 30.0, active=True)
        expected = map_palm_to_screen((0.7, 0.6), sensitivity=1.0,
                                      region={"left": 0.1, "right": 0.1, "top": 0.1, "bottom": 0.1},
                                      screen_size=self.SCREEN)
        self.assertAlmostEqual(l.position[0], expected[0], places=4)
        self.assertAlmostEqual(l.position[1], expected[1], places=4)

    def test_smoothing_change_applies_live(self):
        tr = self.make_tracker(smoothing=0.5)
        tr.update("Right", (0.5, 0.5), 0.0, active=True)
        tr.configure(smoothing=0.9)
        state = tr.update("Right", (0.55, 0.5), 1 / 30.0, active=True)
        # heavy smoothing -> barely moved after one frame
        self.assertLess(abs(state.smooth_norm[0] - 0.5), 0.02)


class GestureRecognitionTests(unittest.TestCase):
    EXPECTED = {
        "open_palm": "open_palm", "five_fingers": "five_fingers", "fist": "fist",
        "index_point": "index_point", "pinch": "pinch", "ok_sign": "ok_sign",
        "right_click": "right_click", "peace": "peace", "three_fingers": "three_fingers",
        "four_fingers": "four_fingers", "thumbs_up": "thumbs_up", "thumbs_down": "thumbs_down",
        "thumb_left": "thumb_left", "thumb_right": "thumb_right", "rock_sign": "rock_sign",
        "rock_sign_thumb": "rock_sign",
    }

    def setUp(self):
        self.recognizer = GestureRecognizer()
        self.th = GestureThresholds()

    def features(self, pose, **kw):
        return self.recognizer.analyze_hand(make_hand(pose, **kw), ASPECT, self.th)

    def test_every_pose_maps_to_expected_gesture(self):
        for pose, expected in self.EXPECTED.items():
            with self.subTest(pose=pose):
                f = self.features(pose)
                self.assertEqual(f.gesture, expected)
                self.assertIn(f.gesture, GESTURE_BY_ID)

    def test_all_classifier_outputs_exist_in_catalog(self):
        for pose in FINGER_POSES:
            g = self.features(pose).gesture
            self.assertTrue(g == "none" or g in GESTURE_BY_ID, g)

    def test_scale_and_position_invariance(self):
        for pose in ("open_palm", "pinch", "peace", "right_click", "ok_sign", "thumbs_up", "fist"):
            for scale in (0.20, 0.30, 0.42):
                for palm_at in ((0.3, 0.35), (0.65, 0.62)):
                    f = self.features(pose, scale=scale, palm_at=palm_at)
                    self.assertEqual(f.gesture, self.EXPECTED[pose], (pose, scale, palm_at))

    def test_left_hand_label_does_not_change_gesture(self):
        f = self.features("peace", label="Left")
        self.assertEqual(f.gesture, "peace")
        self.assertEqual(f.label, "Left")

    def test_spread_thresholds_are_configurable(self):
        # Raised threshold turns a 28 degree V into "two fingers together" (right click)
        strict = GestureThresholds(peace_spread_deg=35.0)
        f = self.recognizer.analyze_hand(make_hand("peace"), ASPECT, strict)
        self.assertEqual(f.gesture, "right_click")
        # Lowered threshold turns the together pose into a peace sign
        loose = GestureThresholds(peace_spread_deg=1.0)
        f = self.recognizer.analyze_hand(make_hand("right_click"), ASPECT, loose)
        self.assertEqual(f.gesture, "peace")
        # Open palm (index-pinky ~6 deg) becomes five fingers when threshold is low
        loose_five = GestureThresholds(five_spread_deg=3.0)
        f = self.recognizer.analyze_hand(make_hand("open_palm"), ASPECT, loose_five)
        self.assertEqual(f.gesture, "five_fingers")

    def test_thresholds_from_settings_mapping(self):
        th = GestureThresholds.from_mapping({"peace_spread_deg": 20, "five_spread_deg": "bad", "pinch_ratio": 0.4})
        self.assertEqual(th.peace_spread_deg, 20.0)
        self.assertEqual(th.five_spread_deg, GestureThresholds().five_spread_deg)
        self.assertEqual(th.pinch_ratio, 0.4)

    def test_cursor_activation_set(self):
        self.assertEqual(set(CURSOR_ACTIVATION_GESTURES), {"index_point", "pinch", "right_click"})
        # cursor-activation gestures must not include open palm / fist
        self.assertNotIn("open_palm", CURSOR_ACTIVATION_GESTURES)

    def test_two_hand_zoom_metric(self):
        a = self.features("pinch", palm_at=(0.35, 0.5), label="Left")
        b = self.features("pinch", palm_at=(0.65, 0.5), label="Right")
        d = two_hand_zoom_metric(a, b, ASPECT)
        self.assertGreater(d, 0.2)
        c = self.features("pinch", palm_at=(0.55, 0.5), label="Right")
        self.assertLess(two_hand_zoom_metric(a, c, ASPECT), d)


class SwipeZoomTests(unittest.TestCase):
    def test_swipe_right_detected_once_with_cooldown(self):
        det = SwipeDetector()
        fired = []
        t = 0.0
        for i in range(12):
            x = 0.25 + i * 0.045
            g = det.update((x, 0.5), t, window_s=0.22, distance=0.16, max_vertical=0.16, cooldown_s=0.7)
            fired.append(g)
            t += 0.033
        self.assertEqual(fired.count("swipe_right"), 1)
        self.assertEqual(fired.count("swipe_left"), 0)
        # keep moving right immediately: cooldown prevents another fire
        for i in range(6):
            g = det.update((0.8 + i * 0.03, 0.5), t, window_s=0.22, distance=0.16, max_vertical=0.16, cooldown_s=0.7)
            self.assertIsNone(g)
            t += 0.033

    def test_swipe_left_detected(self):
        det = SwipeDetector()
        fired = []
        t = 0.0
        for i in range(12):
            x = 0.8 - i * 0.045
            fired.append(det.update((x, 0.5), t, window_s=0.22, distance=0.16, max_vertical=0.16, cooldown_s=0.7))
            t += 0.033
        self.assertEqual(fired.count("swipe_left"), 1)

    def test_slow_drift_and_vertical_motion_do_not_swipe(self):
        det = SwipeDetector()
        t = 0.0
        for i in range(30):  # 0.1 units over ~1 second: too slow
            self.assertIsNone(det.update((0.3 + i * 0.0035, 0.5), t, window_s=0.22, distance=0.16,
                                         max_vertical=0.16, cooldown_s=0.7))
            t += 0.033
        det.reset()
        t = 0.0
        for i in range(12):  # mostly vertical movement
            self.assertIsNone(det.update((0.25 + i * 0.02, 0.2 + i * 0.05), t, window_s=0.22,
                                         distance=0.16, max_vertical=0.16, cooldown_s=0.7))
            t += 0.033

    def test_zoom_tracker_directions(self):
        z = ZoomTracker()
        self.assertEqual(z.update(0.30, step=0.018), 0)
        pos = sum(z.update(0.30 + i * 0.01, step=0.018) for i in range(1, 15))
        self.assertGreater(pos, 0)
        z.reset()
        self.assertEqual(z.update(0.60, step=0.018), 0)
        neg = sum(z.update(0.60 - i * 0.01, step=0.018) for i in range(1, 15))
        self.assertLess(neg, 0)

    def test_zoom_tracker_ignores_small_jitter(self):
        z = ZoomTracker()
        z.update(0.40, step=0.018)
        total = 0
        for i in range(60):
            total += z.update(0.40 + (0.002 if i % 2 else -0.002), step=0.018)
        self.assertEqual(total, 0)


class GestureStateMachineTests(unittest.TestCase):
    def setUp(self):
        from engine import GestureStateMachine
        self.sm = GestureStateMachine()

    def test_hold_duration_required(self):
        events = self.sm.update("pinch", 0.0, hold_s=0.12, cooldown_s=0.45)
        self.assertEqual(events, [])
        self.assertEqual(self.sm.update("pinch", 0.10, 0.12, 0.45), [])
        events = self.sm.update("pinch", 0.13, 0.12, 0.45)
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0].repeat)

    def test_one_shot_does_not_repeat_while_held(self):
        self.sm.update("pinch", 0.0, 0.12, 0.45)
        self.assertEqual(len(self.sm.update("pinch", 0.13, 0.12, 0.45)), 1)
        for i in range(100):
            self.assertEqual(self.sm.update("pinch", 0.14 + i * 0.03, 0.12, 0.45, continuous=False), [])

    def test_release_and_rehold_respects_cooldown(self):
        self.sm.update("pinch", 0.0, 0.12, 0.45)
        self.assertEqual(len(self.sm.update("pinch", 0.13, 0.12, 0.45)), 1)
        self.assertEqual(self.sm.update("none", 0.15, 0.12, 0.45), [])   # release
        self.assertEqual(self.sm.update("pinch", 0.18, 0.12, 0.45), [])  # re-pose too early
        self.assertEqual(self.sm.update("pinch", 0.31, 0.12, 0.45), [])  # held but cooling down
        events = self.sm.update("pinch", 0.60, 0.12, 0.45)               # cooldown elapsed
        self.assertEqual(len(events), 1)

    def test_release_and_rehold_after_cooldown_fires_again(self):
        self.sm.update("pinch", 0.0, 0.12, 0.45)
        self.assertEqual(len(self.sm.update("pinch", 0.13, 0.12, 0.45)), 1)
        self.sm.update("none", 0.20, 0.12, 0.45)
        self.sm.update("pinch", 0.70, 0.12, 0.45)
        events = self.sm.update("pinch", 0.83, 0.12, 0.45)
        self.assertEqual(len(events), 1)

    def test_continuous_action_repeats_while_held(self):
        self.sm.update("three_fingers", 0.0, 0.12, 0.45, continuous=True, repeat_s=0.11)
        first = self.sm.update("three_fingers", 0.13, 0.12, 0.45, True, 0.11)
        self.assertEqual(len(first), 1)
        self.assertFalse(first[0].repeat)
        repeats = []
        for i in range(1, 8):
            repeats += self.sm.update("three_fingers", 0.13 + i * 0.05, 0.12, 0.45, True, 0.11)
        self.assertGreaterEqual(len(repeats), 2)
        self.assertTrue(all(e.repeat for e in repeats))

    def test_changing_gesture_resets_pending_timer(self):
        self.sm.update("pinch", 0.0, 0.12, 0.45)
        self.sm.update("fist", 0.10, 0.12, 0.45)
        self.assertEqual(self.sm.update("pinch", 0.15, 0.12, 0.45), [])
        self.assertEqual(len(self.sm.update("pinch", 0.28, 0.12, 0.45)), 1)

    def test_suppressed_gesture_stays_blocked_until_pose_changes(self):
        self.sm.update("open_palm", 0.0, 0.12, 0.45)
        self.sm.suppress("open_palm")
        for i in range(40):
            self.assertEqual(self.sm.update("open_palm", 0.05 + i * 0.05, 0.12, 0.45), [])
        # lowering the hand releases the suppression
        self.sm.update("none", 2.2, 0.12, 0.45)
        self.sm.update("open_palm", 2.3, 0.12, 0.45)
        events = self.sm.update("open_palm", 2.45, 0.12, 0.45)
        self.assertEqual(len(events), 1)


class FakeMouse:
    """Controller-shaped mouse double (mirrors MouseController's public API)."""

    def __init__(self, fail_scroll: bool = False):
        self.calls = []
        self.fail_scroll = fail_scroll

    def left_click(self):
        self.calls.append(("click", "left"))

    def right_click(self):
        self.calls.append(("click", "right"))

    def double_click(self):
        self.calls.append(("double_click",))

    def scroll(self, clicks):
        if self.fail_scroll:
            raise RuntimeError("boom")
        self.calls.append(("scroll", int(clicks)))


class FakeKeyboard:
    """Controller-shaped keyboard double (mirrors KeyboardController's API)."""

    def __init__(self):
        self.calls = []

    def press(self, key, presses=1):
        self.calls.append(("press", key, presses))

    def hotkey(self, *keys):
        self.calls.append(("hotkey",) + tuple(keys))

    def key_down(self, key):
        self.calls.append(("key_down", key))

    def key_up(self, key):
        self.calls.append(("key_up", key))


class FakeImage:
    def __init__(self, marker):
        self.marker = marker
        self.saved_to = None

    def save(self, path):
        self.saved_to = path
        Path(path).write_bytes(b"fake-png")


class ActionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = make_settings(self.tmp.name)
        self.mouse = FakeMouse()
        self.keyboard = FakeKeyboard()
        self.shots = Path(self.tmp.name) / "shots"
        self.actions = GestureActions(self.mouse, self.keyboard, self.settings,
                                      grabber=lambda: FakeImage("screen"),
                                      screenshot_dir=self.shots)

    def run_action(self, action, payload=None):
        ok, detail = self.actions.execute(action, payload)
        self.assertTrue(ok, detail)
        return detail

    def test_mouse_actions(self):
        self.run_action("left_click")
        self.run_action("right_click")
        self.run_action("double_click")
        self.assertEqual(self.mouse.calls, [("click", "left"), ("click", "right"), ("double_click",)])

    def test_scroll_actions_use_configured_amount(self):
        self.settings.set("actions.scroll_clicks", 4)
        self.run_action("scroll_up")
        self.run_action("scroll_down")
        self.assertEqual(self.mouse.calls, [("scroll", 4), ("scroll", -4)])

    def test_zoom_holds_ctrl_around_scroll(self):
        self.run_action("zoom", {"steps": 2})
        self.run_action("zoom", {"steps": -1})
        self.assertEqual(self.mouse.calls, [("scroll", 2), ("scroll", -1)])
        self.assertEqual(self.keyboard.calls, [("key_down", "ctrl"), ("key_up", "ctrl"),
                                               ("key_down", "ctrl"), ("key_up", "ctrl")])
        # ctrl is released even if scrolling raises
        actions = GestureActions(FakeMouse(fail_scroll=True), self.keyboard, self.settings)
        ok, detail = actions.execute("zoom", {"steps": 1})
        self.assertFalse(ok)
        self.assertIn("boom", detail)
        self.assertEqual(self.keyboard.calls[-1], ("key_up", "ctrl"))

    def test_media_and_volume_keys(self):
        for action, key in [("volume_up", "volumeup"), ("volume_down", "volumedown"), ("mute", "volumemute"),
                            ("media_play_pause", "playpause"), ("media_stop", "stop"),
                            ("media_next", "nexttrack"), ("media_prev", "prevtrack"), ("enter", "enter"),
                            ("fullscreen", "f11")]:
            self.run_action(action)
            self.assertEqual(self.keyboard.calls[-1], ("press", key, 1), action)

    def test_window_and_navigation_hotkeys(self):
        for action, keys in [("show_desktop", ("win", "d")), ("snap_left", ("win", "left")),
                             ("snap_right", ("win", "right")), ("previous_action", ("alt", "left")),
                             ("next_action", ("alt", "right"))]:
            self.run_action(action)
            self.assertEqual(self.keyboard.calls[-1], ("hotkey",) + keys, action)

    def test_screenshot_saves_file_in_configured_directory(self):
        detail = self.run_action("screenshot")
        files = list(self.shots.glob("Screenshot_*.png"))
        self.assertEqual(len(files), 1)
        self.assertIn(files[0].name, detail)
        # second screenshot in the same second gets a unique name
        self.run_action("screenshot")
        self.assertEqual(len(list(self.shots.glob("Screenshot_*.png"))), 2)

    def test_cursor_mode_and_none_are_harmless(self):
        self.assertEqual(self.run_action("cursor_mode"), "Palm cursor active")
        self.run_action("none")
        self.assertEqual(self.mouse.calls, [])
        self.assertEqual(self.keyboard.calls, [])

    def test_unknown_action_returns_error_tuple(self):
        ok, detail = self.actions.execute("does_not_exist")
        self.assertFalse(ok)
        self.assertIn("Unknown action", detail)

    def test_action_worker_executes_and_reports(self):
        worker = ActionWorker(GestureActions(self.mouse, self.keyboard, self.settings,
                                             screenshot_dir=self.shots))
        worker.start()
        try:
            worker.submit("pinch", "Thumb + Index Pinch", "left_click", "Left click")
            worker.submit("bad", "Bad", "does_not_exist", "Bad action")
            deadline = time.time() + 3
            events = []
            while time.time() < deadline and len(events) < 2:
                events += worker.drain()
                time.sleep(0.01)
            self.assertEqual(len(events), 2)
            self.assertTrue(events[0].ok)
            self.assertEqual(events[0].gesture, "pinch")
            self.assertEqual(events[0].action_label, "Left click")
            self.assertFalse(events[1].ok)
            self.assertEqual(self.mouse.calls, [("click", "left")])
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()
