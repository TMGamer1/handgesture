"""Executes mapped gesture actions and dispatches them off the capture thread."""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Optional

from settings import Settings, action_label


class GestureActions:
    """Translates action ids into real OS input / screenshots."""

    def __init__(self, mouse, keyboard, settings: Settings,
                 grabber=None, screenshot_dir: Optional[Path] = None) -> None:
        self.mouse = mouse
        self.keyboard = keyboard
        self.settings = settings
        self._grabber = grabber  # callable -> PIL image; injectable for tests
        self._screenshot_dir_override = Path(screenshot_dir) if screenshot_dir else None

    # -- screenshots ---------------------------------------------------------
    def screenshot_dir(self) -> Path:
        if self._screenshot_dir_override is not None:
            folder = self._screenshot_dir_override
        else:
            custom = (self.settings.get("actions.screenshot_dir", "") or "").strip()
            folder = Path(custom).expanduser() if custom else Path.home() / "Pictures" / "PalmControl"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _take_screenshot(self) -> str:
        if self._grabber is not None:
            image = self._grabber()
        else:
            from PIL import ImageGrab

            image = ImageGrab.grab()
        folder = self.screenshot_dir()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        target = folder / f"Screenshot_{stamp}.png"
        counter = 1
        while target.exists():
            target = folder / f"Screenshot_{stamp}_{counter}.png"
            counter += 1
        image.save(target)
        return f"Saved {target.name}"

    # -- execution -----------------------------------------------------------
    def execute(self, action_id: str, payload: Optional[dict] = None) -> tuple:
        """Run one action. Returns ``(ok, detail)`` and never raises."""
        payload = payload or {}
        try:
            return True, self._run(action_id, payload)
        except Exception as exc:  # reported to the UI instead of crashing
            return False, f"{type(exc).__name__}: {exc}"

    def _run(self, action_id: str, payload: dict) -> str:
        scroll_clicks = max(1, int(self.settings.get("actions.scroll_clicks", 3) or 3))

        if action_id == "cursor_mode":
            return "Palm cursor active"
        if action_id == "left_click":
            self.mouse.left_click()
            return "Left click"
        if action_id == "right_click":
            self.mouse.right_click()
            return "Right click"
        if action_id == "double_click":
            self.mouse.double_click()
            return "Double click"
        if action_id == "scroll_up":
            self.mouse.scroll(scroll_clicks)
            return f"Scroll up ×{scroll_clicks}"
        if action_id == "scroll_down":
            self.mouse.scroll(-scroll_clicks)
            return f"Scroll down ×{scroll_clicks}"
        if action_id == "zoom":
            steps = int(payload.get("steps", 0))
            if steps == 0:
                return "Zoom unchanged"
            self.keyboard.key_down("ctrl")
            try:
                self.mouse.scroll(steps)
            finally:
                self.keyboard.key_up("ctrl")
            return f"Zoom {'in' if steps > 0 else 'out'} ×{abs(steps)}"
        if action_id == "volume_up":
            self.keyboard.press("volumeup")
            return "Volume up"
        if action_id == "volume_down":
            self.keyboard.press("volumedown")
            return "Volume down"
        if action_id == "mute":
            self.keyboard.press("volumemute")
            return "Mute toggled"
        if action_id == "media_play_pause":
            self.keyboard.press("playpause")
            return "Play / pause"
        if action_id == "media_stop":
            self.keyboard.press("stop")
            return "Stop / pause"
        if action_id == "media_next":
            self.keyboard.press("nexttrack")
            return "Next track"
        if action_id == "media_prev":
            self.keyboard.press("prevtrack")
            return "Previous track"
        if action_id == "enter":
            self.keyboard.press("enter")
            return "Enter"
        if action_id == "fullscreen":
            self.keyboard.press("f11")
            return "Full screen (F11)"
        if action_id == "show_desktop":
            self.keyboard.hotkey("win", "d")
            return "Show desktop"
        if action_id == "snap_left":
            self.keyboard.hotkey("win", "left")
            return "Snap window left"
        if action_id == "snap_right":
            self.keyboard.hotkey("win", "right")
            return "Snap window right"
        if action_id == "previous_action":
            self.keyboard.hotkey("alt", "left")
            return "Previous action"
        if action_id == "next_action":
            self.keyboard.hotkey("alt", "right")
            return "Next action"
        if action_id == "screenshot":
            return self._take_screenshot()
        if action_id == "none":
            return "No action mapped"
        raise ValueError(f"Unknown action: {action_id}")


@dataclass
class ActionEvent:
    """One executed (or failed) action, consumed by the UI activity feed."""

    ts: float
    gesture: str
    gesture_label: str
    action: str
    action_label: str
    ok: bool
    detail: str
    repeat: bool = False


class ActionWorker(threading.Thread):
    """Single background thread that executes queued actions in order.

    Keeping OS input off the capture thread guarantees a slow click or
    screenshot never stalls landmark detection or the UI.
    """

    def __init__(self, actions: GestureActions) -> None:
        super().__init__(name="ActionWorker", daemon=True)
        self._actions = actions
        self._queue: "queue.Queue" = queue.Queue()
        self._events: Deque[ActionEvent] = deque(maxlen=500)
        self._events_lock = threading.Lock()
        self._stop_event = threading.Event()

    def submit(self, gesture: str, gesture_label_text: str, action: str,
               action_label_text: Optional[str] = None, payload: Optional[dict] = None,
               repeat: bool = False) -> None:
        if self._stop_event.is_set():
            return
        self._queue.put((
            time.time(), gesture, gesture_label_text, action,
            action_label_text or action_label(action), dict(payload or {}), bool(repeat),
        ))

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            ts, gesture, g_label, action, a_label, payload, repeat = item
            ok, detail = self._actions.execute(action, payload)
            event = ActionEvent(ts, gesture, g_label, action, a_label, ok, detail, repeat)
            with self._events_lock:
                self._events.append(event)

    def drain(self) -> List[ActionEvent]:
        with self._events_lock:
            items = list(self._events)
            self._events.clear()
        return items

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self.is_alive() and self is not threading.current_thread():
            self.join(timeout=1.0)
