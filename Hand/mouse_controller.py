"""Mouse control wrapper around PyAutoGUI (Windows input backend)."""
from __future__ import annotations

from typing import Tuple


class MouseController:
    """Small, mockable facade over the mouse primitives the app needs."""

    def __init__(self, backend=None, pause: float = 0.0) -> None:
        if backend is None:
            import pyautogui  # imported lazily so tests can inject a fake

            # Absolute palm mapping owns the cursor, so PyAutoGUI's corner
            # fail-safe would fire during normal use. Jumps are bounded by the
            # tracker instead.
            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = pause
            backend = pyautogui
        self._pg = backend

    def move_to(self, x: float, y: float) -> None:
        self._pg.moveTo(int(round(x)), int(round(y)), _pause=False)

    def position(self) -> Tuple[int, int]:
        x, y = self._pg.position()
        return int(x), int(y)

    def screen_size(self) -> Tuple[int, int]:
        try:
            w, h = self._pg.size()
            return int(w), int(h)
        except Exception:
            return 1920, 1080

    def left_click(self) -> None:
        self._pg.click(_pause=False)

    def right_click(self) -> None:
        self._pg.click(button="right", _pause=False)

    def double_click(self) -> None:
        self._pg.doubleClick(_pause=False)

    def scroll(self, clicks: int) -> None:
        if clicks:
            self._pg.scroll(int(clicks))
