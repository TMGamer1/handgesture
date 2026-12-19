"""Keyboard and media-key control wrapper around PyAutoGUI."""
from __future__ import annotations


class KeyboardController:
    """Thin facade over key presses, hotkeys and media keys."""

    def __init__(self, backend=None) -> None:
        if backend is None:
            import pyautogui  # imported lazily so tests can inject a fake

            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = 0.0
            backend = pyautogui
        self._pg = backend

    def press(self, key: str, presses: int = 1) -> None:
        self._pg.press(key, presses=max(1, int(presses)), _pause=False)

    def hotkey(self, *keys: str) -> None:
        self._pg.hotkey(*keys, _pause=False)

    def key_down(self, key: str) -> None:
        self._pg.keyDown(key)

    def key_up(self, key: str) -> None:
        self._pg.keyUp(key)

    # -- convenience wrappers ------------------------------------------------
    def volume_up(self) -> None:
        self.press("volumeup")

    def volume_down(self) -> None:
        self.press("volumedown")

    def mute(self) -> None:
        self.press("volumemute")
