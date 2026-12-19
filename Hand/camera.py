"""Threaded webcam capture with frame dropping and clean shutdown.

The capture thread always keeps the most recent frame so the engine never
processes a stale backlog when inference is slower than the camera.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or delivers no frames."""


class Camera:
    """Continuously grab frames from a webcam on a background thread."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480,
                 fps: int = 30, backend: Optional[int] = None) -> None:
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.backend = backend

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._frame_ts: float = 0.0
        self._seq: int = 0
        self._fps: float = 0.0
        self._error: Optional[str] = None
        self._fail_count: int = 0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        """Open the device and begin grabbing frames. Raises CameraError."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._error = None
        self._open()
        self._thread = threading.Thread(target=self._grab_loop, name="CameraGrab", daemon=True)
        self._thread.start()

    def _candidate_backends(self) -> list:
        if self.backend is not None:
            return [self.backend]
        if os.name == "nt":
            return [cv2.CAP_DSHOW, cv2.CAP_ANY]
        return [cv2.CAP_ANY]

    def _open(self) -> None:
        last_problem = "no backend accepted the device"
        for backend in self._candidate_backends():
            cap = None
            try:
                cap = cv2.VideoCapture(self.index, backend)
                if cap is None or not cap.isOpened():
                    last_problem = "device not available"
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                ok, frame = cap.read()
                if not ok or frame is None:
                    last_problem = "device opened but delivered no frames"
                    cap.release()
                    continue
                self._cap = cap
                now = time.monotonic()
                with self._cond:
                    self._frame = frame
                    self._frame_ts = now
                    self._seq += 1
                    self._error = None
                    self._cond.notify_all()
                return
            except Exception as exc:  # pragma: no cover - backend specific
                last_problem = str(exc)
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
        raise CameraError(
            f"Unable to open camera {self.index} ({last_problem}). "
            "Check that it is connected and not used by another application."
        )

    def _grab_loop(self) -> None:  # pragma: no cover - hardware timing
        cap = self._cap
        last_t = time.monotonic()
        while not self._stop.is_set() and cap is not None:
            try:
                ok, frame = cap.read()
            except Exception as exc:
                self._error = f"Camera read failed: {exc}"
                break
            if self._stop.is_set():
                break
            if not ok or frame is None:
                self._fail_count += 1
                if self._fail_count >= 45:
                    self._error = "Camera stream was interrupted."
                    break
                time.sleep(0.01)
                continue
            self._fail_count = 0
            now = time.monotonic()
            dt = now - last_t
            last_t = now
            if dt > 1e-4:
                inst = 1.0 / dt
                self._fps = inst if self._fps <= 0 else self._fps * 0.9 + inst * 0.1
            with self._cond:
                self._frame = frame
                self._frame_ts = now
                self._seq += 1
                self._cond.notify_all()
        with self._cond:
            self._cond.notify_all()

    def interrupt(self) -> None:
        """Wake any thread blocked in :meth:`read` and stop grabbing."""
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def stop(self) -> None:
        """Stop the grab thread and release the camera device."""
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        with self._cond:
            self._frame = None
            self._cond.notify_all()

    def release(self) -> None:
        self.stop()

    # -- consumption ---------------------------------------------------------
    def read(self, timeout: float = 0.25) -> Tuple[Optional[np.ndarray], float]:
        """Return the newest frame (without copying) and its capture timestamp."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._seq == self._seen_seq and not self._stop.is_set() and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(min(remaining, 0.05))
            if self._frame is None:
                return None, time.monotonic()
            self._seen_seq = self._seq
            return self._frame, self._frame_ts

    _seen_seq = 0

    @property
    def opened(self) -> bool:
        return self._cap is not None

    @property
    def measured_fps(self) -> float:
        return self._fps

    @property
    def error(self) -> Optional[str]:
        return self._error

    def __enter__(self) -> "Camera":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
