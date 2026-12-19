"""Palm Control desktop interface: sidebar, pages and main window."""
from __future__ import annotations

from typing import Callable, List, Optional

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMainWindow, QPushButton, QScrollArea, QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

import theme
from theme import make_app_icon
from engine import ControllerEngine, EngineSnapshot
from settings import (
    ACTIONS, APP_NAME, APP_VERSION, GESTURES,
    gesture_glyph, gesture_label,
)
from widgets import ActivityFeed, Card, SliderRow, StatCard, ToggleSwitch, VideoPreview


# ---------------------------------------------------------------------------
# Settings binding helpers
# ---------------------------------------------------------------------------

class SettingsBinder:
    """Connects widgets to settings and remembers how to refresh them."""

    def __init__(self, settings) -> None:
        self.settings = settings
        self._refreshers: List[Callable[[], None]] = []

    def register(self, refresh: Callable[[], None]) -> None:
        self._refreshers.append(refresh)

    def refresh_all(self) -> None:
        for refresh in self._refreshers:
            try:
                refresh()
            except Exception:
                pass

    def bind_toggle(self, switch: ToggleSwitch, path: str,
                    on_change: Optional[Callable[[bool], None]] = None) -> ToggleSwitch:
        def apply(checked: bool) -> None:
            if bool(self.settings.get(path, False)) != bool(checked):
                self.settings.set(path, bool(checked))
                if on_change:
                    on_change(bool(checked))

        switch.toggled.connect(apply)

        def refresh() -> None:
            switch.blockSignals(True)
            switch.setChecked(bool(self.settings.get(path, False)))
            switch.blockSignals(False)

        refresh()
        self._refreshers.append(refresh)
        return switch

    def bind_slider(self, row: SliderRow, path: str,
                    on_change: Optional[Callable[[float], None]] = None) -> SliderRow:
        def apply(value: float) -> None:
            current = self.settings.get(path, value)
            if current is None or abs(float(current) - value) > 1e-9:
                self.settings.set(path, float(value))
                if on_change:
                    on_change(float(value))

        row.valueChanged.connect(apply)

        def refresh() -> None:
            value = self.settings.get(path, row.value())
            if value is not None:
                row.set_value(float(value))

        refresh()
        self._refreshers.append(refresh)
        return row

    def bind_combo(self, combo: QComboBox, path: str,
                   on_change: Optional[Callable[[object], None]] = None) -> QComboBox:
        def apply(index: int) -> None:
            value = combo.itemData(index)
            if self.settings.get(path, object()) != value:
                self.settings.set(path, value)
                if on_change:
                    on_change(value)

        combo.currentIndexChanged.connect(apply)

        def refresh() -> None:
            value = self.settings.get(path, None)
            combo.blockSignals(True)
            idx = combo.findData(value)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        refresh()
        self._refreshers.append(refresh)
        return combo


def make_combo(items, parent: Optional[QWidget] = None) -> QComboBox:
    combo = QComboBox(parent)
    combo.setCursor(Qt.PointingHandCursor)
    for label, data in items:
        combo.addItem(label, data)
    return combo


def form_label(text: str, hint: str = "") -> QWidget:
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(1)
    label = QLabel(text)
    label.setObjectName("FormLabel")
    lay.addWidget(label)
    if hint:
        sub = QLabel(hint)
        sub.setObjectName("FormHint")
        sub.setWordWrap(True)
        lay.addWidget(sub)
    return box


def form_row(label: str, control: QWidget, hint: str = "") -> QWidget:
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 2, 0, 2)
    lay.setSpacing(14)
    lay.addWidget(form_label(label, hint), 1)
    lay.addWidget(control, 0, Qt.AlignRight | Qt.AlignVCenter)
    return row


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

class LogoMark(QWidget):
    """Small procedural brand mark: gradient tile with a palm-centre reticle."""

    def __init__(self, size: int = 40, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = self.width()
        grad = QLinearGradient(0, 0, s, s)
        grad.setColorAt(0.0, QColor(theme.ACCENT))
        grad.setColorAt(1.0, QColor(theme.CYAN))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(QRectF(0, 0, s, s), s * 0.28, s * 0.28)
        p.setPen(QPen(QColor("#0B0F17"), 2.4))
        p.setBrush(Qt.NoBrush)
        c = s / 2.0
        r = s * 0.24
        p.drawEllipse(QPointF(c, c), r, r)
        p.setBrush(QColor("#0B0F17"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(c, c), s * 0.075, s * 0.075)
        p.setPen(QPen(QColor("#0B0F17"), 2.2))
        p.drawLine(QPointF(c, 5), QPointF(c, c - r))
        p.drawLine(QPointF(c, c + r), QPointF(c, s - 5))
        p.drawLine(QPointF(5, c), QPointF(c - r, c))
        p.drawLine(QPointF(c + r, c), QPointF(s - 5, c))
        p.end()


class Sidebar(QFrame):
    navigate = Signal(int)

    ITEMS = [("◉", "Dashboard"), ("✋", "Gestures"), ("◎", "Tracking"), ("≡", "Activity")]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(232)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 22, 18, 18)
        lay.setSpacing(6)

        brand = QHBoxLayout()
        brand.setSpacing(11)
        brand.addWidget(LogoMark(40))
        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        title = QLabel("PALM CONTROL")
        title.setObjectName("BrandTitle")
        sub = QLabel("GESTURE STUDIO")
        sub.setObjectName("BrandSub")
        brand_text.addWidget(title)
        brand_text.addWidget(sub)
        brand.addLayout(brand_text)
        brand.addStretch(1)
        lay.addLayout(brand)
        lay.addSpacing(22)

        section = QLabel("WORKSPACE")
        section.setObjectName("SectionLabel")
        lay.addWidget(section)
        lay.addSpacing(4)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: List[QPushButton] = []
        for index, (glyph, label) in enumerate(self.ITEMS):
            btn = QPushButton(f"{glyph}    {label}")
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedHeight(42)
            self._group.addButton(btn, index)
            self._buttons.append(btn)
            lay.addWidget(btn)
            btn.clicked.connect(lambda _checked=False, i=index: self.navigate.emit(i))
        self._buttons[0].setChecked(True)
        lay.addStretch(1)

        status_card = QFrame()
        status_card.setObjectName("Card")
        sc = QVBoxLayout(status_card)
        sc.setContentsMargins(14, 12, 14, 12)
        sc.setSpacing(5)
        cap = QLabel("CONTROLLER STATUS")
        cap.setObjectName("SectionLabel")
        sc.addWidget(cap)
        row = QHBoxLayout()
        row.setSpacing(8)
        self._dot = QLabel("●")
        self._dot.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 13px;")
        self._status = QLabel("Idle")
        self._status.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {theme.TEXT};")
        row.addWidget(self._dot)
        row.addWidget(self._status)
        row.addStretch(1)
        sc.addLayout(row)
        self._detail = QLabel("Camera stopped")
        self._detail.setObjectName("CardHint")
        self._detail.setWordWrap(True)
        sc.addWidget(self._detail)
        lay.addWidget(status_card)
        lay.addSpacing(6)
        version = QLabel(f"Palm Control  v{APP_VERSION}")
        version.setObjectName("BrandVersion")
        version.setAlignment(Qt.AlignCenter)
        lay.addWidget(version)

    def set_current(self, index: int) -> None:
        if 0 <= index < len(self._buttons):
            self._buttons[index].setChecked(True)

    def set_status(self, status: str, message: str, camera_text: str) -> None:
        colors = {"running": theme.SUCCESS, "starting": theme.WARNING,
                  "error": theme.DANGER, "stopped": theme.TEXT_FAINT}
        labels = {"running": "Running", "starting": "Starting…",
                  "error": "Error", "stopped": "Idle"}
        color = colors.get(status, theme.TEXT_FAINT)
        self._dot.setStyleSheet(f"color: {color}; font-size: 13px;")
        self._status.setText(labels.get(status, status.title()))
        if status == "running":
            detail = camera_text or "Camera online"
        elif status == "error":
            detail = message or "See dashboard for details"
        elif status == "starting":
            detail = message or "Opening camera…"
        else:
            detail = "Camera stopped"
        self._detail.setText(detail[:120])


# ---------------------------------------------------------------------------
# Dashboard page
# ---------------------------------------------------------------------------

class DashboardPage(QWidget):
    def __init__(self, binder: SettingsBinder, settings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)

        stats = QHBoxLayout()
        stats.setSpacing(14)
        self.card_gesture = StatCard("ACTIVE GESTURE", "✋")
        self.card_cursor = StatCard("CURSOR MODE", "◎")
        self.card_fps = StatCard("FRAME RATE", "⚡")
        self.card_hands = StatCard("HANDS DETECTED", "✦")
        for card in (self.card_gesture, self.card_cursor, self.card_fps, self.card_hands):
            stats.addWidget(card, 1)
        lay.addLayout(stats)

        main = QHBoxLayout()
        main.setSpacing(16)
        self.preview = VideoPreview()
        main.addWidget(self.preview, 1)

        side = QVBoxLayout()
        side.setSpacing(16)
        palm_card = Card("PALM TRACKING", None)
        palm_card.setFixedWidth(336)
        status_row = QWidget()
        sr = QHBoxLayout(status_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.setSpacing(8)
        self._palm_dot = QLabel("●")
        self._palm_dot.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 12px;")
        self._palm_status = QLabel("No hand detected")
        self._palm_status.setStyleSheet("font-size: 13px; font-weight: 700;")
        sr.addWidget(self._palm_dot)
        sr.addWidget(self._palm_status)
        sr.addStretch(1)
        palm_card.body.addWidget(status_row)

        coords = QHBoxLayout()
        coords.setSpacing(8)
        cap = QLabel("CURSOR POSITION")
        cap.setObjectName("SectionLabel")
        self._cursor_coords = QLabel("—")
        self._cursor_coords.setObjectName("ValueAccent")
        self._cursor_coords.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        coords.addWidget(cap)
        coords.addStretch(1)
        coords.addWidget(self._cursor_coords)
        palm_card.body.addLayout(coords)

        self.sens_row = SliderRow("Sensitivity", minimum=0.6, maximum=2.4, step=0.05,
                                  value=1.0, formatter=lambda v: f"{v:.2f}×",
                                  hint="Higher values reach the screen edges with smaller hand motion.")
        palm_card.body.addWidget(self.sens_row)
        self.smooth_row = SliderRow("Smoothing", minimum=0.0, maximum=1.0, step=0.01,
                                    value=0.55, formatter=lambda v: f"{v * 100:.0f}%",
                                    hint="Adaptive One Euro filter: steady when slow, responsive when fast.")
        palm_card.body.addWidget(self.smooth_row)
        binder.bind_slider(self.sens_row, "tracking.sensitivity")
        binder.bind_slider(self.smooth_row, "tracking.smoothing")
        note = QLabel("Cursor is driven by the palm centre (landmarks 0 · 5 · 9 · 13 · 17), never the fingertip.")
        note.setObjectName("FormHint")
        note.setWordWrap(True)
        palm_card.body.addWidget(note)

        feed_card = Card("RECENT ACTIVITY", None)
        feed_card.setFixedWidth(336)
        self.feed = ActivityFeed(max_items=8, placeholder="No actions yet.\nStart the controller and try a gesture.")
        feed_card.body.addWidget(self.feed, 1)

        side.addWidget(palm_card, 0)
        side.addWidget(feed_card, 1)
        main.addLayout(side)
        lay.addLayout(main, 1)

        self._last_rgb = None
        self._cursor_active = False
        self._status = "stopped"

    def add_event(self, event) -> None:
        self.feed.add_row(gesture_glyph(event.gesture), event.gesture_label,
                          event.detail, event.ok, event.ts)

    def update_from_snapshot(self, snap: EngineSnapshot, camera_index: int) -> None:
        status = snap.status
        self._status = status
        running = status == "running"

        # stats
        if running:
            g_label = snap.gesture_label if snap.gesture not in ("none", "") else "None"
            g_color = theme.ACCENT_BRIGHT if snap.gesture not in ("none", "") else theme.TEXT
            self.card_gesture.set_state(g_label, "Hold steady to trigger", g_color)
            if snap.cursor_active:
                self.card_cursor.set_state("Active", "Palm centre drives cursor", theme.CYAN)
            elif snap.hands:
                self.card_cursor.set_state("Idle", "Use ☝ / pinch / two-finger pose", theme.WARNING)
            else:
                self.card_cursor.set_state("—", "Show your hand to the camera", theme.TEXT)
            self.card_fps.set_state(f"{snap.fps:.1f}", f"Camera {snap.camera_fps:.0f} fps")
            n = len(snap.hands)
            hint = "  ·  ".join(f"{h['label']} · {h['gesture_label']}" for h in snap.hands) or "No hand in view"
            self.card_hands.set_state(str(n), hint[:44], theme.SUCCESS if n else theme.TEXT)
        elif status == "starting":
            self.card_gesture.set_state("—", "Starting…")
            self.card_cursor.set_state("—", "Starting…")
            self.card_fps.set_state("—", "Starting…")
            self.card_hands.set_state("—", "Starting…")
        elif status == "error":
            self.card_gesture.set_state("—", "Controller error", theme.DANGER)
            self.card_cursor.set_state("—", "")
            self.card_fps.set_state("—", "")
            self.card_hands.set_state("—", "")
        else:
            self.card_gesture.set_state("—", "Controller stopped")
            self.card_cursor.set_state("—", "Controller stopped")
            self.card_fps.set_state("—", "Controller stopped")
            self.card_hands.set_state("—", "Controller stopped")

        # preview frame
        rgb = snap.frame_rgb if running else None
        if rgb is not self._last_rgb:
            self._last_rgb = rgb
            if rgb is None:
                self.preview.set_frame(None)
            else:
                h, w = rgb.shape[:2]
                image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
                self.preview.set_frame(image)
        if running and snap.frame_size[0]:
            camera_text = f"CAM {camera_index}  ·  {snap.frame_size[0]}×{snap.frame_size[1]}"
        else:
            camera_text = f"CAM {camera_index}"
        self.preview.set_overlay(
            status=status, message=snap.message, fps=snap.fps, camera_text=camera_text,
            gesture=snap.gesture, gesture_label=snap.gesture_label,
            gesture_glyph=gesture_glyph(snap.gesture),
            palm_detected=running and bool(snap.hands),
            cursor_active=bool(snap.cursor_active), two_hand=bool(snap.two_hand),
        )

        # palm tracking card
        if not running:
            self._palm_dot.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 12px;")
            self._palm_status.setText("Palm tracking offline")
            self._palm_status.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {theme.TEXT_DIM};")
        elif snap.cursor_active:
            self._palm_dot.setStyleSheet(f"color: {theme.CYAN}; font-size: 12px;")
            self._palm_status.setText("Tracking palm centre")
            self._palm_status.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {theme.CYAN};")
        elif snap.hands:
            self._palm_dot.setStyleSheet(f"color: {theme.WARNING}; font-size: 12px;")
            self._palm_status.setText("Palm visible · cursor idle")
            self._palm_status.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {theme.WARNING};")
        else:
            self._palm_dot.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 12px;")
            self._palm_status.setText("No hand detected")
            self._palm_status.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {theme.TEXT_DIM};")
        if snap.cursor_pos is not None and running:
            self._cursor_coords.setText(f"X {snap.cursor_pos[0]:>4}   Y {snap.cursor_pos[1]:>4}")
        else:
            self._cursor_coords.setText("—")


# ---------------------------------------------------------------------------
# Gestures page
# ---------------------------------------------------------------------------

class GestureRow(QFrame):
    """One gesture: glyph, name, description, enable switch and action mapping."""

    def __init__(self, gesture: dict, binder: SettingsBinder, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("RowCard")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)

        badge = QLabel(gesture["glyph"])
        badge.setObjectName("GlyphBadge")
        badge.setFixedSize(38, 38)
        badge.setAlignment(Qt.AlignCenter)
        lay.addWidget(badge, 0, Qt.AlignTop)

        text_col = QVBoxLayout()
        text_col.setSpacing(1)
        name = QLabel(gesture["label"])
        name.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {theme.TEXT};")
        summary = QLabel(gesture["summary"])
        summary.setStyleSheet(f"font-size: 11px; color: {theme.TEXT_DIM};")
        summary.setWordWrap(True)
        text_col.addWidget(name)
        text_col.addWidget(summary)
        lay.addLayout(text_col, 1)

        controls = QVBoxLayout()
        controls.setSpacing(6)
        switch_row = QHBoxLayout()
        switch_row.addStretch(1)
        toggle = ToggleSwitch()
        toggle.setToolTip("Enable or disable this gesture")
        switch_row.addWidget(toggle)
        controls.addLayout(switch_row)
        combo = make_combo([(a["label"], a["id"]) for a in ACTIONS])
        combo.setMinimumWidth(174)
        combo.setToolTip("Action performed when this gesture fires")
        controls.addWidget(combo)
        lay.addLayout(controls, 0)

        binder.bind_toggle(toggle, f"gestures.enabled.{gesture['id']}")
        binder.bind_combo(combo, f"gestures.mapping.{gesture['id']}")


class GesturesPage(QWidget):
    def __init__(self, binder: SettingsBinder, settings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.binder = binder
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        top = Card("Timing & feedback", None)
        row = QHBoxLayout()
        row.setSpacing(24)
        self.hold_row = SliderRow("Hold duration", minimum=0, maximum=500, step=10, value=120,
                                  formatter=lambda v: f"{v:.0f} ms",
                                  hint="How long a pose must be held before it fires.")
        self.cooldown_row = SliderRow("Cooldown", minimum=100, maximum=2000, step=25, value=450,
                                      formatter=lambda v: f"{v:.0f} ms",
                                      hint="Minimum gap before the same gesture can fire again.")
        reset = QPushButton("Reset to defaults")
        reset.setObjectName("GhostButton")
        reset.setCursor(Qt.PointingHandCursor)
        reset.setFixedHeight(36)
        reset.clicked.connect(self._reset_defaults)
        row.addWidget(self.hold_row, 1)
        row.addWidget(self.cooldown_row, 1)
        row.addWidget(reset, 0, Qt.AlignBottom)
        top.body.addLayout(row)
        lay.addWidget(top)
        binder.bind_slider(self.hold_row, "gestures.hold_ms")
        binder.bind_slider(self.cooldown_row, "gestures.cooldown_ms")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("ScrollInner")
        v = QVBoxLayout(inner)
        v.setContentsMargins(0, 0, 8, 0)
        v.setSpacing(12)

        section = QLabel("GESTURE LIBRARY  ·  toggle to enable, choose the action to remap")
        section.setObjectName("SectionLabel")
        v.addWidget(section)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        rows = (len(GESTURES) + 1) // 2
        for i, gesture in enumerate(GESTURES):
            grid.addWidget(GestureRow(gesture, binder), i % rows, i // rows)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        v.addLayout(grid)

        tune = Card("Recognition tuning",
                    "Separates look-alike poses. Raise a spread threshold if a gesture is hard to trigger; lower it if two gestures get confused.")
        trow = QHBoxLayout()
        trow.setSpacing(24)
        self.peace_row = SliderRow("Peace ✌ vs. right click", minimum=5.0, maximum=30.0, step=0.5,
                                   value=12.0, formatter=lambda v: f"{v:.1f}°",
                                   hint="Index–middle finger spread above this angle = Peace.")
        self.five_row = SliderRow("Open palm ✋ vs. five fingers", minimum=15.0, maximum=50.0, step=0.5,
                                  value=28.0, formatter=lambda v: f"{v:.1f}°",
                                  hint="Index–pinky spread above this angle = Five Fingers.")
        self.pinch_row = SliderRow("Pinch distance", minimum=0.35, maximum=0.75, step=0.01,
                                   value=0.55, formatter=lambda v: f"{v:.2f}",
                                   hint="Thumb–index gap (relative to palm size) counted as touching.")
        trow.addWidget(self.peace_row, 1)
        trow.addWidget(self.five_row, 1)
        trow.addWidget(self.pinch_row, 1)
        tune.body.addLayout(trow)
        v.addWidget(tune)
        v.addStretch(1)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)

        binder.bind_slider(self.peace_row, "gestures.thresholds.peace_spread_deg")
        binder.bind_slider(self.five_row, "gestures.thresholds.five_spread_deg")
        binder.bind_slider(self.pinch_row, "gestures.thresholds.pinch_ratio")

    def _reset_defaults(self) -> None:
        self.settings.reset(save=True)
        self.binder.refresh_all()


# ---------------------------------------------------------------------------
# Tracking page
# ---------------------------------------------------------------------------

class TrackingPage(QWidget):
    def __init__(self, binder: SettingsBinder, settings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("ScrollInner")
        grid = QGridLayout(inner)
        grid.setContentsMargins(0, 0, 8, 8)
        grid.setSpacing(16)

        # -- Camera ----------------------------------------------------------
        cam = Card("Camera", "Camera changes apply immediately — the controller restarts its camera if it is running.")
        self.cam_index = QSpinBox()
        self.cam_index.setRange(0, 8)
        self.cam_index.setFixedWidth(110)
        self.cam_index.setCursor(Qt.PointingHandCursor)
        self.cam_index.valueChanged.connect(lambda v: self.settings.set("camera.index", int(v)))
        binder.register(lambda: (self.cam_index.blockSignals(True),
                                 self.cam_index.setValue(int(self.settings.get("camera.index", 0))),
                                 self.cam_index.blockSignals(False)))
        self.cam_index.setValue(int(settings.get("camera.index", 0)))
        cam.body.addWidget(form_row("Camera device", self.cam_index, "0 = default webcam, 1+ = additional cameras"))

        self.res_combo = make_combo([
            ("640 × 480  ·  balanced", "640x480"),
            ("960 × 540  ·  wide", "960x540"),
            ("1280 × 720  ·  HD", "1280x720"),
            ("1920 × 1080  ·  Full HD", "1920x1080"),
        ])
        self.res_combo.setMinimumWidth(190)

        def apply_res(_index: int) -> None:
            w, h = str(self.res_combo.currentData()).split("x")
            self.settings.set("camera.width", int(w))
            self.settings.set("camera.height", int(h))

        def refresh_res() -> None:
            key = f"{int(self.settings.get('camera.width', 640))}x{int(self.settings.get('camera.height', 480))}"
            idx = self.res_combo.findData(key)
            self.res_combo.blockSignals(True)
            if idx >= 0:
                self.res_combo.setCurrentIndex(idx)
            self.res_combo.blockSignals(False)

        self.res_combo.currentIndexChanged.connect(apply_res)
        refresh_res()
        binder.register(refresh_res)
        cam.body.addWidget(form_row("Capture resolution", self.res_combo))

        self.fps_combo = binder.bind_combo(make_combo([("30 fps", 30), ("60 fps", 60)]), "camera.fps")
        self.fps_combo.setMinimumWidth(190)
        cam.body.addWidget(form_row("Capture frame rate", self.fps_combo))
        self.mirror_switch = binder.bind_toggle(ToggleSwitch(), "camera.mirror")
        cam.body.addWidget(form_row("Mirror preview", self.mirror_switch,
                                    "Keeps the preview natural, like looking in a mirror"))

        # -- Palm cursor ------------------------------------------------------
        cur = Card("Palm cursor", "Absolute mapping from the palm centroid to the screen with adaptive smoothing and a jump limiter.")
        self.cursor_switch = binder.bind_toggle(ToggleSwitch(), "tracking.enabled")
        cur.body.addWidget(form_row("Enable cursor tracking", self.cursor_switch))
        self.hand_combo = binder.bind_combo(make_combo([
            ("Either hand (recommended)", "either"),
            ("Right hand preferred", "right"),
            ("Left hand preferred", "left"),
        ]), "tracking.hand")
        self.hand_combo.setMinimumWidth(190)
        cur.body.addWidget(form_row("Controlling hand", self.hand_combo,
                                    "Used when both hands are visible"))
        self.sensitivity_row = binder.bind_slider(SliderRow(
            "Sensitivity", minimum=0.6, maximum=2.4, step=0.05, value=1.0,
            formatter=lambda v: f"{v:.2f}×",
            hint="Above 1.0 = smaller hand motion reaches the screen edges."), "tracking.sensitivity")
        cur.body.addWidget(self.sensitivity_row)
        self.smoothing_row = binder.bind_slider(SliderRow(
            "Smoothing", minimum=0.0, maximum=1.0, step=0.01, value=0.55,
            formatter=lambda v: f"{v * 100:.0f}%",
            hint="One Euro filter — jitter-free at rest, responsive in motion."), "tracking.smoothing")
        cur.body.addWidget(self.smoothing_row)
        self.jump_row = binder.bind_slider(SliderRow(
            "Max cursor travel", minimum=60.0, maximum=480.0, step=10.0, value=220.0,
            formatter=lambda v: f"{v:.0f} px", hint="Per-frame jump limit that prevents sudden cursor teleports."),
            "tracking.jump_limit_px")
        cur.body.addWidget(self.jump_row)

        # -- Screen mapping ---------------------------------------------------
        mapc = Card("Screen mapping", "Trim the camera area mapped to the screen. Larger margins mean less hand travel is needed to reach the edges.")
        self.h_margin = SliderRow("Horizontal edge margin", minimum=0.0, maximum=0.30, step=0.01,
                                  value=0.12, formatter=lambda v: f"{v * 100:.0f}%", hint="Trims left and right.")
        self.v_margin = SliderRow("Vertical edge margin", minimum=0.0, maximum=0.30, step=0.01,
                                  value=0.13, formatter=lambda v: f"{v * 100:.0f}%", hint="Trims top and bottom.")

        def apply_h_margin(value: float) -> None:
            region = dict(self.settings.get("tracking.region", {}) or {})
            region["left"] = region["right"] = round(value, 4)
            self.settings.set("tracking.region", region)

        def apply_v_margin(value: float) -> None:
            region = dict(self.settings.get("tracking.region", {}) or {})
            region["top"] = region["bottom"] = round(value, 4)
            self.settings.set("tracking.region", region)

        def refresh_margins() -> None:
            region = self.settings.get("tracking.region", {}) or {}
            self.h_margin.set_value((float(region.get("left", 0.12)) + float(region.get("right", 0.12))) / 2.0)
            self.v_margin.set_value((float(region.get("top", 0.14)) + float(region.get("bottom", 0.12))) / 2.0)

        self.h_margin.valueChanged.connect(apply_h_margin)
        self.v_margin.valueChanged.connect(apply_v_margin)
        refresh_margins()
        binder.register(refresh_margins)
        mapc.body.addWidget(self.h_margin)
        mapc.body.addWidget(self.v_margin)
        act_note = QLabel("Cursor moves while you hold Index Finger ☝, a thumb–index pinch, or Index + Middle (right click).")
        act_note.setObjectName("FormHint")
        act_note.setWordWrap(True)
        mapc.body.addWidget(act_note)

        # -- Swipe detection --------------------------------------------------
        sw = Card("Swipe detection", "Swipe an open palm sideways. A detected swipe cancels the open-palm action until the hand is lowered.")
        self.swipe_distance = binder.bind_slider(SliderRow(
            "Swipe distance", minimum=0.08, maximum=0.30, step=0.01, value=0.16,
            formatter=lambda v: f"{v * 100:.0f}% of frame",
            hint="Horizontal palm travel needed to count as a swipe."), "gestures.swipe.distance")
        self.swipe_window = binder.bind_slider(SliderRow(
            "Swipe window", minimum=120.0, maximum=400.0, step=10.0, value=220.0,
            formatter=lambda v: f"{v:.0f} ms", hint="Time window the travel is measured over."),
            "gestures.swipe.window_ms")
        self.swipe_cooldown = binder.bind_slider(SliderRow(
            "Swipe cooldown", minimum=300.0, maximum=1500.0, step=50.0, value=700.0,
            formatter=lambda v: f"{v:.0f} ms", hint="Gap between two swipes."),
            "gestures.swipe.cooldown_ms")
        sw.body.addWidget(self.swipe_distance)
        sw.body.addWidget(self.swipe_window)
        sw.body.addWidget(self.swipe_cooldown)

        # -- Preview overlay ----------------------------------------------------
        ov = Card("Preview overlay", None)
        self.landmarks_switch = binder.bind_toggle(ToggleSwitch(), "tracking.show_landmarks")
        self.palm_switch = binder.bind_toggle(ToggleSwitch(), "tracking.show_palm_center")
        ov.body.addWidget(form_row("Hand skeleton landmarks", self.landmarks_switch,
                                   "Draw the 21 tracked landmarks and connections"))
        ov.body.addWidget(form_row("Palm-centre reticle", self.palm_switch,
                                   "Highlight the palm centroid used for cursor tracking"))

        grid.addWidget(cam, 0, 0, Qt.AlignTop)
        grid.addWidget(cur, 0, 1, Qt.AlignTop)
        grid.addWidget(mapc, 1, 0, Qt.AlignTop)
        grid.addWidget(sw, 1, 1, Qt.AlignTop)
        grid.addWidget(ov, 2, 0, 1, 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)


# ---------------------------------------------------------------------------
# Activity page
# ---------------------------------------------------------------------------

class ActivityPage(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._total = 0
        self._failed = 0
        self._last = None
        self._last_ok = True
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)

        stats = QHBoxLayout()
        stats.setSpacing(14)
        self.card_total = StatCard("ACTIONS EXECUTED", "≡")
        self.card_last = StatCard("LAST ACTION", "⚡")
        self.card_failed = StatCard("FAILED ACTIONS", "!")
        for card in (self.card_total, self.card_last, self.card_failed):
            stats.addWidget(card, 1)
        lay.addLayout(stats)

        card = Card("Activity history", None)
        clear_btn = QPushButton("Clear history")
        clear_btn.setObjectName("GhostButton")
        clear_btn.setCursor(Qt.PointingHandCursor)
        clear_btn.clicked.connect(self.clear_history)
        card.header.addWidget(clear_btn)
        self.feed = ActivityFeed(max_items=250, placeholder="Nothing here yet.\nExecuted gestures will appear here as they happen.")
        card.body.addWidget(self.feed, 1)
        lay.addWidget(card, 1)
        self._refresh_stats()

    def add_event(self, event) -> None:
        self._total += 1
        if not event.ok:
            self._failed += 1
        self._last = event
        self._last_ok = event.ok
        self.feed.add_row(gesture_glyph(event.gesture), event.gesture_label,
                          event.detail, event.ok, event.ts)
        self._refresh_stats()

    def clear_history(self) -> None:
        self._total = 0
        self._failed = 0
        self._last = None
        self.feed.clear_feed()
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        self.card_total.set_state(str(self._total), "this session")
        if self._last is None:
            self.card_last.set_state("—", "No actions yet")
        else:
            self.card_last.set_state(self._last.action_label, self._last.detail,
                                     theme.SUCCESS if self._last_ok else theme.DANGER)
        self.card_failed.set_state(str(self._failed), "reported below",
                                   theme.DANGER if self._failed else theme.TEXT)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    PAGE_TITLES = [
        ("Dashboard", "Live palm tracking, gesture readout and controller overview."),
        ("Gestures", "Enable gestures, remap actions and tune recognition timing."),
        ("Tracking", "Camera, palm cursor behaviour, smoothing and screen mapping."),
        ("Activity", "Every action executed by the controller this session."),
    ]

    def __init__(self, settings) -> None:
        super().__init__()
        self.settings = settings
        self.engine = ControllerEngine(settings)
        self.setWindowTitle(f"{APP_NAME} — Hand Gesture Controller")
        self.setWindowIcon(make_app_icon())
        self.resize(1380, 880)
        self.setMinimumSize(1200, 780)

        central = QWidget()
        central.setObjectName("Root")
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.sidebar = Sidebar()
        root.addWidget(self.sidebar)

        content = QWidget()
        content.setObjectName("ContentArea")
        root.addWidget(content, 1)
        cl = QVBoxLayout(content)
        cl.setContentsMargins(28, 22, 28, 22)
        cl.setSpacing(18)

        header = QHBoxLayout()
        header.setSpacing(12)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        self.page_title = QLabel()
        self.page_title.setObjectName("PageTitle")
        self.page_subtitle = QLabel()
        self.page_subtitle.setObjectName("PageSubtitle")
        titles.addWidget(self.page_title)
        titles.addWidget(self.page_subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        self.status_pill = QLabel("●  Idle")
        self.status_pill.setObjectName("StatusPill")
        self.status_pill.setProperty("state", "stopped")
        header.addWidget(self.status_pill, 0, Qt.AlignVCenter)
        self.start_btn = QPushButton("▶  Start Controller")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setProperty("mode", "start")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setMinimumWidth(196)
        self.start_btn.setFixedHeight(44)
        header.addWidget(self.start_btn, 0, Qt.AlignVCenter)
        cl.addLayout(header)

        self.binder = SettingsBinder(settings)
        self.stack = QStackedWidget()
        self.dashboard_page = DashboardPage(self.binder, settings)
        self.gestures_page = GesturesPage(self.binder, settings)
        self.tracking_page = TrackingPage(self.binder, settings)
        self.activity_page = ActivityPage()
        for page in (self.dashboard_page, self.gestures_page, self.tracking_page, self.activity_page):
            self.stack.addWidget(page)
        cl.addWidget(self.stack, 1)

        self.sidebar.navigate.connect(self._go_to)
        self.start_btn.clicked.connect(self._toggle_engine)

        self._restart_timer = QTimer(self)
        self._restart_timer.setSingleShot(True)
        self._restart_timer.setInterval(180)
        self._restart_timer.timeout.connect(self._restart_engine)
        settings.add_listener(self._on_setting_changed)

        self._last_status: Optional[str] = None
        self._go_to(0)
        self._apply_snapshot(self.engine.snapshot())

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(33)   # ~30 Hz UI refresh
        self._poll_timer.timeout.connect(self._tick)
        self._poll_timer.start()

    # -- navigation -------------------------------------------------------------
    def _go_to(self, index: int) -> None:
        if not (0 <= index < self.stack.count()):
            return
        self.stack.setCurrentIndex(index)
        self.sidebar.set_current(index)
        title, subtitle = self.PAGE_TITLES[index]
        self.page_title.setText(title)
        self.page_subtitle.setText(subtitle)

    # -- controller control -------------------------------------------------------
    def _toggle_engine(self) -> None:
        status = self.engine.snapshot().status
        if status in ("running", "starting"):
            self.engine.stop()
        else:
            self.engine.start()
        self._apply_snapshot(self.engine.snapshot())

    def _on_setting_changed(self, path: str, value) -> None:
        if path == "*":
            self.binder.refresh_all()
            self._restart_timer.start()
            return
        if path.startswith("camera."):
            self._restart_timer.start()

    def _restart_engine(self) -> None:
        if not self.engine.is_running():
            return
        self.engine.stop()
        self.engine.start()
        self._apply_snapshot(self.engine.snapshot())

    # -- polling -------------------------------------------------------------------
    def _tick(self) -> None:
        self._apply_snapshot(self.engine.snapshot())
        for event in self.engine.drain_events():
            if event.repeat:
                continue
            self.dashboard_page.add_event(event)
            self.activity_page.add_event(event)

    def _apply_snapshot(self, snap: EngineSnapshot) -> None:
        status = snap.status
        cam_index = int(self.settings.get("camera.index", 0) or 0)
        self.dashboard_page.update_from_snapshot(snap, cam_index)
        cam_text = ""
        if status == "running" and snap.frame_size[0]:
            cam_text = f"Camera {cam_index} · {snap.frame_size[0]}×{snap.frame_size[1]} · {snap.fps:.0f} fps"
        self.sidebar.set_status(status, snap.message, cam_text)

        if status != self._last_status:
            self._last_status = status
            texts = {"running": "●  Running", "starting": "●  Starting…",
                     "error": "●  Error", "stopped": "●  Idle"}
            self.status_pill.setText(texts.get(status, status))
            self.status_pill.setProperty("state", status)
            self.status_pill.style().unpolish(self.status_pill)
            self.status_pill.style().polish(self.status_pill)
            active = status in ("running", "starting")
            self.start_btn.setText("■  Stop Controller" if active else "▶  Start Controller")
            self.start_btn.setProperty("mode", "stop" if active else "start")
            self.start_btn.style().unpolish(self.start_btn)
            self.start_btn.style().polish(self.start_btn)
        self.status_pill.setToolTip(snap.message or "")

    def closeEvent(self, event) -> None:
        self._poll_timer.stop()
        self._restart_timer.stop()
        try:
            self.engine.shutdown()
        except Exception:
            pass
        try:
            self.settings.save()
        except Exception:
            pass
        super().closeEvent(event)



