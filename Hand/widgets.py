"""Reusable custom widgets for the Palm Control desktop UI."""
from __future__ import annotations

import time
from typing import Callable, Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush, QColor, QFont, QFontMetrics, QImage, QLinearGradient, QPainter,
    QPainterPath, QPen,
)
from PySide6.QtWidgets import (
    QAbstractButton, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

import theme


# ---------------------------------------------------------------------------
# Toggle switch
# ---------------------------------------------------------------------------

class ToggleSwitch(QAbstractButton):
    """Animated pill toggle switch."""

    def __init__(self, checked: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(46, 26)
        self._offset = 1.0 if checked else 0.0
        self.toggled.connect(self._animate)

    def sizeHint(self) -> QSize:
        return QSize(46, 26)

    def _animate(self, checked: bool) -> None:
        self._offset = 1.0 if checked else 0.0
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(1, 2, self.width() - 2, self.height() - 4)
        radius = rect.height() / 2
        if self.isChecked():
            grad = QLinearGradient(rect.topLeft(), rect.topRight())
            grad.setColorAt(0.0, QColor(theme.ACCENT))
            grad.setColorAt(1.0, QColor(theme.CYAN))
            p.setBrush(QBrush(grad))
            p.setPen(Qt.NoPen)
        else:
            p.setBrush(QColor(theme.SURFACE_3))
            p.setPen(QPen(QColor(theme.BORDER), 1))
        p.drawRoundedRect(rect, radius, radius)
        knob_r = radius - 3
        x = rect.left() + radius + (rect.width() - 2 * radius) * self._offset
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#FFFFFF") if self.isChecked() else QColor("#9FB0C9"))
        p.drawEllipse(QPointF(x, rect.center().y()), knob_r, knob_r)
        p.end()


# ---------------------------------------------------------------------------
# Card containers
# ---------------------------------------------------------------------------

class Card(QFrame):
    """Rounded surface with an optional title and hint line."""

    def __init__(self, title: Optional[str] = None, hint: Optional[str] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 16, 18, 16)
        self.body.setSpacing(12)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        if title:
            self.title_label = QLabel(title)
            self.title_label.setObjectName("CardTitle")
            self.header.addWidget(self.title_label)
            self.header.addStretch(1)
            self.body.addLayout(self.header)
        if hint:
            self.hint_label = QLabel(hint)
            self.hint_label.setObjectName("CardHint")
            self.hint_label.setWordWrap(True)
            self.body.addWidget(self.hint_label)


class StatCard(QFrame):
    """Dashboard KPI tile."""

    def __init__(self, title: str, glyph: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(104)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 13, 16, 12)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("StatTitle")
        top.addWidget(self.title_label)
        top.addStretch(1)
        badge = QLabel(glyph)
        badge.setObjectName("GlyphBadge")
        badge.setFixedSize(28, 28)
        badge.setAlignment(Qt.AlignCenter)
        top.addWidget(badge)
        lay.addLayout(top)
        self.value_label = QLabel("—")
        self.value_label.setObjectName("StatValue")
        lay.addWidget(self.value_label)
        self.hint_label = QLabel("")
        self.hint_label.setObjectName("StatHint")
        lay.addWidget(self.hint_label)
        self._value = None
        self._hint = None

    def set_state(self, value: str, hint: Optional[str] = None, color: Optional[str] = None) -> None:
        if value != self._value:
            self._value = value
            self.value_label.setText(value)
            size = 21 if len(value) <= 11 else (17 if len(value) <= 17 else 14)
            self.value_label.setStyleSheet(
                f"font-size: {size}px; color: {color or '#FFFFFF'};"
            )
        elif color:
            size = 21 if len(value) <= 11 else (17 if len(value) <= 17 else 14)
            self.value_label.setStyleSheet(f"font-size: {size}px; color: {color};")
        if hint is not None and hint != self._hint:
            self._hint = hint
            self.hint_label.setText(hint)


# ---------------------------------------------------------------------------
# Slider row
# ---------------------------------------------------------------------------

class SliderRow(QWidget):
    """Label + live value + slider for a float setting."""

    valueChanged = Signal(float)

    def __init__(self, title: str, *, minimum: float, maximum: float, step: float = 0.01,
                 value: float = 0.0, formatter: Optional[Callable[[float], str]] = None,
                 hint: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._step = float(step)
        self._formatter = formatter or (lambda v: f"{v:.2f}")
        self._value = float(value)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("FormLabel")
        self.value_label = QLabel(self._formatter(self._value))
        self.value_label.setObjectName("ValueAccent")
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.value_label.setMinimumWidth(58)
        top.addWidget(self.title_label)
        top.addStretch(1)
        top.addWidget(self.value_label)
        lay.addLayout(top)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, max(1, int(round((self._max - self._min) / self._step))))
        self.slider.setCursor(Qt.PointingHandCursor)
        self.slider.valueChanged.connect(self._on_slider)
        lay.addWidget(self.slider)

        if hint:
            hint_label = QLabel(hint)
            hint_label.setObjectName("FormHint")
            hint_label.setWordWrap(True)
            lay.addWidget(hint_label)

        self.set_value(value)

    def _on_slider(self, position: int) -> None:
        value = self._min + position * self._step
        value = min(self._max, max(self._min, value))
        self._value = round(value, 6)
        self.value_label.setText(self._formatter(self._value))
        self.valueChanged.emit(self._value)

    def value(self) -> float:
        return self._value

    def set_value(self, value: float) -> None:
        value = min(self._max, max(self._min, float(value)))
        position = int(round((value - self._min) / self._step))
        self.slider.blockSignals(True)
        self.slider.setValue(position)
        self.slider.blockSignals(False)
        self._value = min(self._max, max(self._min, self._min + position * self._step))
        self.value_label.setText(self._formatter(self._value))


# ---------------------------------------------------------------------------
# Video preview with painted status overlays
# ---------------------------------------------------------------------------

class VideoPreview(QWidget):
    """Renders the annotated webcam frame with premium status overlays."""

    CORNER = 18

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._image: Optional[QImage] = None
        self._overlay = {
            "status": "stopped", "message": "", "fps": 0.0, "camera_text": "",
            "gesture": "none", "gesture_label": "No gesture", "gesture_glyph": "·",
            "palm_detected": False, "cursor_active": False, "two_hand": False,
        }

    def set_frame(self, image: Optional[QImage]) -> None:
        self._image = image
        self.update()

    def set_overlay(self, **fields) -> None:
        self._overlay.update(fields)
        self.update()

    # -- painting helpers -----------------------------------------------------
    def _pill(self, p: QPainter, x: float, y: float, text: str, *, bg: str, fg: str,
              dot: Optional[str] = None, font_px: int = 11, bold: bool = True,
              height: float = 30, pad: float = 12, right: bool = False) -> QRectF:
        font = QFont(theme.FONT_FAMILY)
        font.setPixelSize(font_px)
        font.setBold(bold)
        p.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(text)
        dot_w = 14 if dot else 0
        w = tw + pad * 2 + dot_w + 2
        if right:
            x = x - w
        rect = QRectF(x, y, w, height)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(bg))
        p.drawRoundedRect(rect, height / 2, height / 2)
        cy = y + height / 2
        if dot:
            p.setBrush(QColor(dot))
            p.drawEllipse(QPointF(x + pad + 4, cy), 4, 4)
        p.setPen(QColor(fg))
        p.drawText(QRectF(x + pad + dot_w, y, tw + 4, height), Qt.AlignVCenter | Qt.AlignLeft, text)
        return rect

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        w, h = self.width(), self.height()
        outer = QRectF(0.5, 0.5, w - 1, h - 1)
        clip = QPainterPath()
        clip.addRoundedRect(outer, self.CORNER, self.CORNER)
        p.fillPath(clip, QColor("#0C1322"))
        p.save()
        p.setClipPath(clip)
        ov = self._overlay

        if self._image is not None and not self._image.isNull():
            scaled = self._image.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            tx = (w - scaled.width()) / 2.0
            ty = (h - scaled.height()) / 2.0
            p.drawImage(QPointF(tx, ty), scaled)
            self._draw_live_overlays(p, w, h, ov)
        else:
            self._draw_placeholder(p, w, h, ov)
        p.restore()
        p.setPen(QPen(QColor(theme.BORDER_SOFT), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(outer, self.CORNER, self.CORNER)
        p.end()

    def _draw_placeholder(self, p: QPainter, w: int, h: int, ov: dict) -> None:
        cx, cy = w / 2.0, h / 2.0
        status = ov["status"]
        if status == "error":
            accent, glyph, title = QColor(theme.DANGER), "!", "Camera unavailable"
            subtitle = ov.get("message") or "The camera could not be opened."
        elif status == "starting":
            accent, glyph, title = QColor(theme.WARNING), "◌", "Starting controller…"
            subtitle = "Opening the camera and loading the hand landmark model."
        else:
            accent, glyph, title = QColor(theme.ACCENT), "✋", "Camera is off"
            subtitle = "Press “Start Controller” to begin palm-based cursor control."
        # halo
        halo = QColor(accent)
        halo.setAlpha(28)
        p.setPen(Qt.NoPen)
        p.setBrush(halo)
        p.drawEllipse(QPointF(cx, cy - 46), 58, 58)
        ring = QColor(accent)
        ring.setAlpha(120)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(ring, 2))
        p.drawEllipse(QPointF(cx, cy - 46), 44, 44)
        glyph_font = QFont(theme.FONT_FAMILY)
        glyph_font.setPixelSize(36)
        glyph_font.setBold(True)
        p.setFont(glyph_font)
        p.setPen(accent)
        p.drawText(QRectF(cx - 44, cy - 88, 88, 84), Qt.AlignCenter, glyph)
        title_font = QFont(theme.FONT_FAMILY)
        title_font.setPixelSize(18)
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(24, cy + 28, w - 48, 30), Qt.AlignCenter, title)
        sub_font = QFont(theme.FONT_FAMILY)
        sub_font.setPixelSize(12)
        p.setFont(sub_font)
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(QRectF(40, cy + 62, w - 80, 54), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, subtitle)

    def _draw_live_overlays(self, p: QPainter, w: int, h: int, ov: dict) -> None:
        margin = 14
        # soft vignette strips so pills stay readable on bright frames
        top_grad = QLinearGradient(0, 0, 0, 84)
        top_grad.setColorAt(0, QColor(8, 12, 20, 150))
        top_grad.setColorAt(1, QColor(8, 12, 20, 0))
        p.fillRect(QRectF(0, 0, w, 84), top_grad)
        bot_grad = QLinearGradient(0, h - 92, 0, h)
        bot_grad.setColorAt(0, QColor(8, 12, 20, 0))
        bot_grad.setColorAt(1, QColor(8, 12, 20, 170))
        p.fillRect(QRectF(0, h - 92, w, 92), bot_grad)

        # top-left: LIVE + fps
        live = "LIVE  ·  {:.0f} FPS".format(ov.get("fps", 0.0))
        self._pill(p, margin, margin, live, bg="#CC0B1220", fg=theme.TEXT, dot=theme.DANGER)

        # top-right: camera text
        cam_text = ov.get("camera_text") or "CAMERA"
        self._pill(p, w - margin, margin, cam_text, bg="#CC0B1220", fg=theme.TEXT_DIM, right=True)

        # bottom-left: gesture badge
        gesture = ov.get("gesture", "none")
        if gesture and gesture != "none":
            text = f"{ov.get('gesture_glyph', '')}  {ov.get('gesture_label', gesture)}".strip()
            font = QFont(theme.FONT_FAMILY)
            font.setPixelSize(14)
            font.setBold(True)
            p.setFont(font)
            tw = QFontMetrics(font).horizontalAdvance(text)
            rect = QRectF(margin, h - margin - 38, tw + 34, 38)
            grad = QLinearGradient(rect.topLeft(), rect.topRight())
            grad.setColorAt(0.0, QColor(theme.ACCENT))
            grad.setColorAt(1.0, QColor("#5677FF"))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(grad))
            p.drawRoundedRect(rect, 19, 19)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(rect, Qt.AlignCenter, text)
        else:
            self._pill(p, margin, h - margin - 38, "No gesture detected", bg="#CC0B1220",
                       fg=theme.TEXT_DIM, dot="#4B5B77", font_px=13, height=38, pad=16)

        # bottom-right: palm tracking chip
        if ov.get("two_hand"):
            text, color = "TWO-HAND ZOOM", theme.ACCENT_BRIGHT
        elif ov.get("cursor_active"):
            text, color = "PALM TRACKING", theme.CYAN
        elif ov.get("palm_detected"):
            text, color = "PALM VISIBLE", theme.WARNING
        else:
            text, color = "NO HAND", "#7C8BA5"
        self._pill(p, w - margin, h - margin - 30, text, bg="#CC0B1220", fg=color, dot=color, right=True)


# ---------------------------------------------------------------------------
# Activity feed
# ---------------------------------------------------------------------------

class ActivityItem(QWidget):
    """One row in the activity feed: gesture -> executed action."""

    def __init__(self, glyph: str, title: str, detail: str, time_text: str,
                 ok: bool = True, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(10)
        badge = QLabel(glyph)
        badge.setObjectName("GlyphBadge")
        badge.setFixedSize(36, 36)
        badge.setAlignment(Qt.AlignCenter)
        lay.addWidget(badge)
        col = QVBoxLayout()
        col.setSpacing(1)
        title_label = QLabel(title)
        title_label.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {theme.TEXT};")
        detail_label = QLabel(detail)
        detail_label.setStyleSheet(
            f"font-size: 11px; color: {theme.TEXT_DIM if ok else theme.DANGER};"
        )
        detail_label.setWordWrap(False)
        col.addWidget(title_label)
        col.addWidget(detail_label)
        lay.addLayout(col, 1)
        right = QVBoxLayout()
        right.setSpacing(1)
        time_label = QLabel(time_text)
        time_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        time_label.setStyleSheet(f"font-size: 10px; color: {theme.TEXT_FAINT};")
        state_label = QLabel("DONE" if ok else "FAILED")
        state_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        state_label.setStyleSheet(
            f"font-size: 9px; font-weight: 700; letter-spacing: 1px; color: {theme.SUCCESS if ok else theme.DANGER};"
        )
        right.addWidget(time_label)
        right.addWidget(state_label)
        lay.addLayout(right)


class ActivityFeed(QListWidget):
    """Scrolling feed of recent actions with an empty-state message."""

    def __init__(self, max_items: int = 60, placeholder: str = "No actions yet.",
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("ActivityList")
        self.setSelectionMode(QListWidget.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        self.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSpacing(3)
        self._max_items = max_items
        self._placeholder = placeholder

    def add_row(self, glyph: str, title: str, detail: str, ok: bool = True,
                ts: Optional[float] = None) -> None:
        time_text = time.strftime("%H:%M:%S", time.localtime(ts if ts else time.time()))
        widget = ActivityItem(glyph, title, detail, time_text, ok)
        item = QListWidgetItem()
        item.setSizeHint(QSize(100, 54))
        self.insertItem(0, item)
        self.setItemWidget(item, widget)
        while self.count() > self._max_items:
            old = self.takeItem(self.count() - 1)
            if old is not None:
                old_widget = self.itemWidget(old)
                if old_widget is not None:
                    old_widget.deleteLater()
        self.scrollToTop()
        self.viewport().update()

    def clear_feed(self) -> None:
        self.clear()
        self.viewport().update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.count() == 0:
            p = QPainter(self.viewport())
            p.setPen(QColor(theme.TEXT_FAINT))
            font = QFont(theme.FONT_FAMILY)
            font.setPixelSize(12)
            p.setFont(font)
            rect = self.viewport().rect().adjusted(16, 16, -16, -16)
            p.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, self._placeholder)
            p.end()

