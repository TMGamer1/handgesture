"""Visual language for Palm Control: palette, Qt palette and stylesheet."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPalette, QPixmap
from PySide6.QtCore import Qt, QRectF

BG = "#0B0F17"
BG_DEEP = "#080B12"
SURFACE = "#121A2A"
SURFACE_2 = "#18233A"
SURFACE_3 = "#1F2C46"
BORDER = "#22304A"
BORDER_SOFT = "#1A2438"
TEXT = "#E9EFFA"
TEXT_DIM = "#93A2BC"
TEXT_FAINT = "#5F6F8A"
ACCENT = "#6C8CFF"
ACCENT_BRIGHT = "#8AA4FF"
ACCENT_DEEP = "#4C63D9"
CYAN = "#22D3EE"
SUCCESS = "#34D399"
WARNING = "#FBBF24"
DANGER = "#F87171"

FONT_FAMILY = "Segoe UI"

STYLESHEET = f"""
* {{
    font-family: "{FONT_FAMILY}", "Inter", sans-serif;
    outline: none;
}}
QMainWindow, QWidget#Root {{
    background: {BG};
}}
QWidget#ContentArea {{
    background: {BG};
}}
QFrame#Sidebar {{
    background: {BG_DEEP};
    border-right: 1px solid {BORDER_SOFT};
}}
QLabel {{
    color: {TEXT};
    background: transparent;
}}
QLabel#BrandTitle {{
    font-size: 15px;
    font-weight: 800;
    letter-spacing: 1px;
    color: {TEXT};
}}
QLabel#BrandSub {{
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 3px;
    color: {CYAN};
}}
QLabel#BrandVersion {{
    font-size: 10px;
    color: {TEXT_FAINT};
}}
QPushButton#NavButton {{
    text-align: left;
    padding: 11px 14px;
    border-radius: 10px;
    border: 1px solid transparent;
    background: transparent;
    color: {TEXT_DIM};
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#NavButton:hover {{
    background: {SURFACE};
    color: {TEXT};
}}
QPushButton#NavButton:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 rgba(108,140,255,0.22), stop:1 rgba(34,211,238,0.06));
    border: 1px solid rgba(108,140,255,0.45);
    color: #FFFFFF;
}}
QLabel#PageTitle {{
    font-size: 24px;
    font-weight: 700;
    color: #FFFFFF;
}}
QLabel#PageSubtitle {{
    font-size: 12px;
    color: {TEXT_DIM};
}}
QFrame#Card, QFrame#RowCard {{
    background: {SURFACE};
    border: 1px solid {BORDER_SOFT};
    border-radius: 14px;
}}
QFrame#RowCard:hover {{
    border: 1px solid {BORDER};
    background: #141E30;
}}
QLabel#CardTitle {{
    font-size: 13px;
    font-weight: 700;
    color: {TEXT};
}}
QLabel#CardHint {{
    font-size: 11px;
    color: {TEXT_DIM};
}}
QLabel#SectionLabel {{
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    color: {TEXT_FAINT};
}}
QLabel#StatTitle {{
    font-size: 11px;
    font-weight: 600;
    color: {TEXT_DIM};
}}
QLabel#StatValue {{
    font-size: 21px;
    font-weight: 700;
    color: #FFFFFF;
}}
QLabel#StatHint {{
    font-size: 11px;
    color: {TEXT_FAINT};
}}
QLabel#ValueAccent {{
    font-size: 12px;
    font-weight: 700;
    color: {ACCENT_BRIGHT};
}}
QLabel#FormLabel {{
    font-size: 12px;
    font-weight: 600;
    color: {TEXT};
}}
QLabel#FormHint {{
    font-size: 11px;
    color: {TEXT_FAINT};
}}
QLabel#GlyphBadge {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 10px;
    font-size: 18px;
}}
QPushButton#PrimaryButton {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {ACCENT}, stop:1 #5A7BFF);
    color: #FFFFFF;
    border: none;
    border-radius: 11px;
    padding: 11px 22px;
    font-size: 13px;
    font-weight: 700;
}}
QPushButton#PrimaryButton:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {ACCENT_BRIGHT}, stop:1 {ACCENT});
}}
QPushButton#PrimaryButton:pressed {{
    background: {ACCENT_DEEP};
}}
QPushButton#PrimaryButton[mode="stop"] {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #F87171, stop:1 #EF4444);
}}
QPushButton#PrimaryButton[mode="stop"]:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FCA5A5, stop:1 #F87171);
}}
QPushButton#GhostButton {{
    background: transparent;
    border: 1px solid {BORDER};
    border-radius: 9px;
    padding: 8px 14px;
    color: {TEXT_DIM};
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#GhostButton:hover {{
    border-color: {ACCENT};
    color: {TEXT};
    background: rgba(108,140,255,0.08);
}}
QPushButton#GhostButton:pressed {{
    background: rgba(108,140,255,0.18);
}}
QLabel#StatusPill {{
    border-radius: 13px;
    padding: 6px 14px;
    font-size: 11px;
    font-weight: 700;
    background: {SURFACE};
    border: 1px solid {BORDER};
    color: {TEXT_DIM};
}}
QLabel#StatusPill[state="running"] {{
    background: rgba(52,211,153,0.10);
    border: 1px solid rgba(52,211,153,0.45);
    color: {SUCCESS};
}}
QLabel#StatusPill[state="starting"] {{
    background: rgba(251,191,36,0.10);
    border: 1px solid rgba(251,191,36,0.45);
    color: {WARNING};
}}
QLabel#StatusPill[state="error"] {{
    background: rgba(248,113,113,0.10);
    border: 1px solid rgba(248,113,113,0.45);
    color: {DANGER};
}}
QComboBox, QSpinBox {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 6px 10px;
    min-height: 18px;
    color: {TEXT};
    font-size: 12px;
    selection-background-color: {ACCENT};
}}
QComboBox:hover, QSpinBox:hover {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT_DEEP};
    selection-color: #FFFFFF;
    color: {TEXT};
    outline: none;
    padding: 4px;
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: {SURFACE_3};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT}, stop:1 {CYAN});
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
    background: #FFFFFF;
    border: 3px solid {ACCENT};
}}
QSlider::handle:horizontal:hover {{
    border-color: {CYAN};
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {SURFACE_3};
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: {ACCENT_DEEP};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QListWidget#ActivityList {{
    background: transparent;
    border: none;
    outline: none;
}}
QListWidget#ActivityList::item {{
    border: none;
    margin: 0px;
    padding: 0px;
}}
QToolTip {{
    background: {SURFACE_3};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px;
}}
"""


def apply_palette(app) -> None:
    """Fusion + dark palette so native arrows and scrollbars match the theme."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(BG))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor(SURFACE))
    palette.setColor(QPalette.AlternateBase, QColor(SURFACE_2))
    palette.setColor(QPalette.ToolTipBase, QColor(SURFACE_3))
    palette.setColor(QPalette.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.Button, QColor(SURFACE_2))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.BrightText, QColor("#FFFFFF"))
    palette.setColor(QPalette.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.PlaceholderText, QColor(TEXT_FAINT))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor(TEXT_FAINT))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(TEXT_FAINT))
    app.setPalette(palette)
    app.setFont(QFont(FONT_FAMILY, 10))


def make_app_icon() -> QIcon:
    """Procedurally drawn app icon (no external asset needed)."""
    pix = QPixmap(128, 128)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    grad = QLinearGradient(0, 0, 128, 128)
    grad.setColorAt(0.0, QColor(ACCENT))
    grad.setColorAt(1.0, QColor(CYAN))
    p.setBrush(grad)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(8, 8, 112, 112), 28, 28)
    p.setPen(QColor("#0B0F17"))
    font = QFont(FONT_FAMILY, 44)
    font.setBold(True)
    p.setFont(font)
    p.drawText(QRectF(8, 4, 112, 116), Qt.AlignCenter, "P")
    p.end()
    return QIcon(pix)
