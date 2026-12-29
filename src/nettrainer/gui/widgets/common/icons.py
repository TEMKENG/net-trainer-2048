"""Vector icons, fonts, dividers, status dots, and tile badges."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QIcon,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QWidget

from nettrainer.gui.theme import (
    FONT_FAMILY_QT,
    FONT_SM,
    FONT_XS,
    LIGHT_TOKENS,
    tile_colors,
)


def ui_font(size: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return the UI font at ``size`` px with tabular-friendly hinting."""
    f = QFont(FONT_FAMILY_QT)
    f.setPixelSize(size)
    f.setWeight(weight)
    return f


def _icon_path(name: str, s: float) -> tuple[QPainterPath, bool]:
    """Return ``(path, filled)`` for a named line icon drawn in an ``s``×``s`` box."""
    p = QPainterPath()
    c = s / 2.0
    if name == "play":
        p.moveTo(s * 0.32, s * 0.22)
        p.lineTo(s * 0.78, s * 0.5)
        p.lineTo(s * 0.32, s * 0.78)
        p.closeSubpath()
        return p, True
    if name == "pause":
        p.addRoundedRect(QRectF(s * 0.28, s * 0.22, s * 0.14, s * 0.56), 1.5, 1.5)
        p.addRoundedRect(QRectF(s * 0.58, s * 0.22, s * 0.14, s * 0.56), 1.5, 1.5)
        return p, True
    if name == "step":
        p.moveTo(s * 0.26, s * 0.24)
        p.lineTo(s * 0.62, s * 0.5)
        p.lineTo(s * 0.26, s * 0.76)
        p.closeSubpath()
        p.addRoundedRect(QRectF(s * 0.66, s * 0.24, s * 0.1, s * 0.52), 1.5, 1.5)
        return p, True
    if name == "gear":
        outer, inner, teeth = s * 0.42, s * 0.3, 8
        for i in range(teeth * 2):
            ang = math.pi * i / teeth
            r = outer if i % 2 == 0 else inner
            pt = QPointF(c + r * math.cos(ang), c + r * math.sin(ang))
            if i == 0:
                p.moveTo(pt)
            else:
                p.lineTo(pt)
        p.closeSubpath()
        p.addEllipse(QPointF(c, c), s * 0.13, s * 0.13)
        return p, False
    if name == "help":
        p.addEllipse(QPointF(c, c), s * 0.4, s * 0.4)
        p.moveTo(s * 0.38, s * 0.38)
        p.cubicTo(s * 0.38, s * 0.22, s * 0.64, s * 0.22, s * 0.62, s * 0.4)
        p.cubicTo(s * 0.6, s * 0.52, s * 0.5, s * 0.5, s * 0.5, s * 0.6)
        p.addEllipse(QPointF(c, s * 0.72), 0.6, 0.6)
        return p, False
    if name == "reset":
        p.arcMoveTo(QRectF(s * 0.2, s * 0.2, s * 0.6, s * 0.6), 60)
        p.arcTo(QRectF(s * 0.2, s * 0.2, s * 0.6, s * 0.6), 60, 300)
        p.moveTo(s * 0.66, s * 0.14)
        p.lineTo(s * 0.68, s * 0.28)
        p.lineTo(s * 0.54, s * 0.3)
        return p, False
    if name == "cube":
        p.moveTo(c, s * 0.16)
        p.lineTo(s * 0.82, s * 0.32)
        p.lineTo(s * 0.82, s * 0.68)
        p.lineTo(c, s * 0.84)
        p.lineTo(s * 0.18, s * 0.68)
        p.lineTo(s * 0.18, s * 0.32)
        p.closeSubpath()
        p.moveTo(s * 0.18, s * 0.32)
        p.lineTo(c, s * 0.48)
        p.lineTo(s * 0.82, s * 0.32)
        p.moveTo(c, s * 0.48)
        p.lineTo(c, s * 0.84)
        return p, False
    if name == "grid":
        for r in range(2):
            for col in range(2):
                p.addRoundedRect(
                    QRectF(s * (0.18 + 0.34 * col), s * (0.18 + 0.34 * r), s * 0.28, s * 0.28),
                    2,
                    2,
                )
        return p, False
    raise ValueError(f"unknown icon {name!r}")


def make_icon(name: str, color_hex: str, size: int = 18) -> QIcon:
    """Render a crisp vector line icon in ``color_hex`` (2× pixel ratio)."""
    scale = 2
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(scale, scale)
    path, filled = _icon_path(name, float(size))
    col = QColor(color_hex)
    if filled:
        painter.fillPath(path, col)
    else:
        pen = QPen(col, 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.strokePath(path, pen)
    painter.end()
    pm.setDevicePixelRatio(scale)
    return QIcon(pm)


def caption(text: str = "", role: str = "caption") -> QLabel:
    """Return a ``QLabel`` styled by role (caption, section, title, muted, kpi)."""
    lbl = QLabel(text)
    lbl.setProperty("role", role)
    return lbl


def divider(vertical: bool = True) -> QFrame:
    """Return a 1 px hairline divider."""
    line = QFrame()
    line.setProperty("divider", True)
    if vertical:
        line.setFixedWidth(1)
        line.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
    else:
        line.setFixedHeight(1)
        line.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return line


class StatusDot(QWidget):
    """Coloured dot + text. The text always carries the meaning (colour is a 2nd cue)."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        """Initialize a status dot with optional label text."""
        super().__init__(parent)
        self._text = text
        self._color = LIGHT_TOKENS["status_off"]
        self._text_color = LIGHT_TOKENS["text_muted"]
        self._bold = False
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_state(self, text: str, color_hex: str, text_color_hex: str | None = None) -> None:
        """Update label text and dot colour, repainting only when changed."""
        changed = (text, color_hex) != (self._text, self._color)
        self._text = text
        self._color = color_hex
        if text_color_hex is not None:
            self._text_color = text_color_hex
        if changed:
            self.updateGeometry()
            self.update()

    def set_bold(self, bold: bool) -> None:
        """Toggle semi-bold weight for the status text."""
        self._bold = bold

    def text(self) -> str:
        """Return the current status text."""
        return self._text

    def sizeHint(self) -> QSize:
        """Compute preferred width covering dot padding and label text."""
        fm = QFontMetricsF(ui_font(FONT_SM, QFont.Weight.DemiBold))
        return QSize(int(fm.horizontalAdvance(self._text) + 22), 22)

    def paintEvent(self, _e: QPaintEvent) -> None:
        """Draw the circular indicator dot followed by its text label."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = self.height()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self._color))
        p.drawEllipse(QPointF(7, h / 2), 4, 4)
        p.setPen(QColor(self._text_color))
        p.setFont(ui_font(FONT_SM, QFont.Weight.DemiBold if self._bold else QFont.Weight.Normal))
        p.drawText(
            QRectF(16, 0, self.width() - 16, h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._text,
        )


class TileBadge(QWidget):
    """A classic 2048 tile badge with caption below; outlined when highlighted."""

    def __init__(self, label: str = "", parent: QWidget | None = None) -> None:
        """Initialize a fixed-size tile badge with its caption below."""
        super().__init__(parent)
        self._value = 0
        self._label = label
        self._highlight = False
        self._tokens = dict(LIGHT_TOKENS)
        self.setFixedSize(58, 44)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Update theme colour ``tokens`` and schedule a repaint."""
        self._tokens = dict(tokens)
        self.update()

    def set_label(self, label: str) -> None:
        """Set the caption text displayed under the tile value."""
        self._label = label
        self.update()

    def set_value(self, value: int, highlight: bool = False) -> None:
        """Update tile value and highlight border, skipping unchanged repaints."""
        if (value, highlight) == (self._value, self._highlight):
            return
        self._value = value
        self._highlight = highlight
        self.update()

    @property
    def value(self) -> int:
        """Current numeric tile value (0 when empty)."""
        return self._value

    def paintEvent(self, _e: QPaintEvent) -> None:
        """Draw the classic coloured tile rectangle, value, and caption."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg, fg = tile_colors(self._value)
        if self._value == 0:
            bg, fg = self._tokens["surface_alt"], self._tokens["text_faint"]
        rect = QRectF(9, 1, self.width() - 18, 26)
        p.setBrush(QColor(bg))
        p.setPen(
            QPen(QColor(self._tokens["accent_path"]), 2.0) if self._highlight else Qt.PenStyle.NoPen
        )
        p.drawRoundedRect(rect, 5, 5)
        p.setPen(QColor(fg))
        p.setFont(ui_font(FONT_SM if self._value < 10000 else FONT_XS, QFont.Weight.Bold))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(self._value) if self._value else "–")
        p.setPen(QColor(self._tokens["text_muted"]))
        p.setFont(ui_font(FONT_XS))
        p.drawText(QRectF(0, 28, self.width(), 16), Qt.AlignmentFlag.AlignCenter, self._label)
