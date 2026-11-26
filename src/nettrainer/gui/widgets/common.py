"""Shared custom-painted UI components for the instrument-panel design language.

All components take their colours from theme tokens (no literals) and only call
``update()`` when data changes, so no handler ever triggers a synchronous repaint
(a ``QProgressBar.setValue`` previously repainted the 3D view inside ``on_move``).
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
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
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from nettrainer.gui.theme import (
    FONT_BASE,
    FONT_FAMILY_QT,
    FONT_LG,
    FONT_SM,
    FONT_XS,
    LIGHT_TOKENS,
    qcolor,
    tile_colors,
)


def ui_font(size: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return the UI font at ``size`` px with tabular-friendly hinting."""
    f = QFont(FONT_FAMILY_QT)
    f.setPixelSize(size)
    f.setWeight(weight)
    return f


# ── Icons ────────────────────────────────────────────────────────────────────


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


# ── Small building blocks ────────────────────────────────────────────────────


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
        super().__init__(parent)
        self._text = text
        self._color = LIGHT_TOKENS["status_off"]
        self._text_color = LIGHT_TOKENS["text_muted"]
        self._bold = False
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_state(self, text: str, color_hex: str, text_color_hex: str | None = None) -> None:
        changed = (text, color_hex) != (self._text, self._color)
        self._text = text
        self._color = color_hex
        if text_color_hex is not None:
            self._text_color = text_color_hex
        if changed:
            self.updateGeometry()
            self.update()

    def set_bold(self, bold: bool) -> None:
        self._bold = bold

    def text(self) -> str:
        return self._text

    def sizeHint(self) -> QSize:
        fm = QFontMetricsF(ui_font(FONT_SM, QFont.Weight.DemiBold))
        return QSize(int(fm.horizontalAdvance(self._text) + 22), 22)

    def paintEvent(self, _e: QPaintEvent) -> None:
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
        super().__init__(parent)
        self._value = 0
        self._label = label
        self._highlight = False
        self._tokens = dict(LIGHT_TOKENS)
        self.setFixedSize(58, 44)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_label(self, label: str) -> None:
        self._label = label
        self.update()

    def set_value(self, value: int, highlight: bool = False) -> None:
        if (value, highlight) == (self._value, self._highlight):
            return
        self._value = value
        self._highlight = highlight
        self.update()

    @property
    def value(self) -> int:
        return self._value

    def paintEvent(self, _e: QPaintEvent) -> None:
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


class KpiTile(QWidget):
    """Large tabular number with a small caption, plus an optional delta/qualifier."""

    def __init__(self, caption_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.value_lbl = caption("–", "kpi")
        self.caption_lbl = caption(caption_text, "caption")
        lay.addWidget(self.value_lbl)
        lay.addWidget(self.caption_lbl)

    def set_value(self, text: str) -> None:
        if self.value_lbl.text() != text:
            self.value_lbl.setText(text)

    def set_caption(self, text: str) -> None:
        self.caption_lbl.setText(text)


# ── Probability bars (Last decision) ────────────────────────────────────────


class ProbabilityBars(QWidget):
    """Four move rows: blue fill = network probability, orange marker = chosen move,
    green ring = teacher move, hatched = illegal. Shape cues back up every colour."""

    ROW_H = 26

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = dict(LIGHT_TOKENS)
        self._labels = ["Up", "Down", "Left", "Right"]
        self._arrows = ["↑", "↓", "←", "→"]
        self._probs = [0.25, 0.25, 0.25, 0.25]
        self._valid = [True, True, True, True]
        self._net_move: int | None = None
        self._teacher_move: int | None = None
        self._agree: bool | None = None
        self.setMinimumHeight(self.ROW_H * 4 + 4)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(300, self.ROW_H * 4 + 4)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_labels(self, labels: list[str]) -> None:
        self._labels = list(labels)
        self.update()

    def set_values(
        self,
        probs: list[float],
        valid: list[bool],
        net_move: int | None,
        teacher_move: int | None,
        agree: bool | None,
    ) -> None:
        self._probs = [float(p) for p in probs[:4]] + [0.0] * max(0, 4 - len(probs))
        self._valid = [bool(v) for v in valid[:4]] + [True] * max(0, 4 - len(valid))
        self._net_move = net_move
        self._teacher_move = teacher_move
        self._agree = agree
        self.update()

    @property
    def state(self) -> dict[str, object]:
        return {
            "probs": list(self._probs),
            "net_move": self._net_move,
            "teacher_move": self._teacher_move,
        }

    def paintEvent(self, _e: QPaintEvent) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        label_w, pct_w, gap = 74.0, 46.0, 8.0
        bar_x = label_w + gap
        bar_w = max(10.0, w - bar_x - pct_w - gap)
        normal = ui_font(FONT_BASE)
        bold = ui_font(FONT_BASE, QFont.Weight.DemiBold)
        hatch = QBrush(qcolor(t["accent_inactive"], 140), Qt.BrushStyle.BDiagPattern)
        for i in range(4):
            y = i * self.ROW_H + 2
            cy = y + self.ROW_H / 2
            chosen = i == self._net_move
            is_teacher = i == self._teacher_move
            valid = self._valid[i]
            prob = max(0.0, min(1.0, self._probs[i]))

            if chosen:  # orange marker = network's chosen move (decision path)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(t["accent_path"]))
                p.drawRoundedRect(QRectF(0, cy - 8, 3, 16), 1.5, 1.5)
            p.setFont(bold if chosen else normal)
            p.setPen(QColor(t["text"] if valid else t["text_faint"]))
            p.drawText(
                QRectF(10, y, label_w - 10, self.ROW_H),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                f"{self._arrows[i]}  {self._labels[i]}",
            )
            track = QRectF(bar_x, cy - 5, bar_w, 10)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t["surface_alt"]))
            p.drawRoundedRect(track, 5, 5)
            if not valid:
                p.setBrush(hatch)
                p.drawRoundedRect(track, 5, 5)
            elif prob > 0:
                fill = QRectF(bar_x, cy - 5, max(4.0, bar_w * prob), 10)
                col = QColor(
                    t["accent_fix"] if (chosen and self._agree is False) else t["accent_network"]
                )
                if not chosen:
                    col.setAlpha(150)
                p.setBrush(col)
                p.drawRoundedRect(fill, 5, 5)
            if is_teacher:  # green ring at the end of the bar = teacher's answer
                rx = bar_x + bar_w * (prob if valid else 0.0)
                rx = min(max(rx, bar_x + 6), bar_x + bar_w - 6)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(t["accent_teacher"]), 2.2))
                p.drawEllipse(QPointF(rx, cy), 7, 7)
            p.setPen(QColor(t["text"] if valid else t["text_faint"]))
            p.setFont(bold if chosen else normal)
            p.drawText(
                QRectF(w - pct_w, y, pct_w, self.ROW_H),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{round(prob * 100)}%",
            )


# ── Legend ──────────────────────────────────────────────────────────────────


class LegendWidget(QWidget):
    """Paints the real semantic marks (size, line weight, ring, cross) with labels."""

    KEYS = ("activity", "path", "teacher", "correction", "inactive")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = dict(LIGHT_TOKENS)
        self._labels = {
            "activity": "Network activity & prediction",
            "path": "Decision path",
            "teacher": "Teacher",
            "correction": "Correction",
            "inactive": "Inactive",
        }
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_labels(self, labels: dict[str, str]) -> None:
        self._labels.update(labels)
        self.update()

    def paintEvent(self, _e: QPaintEvent) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(ui_font(FONT_SM))
        fm = QFontMetricsF(p.font())
        x = 4.0
        cy = self.height() / 2
        for key in self.KEYS:
            mark_w = 22.0
            if key == "activity":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(t["accent_network"]))
                p.drawEllipse(QPointF(x + 5, cy), 3, 3)
                p.drawEllipse(QPointF(x + 15, cy), 5.5, 5.5)
            elif key == "path":
                p.setPen(
                    QPen(
                        QColor(t["accent_path"]),
                        3.0,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                    )
                )
                p.drawLine(QPointF(x + 1, cy + 4), QPointF(x + 20, cy - 4))
            elif key == "teacher":
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(t["accent_teacher"]), 2.2))
                p.drawEllipse(QPointF(x + 10, cy), 6, 6)
            elif key == "correction":
                p.setPen(
                    QPen(
                        QColor(t["accent_fix"]), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap
                    )
                )
                p.drawLine(QPointF(x + 5, cy - 5), QPointF(x + 15, cy + 5))
                p.drawLine(QPointF(x + 15, cy - 5), QPointF(x + 5, cy + 5))
            else:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(t["accent_inactive"]))
                p.drawEllipse(QPointF(x + 10, cy), 2.5, 2.5)
            x += mark_w + 4
            label = self._labels.get(key, key)
            p.setPen(QColor(t["text_muted"]))
            p.drawText(QPointF(x, cy + fm.ascent() / 2 - 1), label)
            x += fm.horizontalAdvance(label) + 18
        self.setMinimumWidth(int(x))


# ── Sparkline / Mini bars for KPI-ish data ──────────────────────────────────


class SegmentedBars(QWidget):
    """Horizontal labelled bars (0..1) used for ladders and category scores."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = dict(LIGHT_TOKENS)
        self._rows: list[tuple[str, float, str, str]] = []  # label, value, text, token
        self._empty_text = ""
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        self.update()

    def set_rows(self, rows: list[tuple[str, float, str, str]]) -> None:
        self._rows = list(rows)
        self.setFixedHeight(max(24, 22 * len(rows) + 4))
        self.update()

    def paintEvent(self, _e: QPaintEvent) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(ui_font(FONT_SM))
        if not self._rows:
            p.setPen(QColor(t["text_muted"]))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter, self._empty_text)
            return
        fm = QFontMetricsF(p.font())
        widest = max((fm.horizontalAdvance(r[0]) for r in self._rows), default=60.0)
        label_w = min(max(70.0, widest + 12), self.width() * 0.45)
        val_w = 64.0
        bar_w = max(10.0, self.width() - label_w - val_w - 12)
        for i, (label, value, text, token) in enumerate(self._rows):
            y = 2 + i * 22
            p.setPen(QColor(t["text"]))
            p.drawText(QRectF(0, y, label_w, 20), Qt.AlignmentFlag.AlignVCenter, label)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t["surface_alt"]))
            p.drawRoundedRect(QRectF(label_w, y + 6, bar_w, 8), 4, 4)
            p.setBrush(QColor(t.get(token, t["accent_network"])))
            p.drawRoundedRect(
                QRectF(label_w, y + 6, max(3.0, bar_w * max(0.0, min(1.0, value))), 8), 4, 4
            )
            p.setPen(QColor(t["text_muted"]))
            p.drawText(
                QRectF(self.width() - val_w, y, val_w, 20),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                text,
            )


class Card(QFrame):
    """Rounded surface with an optional section title row and a body layout."""

    def __init__(self, title: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 14)
        outer.setSpacing(10)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        self.title_lbl = caption(title, "section")
        self.header.addWidget(self.title_lbl)
        self.header.addStretch()
        outer.addLayout(self.header)
        if not title:
            self.title_lbl.setVisible(False)
        self.body = QVBoxLayout()
        self.body.setSpacing(8)
        outer.addLayout(self.body)

    def set_title(self, title: str) -> None:
        self.title_lbl.setText(title)
        self.title_lbl.setVisible(bool(title))


__all__ = [
    "FONT_LG",
    "Card",
    "KpiTile",
    "LegendWidget",
    "ProbabilityBars",
    "SegmentedBars",
    "StatusDot",
    "TileBadge",
    "caption",
    "divider",
    "make_icon",
    "ui_font",
]
