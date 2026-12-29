"""KPI tiles, probability bars, legend, segmented bars, and card container."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from nettrainer.gui.theme import FONT_BASE, FONT_SM, LIGHT_TOKENS, qcolor
from nettrainer.gui.widgets.common.icons import caption, ui_font


class KpiTile(QWidget):
    """Large tabular number with a small caption, plus an optional delta/qualifier."""

    def __init__(self, caption_text: str, parent: QWidget | None = None) -> None:
        """Stack a large KPI value label above its muted caption."""
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.value_lbl = caption("–", "kpi")
        self.caption_lbl = caption(caption_text, "caption")
        lay.addWidget(self.value_lbl)
        lay.addWidget(self.caption_lbl)

    def set_value(self, text: str) -> None:
        """Update the KPI number text only when it differs."""
        if self.value_lbl.text() != text:
            self.value_lbl.setText(text)

    def set_caption(self, text: str) -> None:
        """Update the small caption shown beneath the KPI value."""
        self.caption_lbl.setText(text)


class ProbabilityBars(QWidget):
    """Four move rows: blue fill = network probability, orange marker = chosen move,
    green ring = teacher move, hatched = illegal."""

    ROW_H = 26

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize four uniform direction probability bars."""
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
        """Return preferred size covering all four fixed-height rows."""
        return QSize(300, self.ROW_H * 4 + 4)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Apply theme colour ``tokens`` and repaint the bars."""
        self._tokens = dict(tokens)
        self.update()

    def set_labels(self, labels: list[str]) -> None:
        """Update the translated names for the four move directions."""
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
        """Update probabilities, legality flags, chosen moves, and repaint."""
        self._probs = [float(p) for p in probs[:4]] + [0.0] * max(0, 4 - len(probs))
        self._valid = [bool(v) for v in valid[:4]] + [True] * max(0, 4 - len(valid))
        self._net_move = net_move
        self._teacher_move = teacher_move
        self._agree = agree
        self.update()

    @property
    def state(self) -> dict[str, object]:
        """Snapshot of probabilities and selected moves for testing."""
        return {
            "probs": list(self._probs),
            "net_move": self._net_move,
            "teacher_move": self._teacher_move,
        }

    def paintEvent(self, _e: QPaintEvent) -> None:
        """Draw probability bars, legality hatching, orange marker, and teacher ring."""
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

            if chosen:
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
            if is_teacher:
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


class LegendWidget(QWidget):
    """Paints the real semantic marks (size, line weight, ring, cross) with labels."""

    KEYS = ("activity", "path", "teacher", "correction", "inactive")

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the fixed-height semantic legend bar with default labels."""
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
        """Update theme colour ``tokens`` and repaint legend marks."""
        self._tokens = dict(tokens)
        self.update()

    def set_labels(self, labels: dict[str, str]) -> None:
        """Replace translated text labels for legend keys."""
        self._labels.update(labels)
        self.update()

    def paintEvent(self, _e: QPaintEvent) -> None:
        """Paint each semantic mark beside its label and update minimum width."""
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


class SegmentedBars(QWidget):
    """Horizontal labelled bars (0..1) used for ladders and category scores."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize an empty segmented horizontal bar list."""
        super().__init__(parent)
        self._tokens = dict(LIGHT_TOKENS)
        self._rows: list[tuple[str, float, str, str]] = []
        self._empty_text = ""
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Update theme colour ``tokens`` and schedule a repaint."""
        self._tokens = dict(tokens)
        self.update()

    def set_empty_text(self, text: str) -> None:
        """Set placeholder text shown when no rows are populated."""
        self._empty_text = text
        self.update()

    def set_rows(self, rows: list[tuple[str, float, str, str]]) -> None:
        """Replace bar rows ``(label, value, text, token)`` and adjust widget height."""
        self._rows = list(rows)
        self.setFixedHeight(max(24, 22 * len(rows) + 4))
        self.update()

    def paintEvent(self, _e: QPaintEvent) -> None:
        """Draw labelled horizontal bars or empty-state placeholder text."""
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
        """Build a rounded card container with header row and inner body layout."""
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
        """Update the card section header and hide it when empty."""
        self.title_lbl.setText(title)
        self.title_lbl.setVisible(bool(title))
