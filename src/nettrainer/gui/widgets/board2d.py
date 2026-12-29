"""Classic 2D 2048 board widget (FR-HUM-03, FR-THM-04)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from nettrainer.gui.theme import FONT_FAMILY_QT, LIGHT_TOKENS, tile_colors


class Board2DWidget(QWidget):
    """Renders the 4x4 board in the classic look in both themes; marks the new tile."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize an empty 4x4 board with cached tile fonts."""
        super().__init__(parent)
        self._board: list[int] = [0] * 16
        self._spawned_cell: int | None = None
        self._tokens = dict(LIGHT_TOKENS)
        self._fonts: dict[int, QFont] = {}
        self.setMinimumSize(300, 300)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Apply updated theme ``tokens`` and repaint the board."""
        self._tokens = dict(tokens)
        self.update()

    def set_board(self, board: list[int], spawned_cell: int | None = None) -> None:
        """Update board values and schedule a repaint."""
        self._board = list(board[:16]) + [0] * max(0, 16 - len(board))
        self._spawned_cell = spawned_cell
        self.update()

    def _font(self, px: int) -> QFont:
        """Return a cached bold tile font sized to ``px`` pixels."""
        f = self._fonts.get(px)
        if f is None:
            f = QFont(FONT_FAMILY_QT)
            f.setPixelSize(px)
            f.setBold(True)
            self._fonts[px] = f
        return f

    def paintEvent(self, _event: QPaintEvent) -> None:
        """Paint the rounded board frame, classic 2048 tiles, and spawned-tile outline."""
        t = self._tokens
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        side = min(self.width(), self.height()) - 32
        x0 = (self.width() - side) / 2.0
        y0 = (self.height() - side) / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t["board_bg"]))
        painter.drawRoundedRect(QRectF(x0, y0, side, side), 12.0, 12.0)

        gap = side * 0.03
        cell = (side - gap * 5.0) / 4.0

        for idx, val in enumerate(self._board):
            r, c = divmod(idx, 4)
            cx = x0 + gap + c * (cell + gap)
            cy = y0 + gap + r * (cell + gap)
            bg_hex, fg_hex = tile_colors(val)
            painter.setBrush(QColor(bg_hex))
            painter.setPen(
                QPen(QColor(t["accent_network"]), 3.0)
                if idx == self._spawned_cell and val > 0
                else Qt.PenStyle.NoPen
            )
            painter.drawRoundedRect(QRectF(cx, cy, cell, cell), 7.0, 7.0)

            if val > 0:
                digits = len(str(val))
                scale = (
                    0.42 if digits <= 2 else 0.34 if digits == 3 else 0.27 if digits == 4 else 0.22
                )
                painter.setFont(self._font(max(10, int(cell * scale))))
                painter.setPen(QColor(fg_hex))
                painter.drawText(QRectF(cx, cy, cell, cell), Qt.AlignmentFlag.AlignCenter, str(val))
