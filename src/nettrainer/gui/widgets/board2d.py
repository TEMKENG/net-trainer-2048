"""Classic 2D 2048 board widget (FR-HUM-03, FR-THM-04)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from nettrainer.gui.theme import TILE_COLORS


class Board2DWidget(QWidget):
    """Renders the 4x4 2048 board in the classic look across both light and dark themes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._board: list[int] = [0] * 16
        self._spawned_cell: int | None = None
        self.setMinimumSize(300, 300)

    def set_board(self, board: list[int], spawned_cell: int | None = None) -> None:
        """Update board values and trigger repaint."""
        self._board = list(board[:16]) + [0] * max(0, 16 - len(board))
        self._spawned_cell = spawned_cell
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        side = min(self.width(), self.height()) - 16
        x0 = (self.width() - side) / 2.0
        y0 = (self.height() - side) / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#BBADA0"))
        painter.drawRoundedRect(QRectF(x0, y0, side, side), 10.0, 10.0)

        gap = side * 0.03
        cell = (side - gap * 5.0) / 4.0

        for idx, val in enumerate(self._board):
            r, c = divmod(idx, 4)
            cx = x0 + gap + c * (cell + gap)
            cy = y0 + gap + r * (cell + gap)
            bg_hex, fg_hex = TILE_COLORS.get(val, ("#3C3A32", "#F9F6F2"))
            painter.setBrush(QColor(bg_hex))
            painter.drawRoundedRect(QRectF(cx, cy, cell, cell), 6.0, 6.0)

            if val > 0:
                font = QFont("Segoe UI", max(10, int(cell * (0.34 if val < 1000 else 0.25))))
                font.setBold(True)
                painter.setFont(font)
                painter.setPen(QColor(fg_hex))
                painter.drawText(
                    QRectF(cx, cy, cell, cell),
                    Qt.AlignmentFlag.AlignCenter,
                    str(val),
                )
                painter.setPen(Qt.PenStyle.NoPen)
