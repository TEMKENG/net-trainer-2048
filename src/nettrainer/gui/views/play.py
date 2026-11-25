"""Human play controls and 2D/3D view toggle helper (section 4.5, FR-HUM-01..06)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from nettrainer.gui.i18n import Translator


class HumanPlayControls(QWidget):
    """On-screen directional buttons and 3D/2D board toggle for human play."""

    move_clicked = Signal(int)
    move_requested = move_clicked
    view_mode_changed = Signal(bool)  # True = 2D board, False = 3D with network

    def __init__(
        self,
        translator: Translator | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tr = translator
        self._is_2d = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._btn_up = QPushButton("↑")
        self._btn_down = QPushButton("↓")
        self._btn_left = QPushButton("←")
        self._btn_right = QPushButton("→")

        self._btn_up.setToolTip("Move up (Up arrow or W)")
        self._btn_down.setToolTip("Move down (Down arrow or S)")
        self._btn_left.setToolTip("Move left (Left arrow or A)")
        self._btn_right.setToolTip("Move right (Right arrow or D)")

        self._btn_up.clicked.connect(lambda: self.move_clicked.emit(0))
        self._btn_down.clicked.connect(lambda: self.move_clicked.emit(1))
        self._btn_left.clicked.connect(lambda: self.move_clicked.emit(2))
        self._btn_right.clicked.connect(lambda: self.move_clicked.emit(3))

        self._toggle_view = QPushButton(
            translator.tr_text("2D board") if translator is not None else "2D board"
        )
        self._toggle_view.setToolTip("Switch between 3D network view and classic 2D board.")
        self._toggle_view.clicked.connect(self._toggle)

        for b in (self._btn_left, self._btn_up, self._btn_down, self._btn_right):
            layout.addWidget(b)
        layout.addStretch()
        layout.addWidget(self._toggle_view)

    def _toggle(self) -> None:
        self._is_2d = not self._is_2d
        self.retranslate()
        self.view_mode_changed.emit(self._is_2d)

    def set_2d_mode(self, is_2d: bool) -> None:
        self._is_2d = is_2d
        self.retranslate()

    def retranslate(self) -> None:
        key = "3D with network" if self._is_2d else "2D board"
        self._toggle_view.setText(self._tr.tr_text(key) if self._tr is not None else key)


HumanPlayBar = HumanPlayControls
