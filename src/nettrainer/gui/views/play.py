"""Human play controls (section 4.5, FR-HUM-01..06)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from nettrainer.gui.i18n import Translator
from nettrainer.gui.widgets.common import caption

_KEYS = (
    ("↑", 0, "Move up (Up arrow or W)"),
    ("↓", 1, "Move down (Down arrow or S)"),
    ("←", 2, "Move left (Left arrow or A)"),
    ("→", 3, "Move right (Right arrow or D)"),
)


class HumanPlayControls(QWidget):
    """On-screen direction buttons shown while the human is the teacher."""

    move_clicked = Signal(int)
    move_requested = move_clicked
    view_mode_changed = Signal(bool)  # True = 2D board, False = 3D with network

    def __init__(
        self,
        translator: Translator | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Create the four arrow direction buttons and hint label."""
        super().__init__(parent)
        self._tr = translator
        self._is_2d = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._hint = caption("", "muted")
        layout.addWidget(self._hint)
        layout.addStretch()
        self._buttons: list[tuple[QPushButton, str]] = []
        for symbol, direction, tip in (_KEYS[2], _KEYS[0], _KEYS[1], _KEYS[3]):
            btn = QPushButton(symbol)
            btn.setFixedWidth(44)
            btn.clicked.connect(lambda _c=False, d=direction: self.move_clicked.emit(d))
            layout.addWidget(btn)
            self._buttons.append((btn, tip))
        self.retranslate()

    def _t(self, key: str) -> str:
        """Translate ``key`` if a translator is attached, else return it unchanged."""
        return self._tr.tr_text(key) if self._tr is not None else key

    def set_2d_mode(self, is_2d: bool) -> None:
        """Record whether the board is currently displayed in 2D mode."""
        self._is_2d = is_2d

    def retranslate(self) -> None:
        """Refresh hint label text and button tooltips for the active language."""
        self._hint.setText(self._t("Your move: arrow keys, WASD or the buttons."))
        for btn, tip in self._buttons:
            btn.setToolTip(self._t(tip))


HumanPlayBar = HumanPlayControls
