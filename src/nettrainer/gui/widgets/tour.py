"""First-start 5-step guided tour and built-in User Guide viewer (section 10.5)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from nettrainer.gui.i18n import Translator
from nettrainer.gui.resources import gui_asset_path

HELP_DIR = gui_asset_path("help")

TOUR_STEPS: list[tuple[str, str]] = [
    (
        "1 / 5 · Two tabs",
        "Use Live training to watch one network learn move by move. Use Experiments to compare many settings side by side.",
    ),
    (
        "2 / 5 · Network view",
        "The 3D tower shows the 2048 board at the bottom, the neural network in the middle, and four move arrows at the top. Drag to rotate, scroll to zoom, double-click to reset.",
    ),
    (
        "3 / 5 · Fixed colours",
        "Blue is network activity, orange is the decision path, green is the teacher's move, and red is the correction after a miss.",
    ),
    (
        "4 / 5 · Start training",
        "Press Start (Space) to train continuously, or Step (N) to inspect one move at a time.",
    ),
    (
        "5 / 5 · Teacher panel",
        "Choose a heuristic teacher, switch to I play to teach the network yourself, or select AI agent to let Claude or Codex teach via MCP.",
    ),
]


class GuidedTourDialog(QDialog):
    """5-step first-start tour that can be skipped and replayed from Help (FR-HELP-01)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the guided tour card and Skip/Back/Next navigation controls."""
        super().__init__(parent)
        self.setWindowTitle("Quick Tour — 2048 Net Trainer")
        self.resize(460, 220)
        self._step = 0

        layout = QVBoxLayout(self)
        self._heading = QLabel()
        self._heading.setStyleSheet("font-size: 15px; font-weight: 700;")
        self._body = QLabel()
        self._body.setWordWrap(True)
        layout.addWidget(self._heading)
        layout.addWidget(self._body)
        layout.addStretch()

        btns = QHBoxLayout()
        self._skip_btn = QPushButton("Skip")
        self._prev_btn = QPushButton("Back")
        self._next_btn = QPushButton("Next")
        self._next_btn.setProperty("primary", True)

        self._skip_btn.clicked.connect(self.reject)
        self._prev_btn.clicked.connect(self._prev)
        self._next_btn.clicked.connect(self._next)

        btns.addWidget(self._skip_btn)
        btns.addStretch()
        btns.addWidget(self._prev_btn)
        btns.addWidget(self._next_btn)
        layout.addLayout(btns)
        self._render()

    def _render(self) -> None:
        """Show the heading, body text, and button states for the current step."""
        title, text = TOUR_STEPS[self._step]
        self._heading.setText(title)
        self._body.setText(text)
        self._prev_btn.setEnabled(self._step > 0)
        self._next_btn.setText("Done" if self._step == len(TOUR_STEPS) - 1 else "Next")

    def _prev(self) -> None:
        """Move back to the previous tour step if available."""
        if self._step > 0:
            self._step -= 1
            self._render()

    def _next(self) -> None:
        """Advance to the next tour step or accept the dialog on the last step."""
        if self._step < len(TOUR_STEPS) - 1:
            self._step += 1
            self._render()
        else:
            self.accept()


class HelpDialog(QDialog):
    """Built-in user guide viewer with anchor navigation and tour replay (FR-HELP-02..04)."""

    def __init__(
        self,
        translator: Translator,
        anchor: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the markdown guide browser and load the localized manual."""
        super().__init__(parent)
        self._tr = translator
        self.setWindowTitle(translator.tr_text("Help"))
        self.resize(680, 560)

        layout = QVBoxLayout(self)
        self._browser = QTextBrowser()
        self._browser.setOpenExternalLinks(False)
        layout.addWidget(self._browser)

        footer = QHBoxLayout()
        self._tour_btn = QPushButton("Replay tour")
        self._tour_btn.clicked.connect(self._replay_tour)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(self._tour_btn)
        footer.addStretch()
        footer.addWidget(close_btn)
        layout.addLayout(footer)

        self.load_guide(anchor)

    def load_guide(self, anchor: str | None = None) -> None:
        """Load the localized help markdown (falling back to English) and jump to ``anchor``."""
        lang = self._tr.language
        path = HELP_DIR / f"{lang}.md"
        if not path.exists():
            path = HELP_DIR / "en.md"
        text = path.read_text(encoding="utf-8") if path.exists() else "# 2048 Net Trainer Guide"
        self._browser.setMarkdown(text)
        if anchor:
            self._browser.scrollToAnchor(anchor)

    def _replay_tour(self) -> None:
        """Open the 5-step guided tour dialog from step 1."""
        dlg = GuidedTourDialog(self)
        dlg.exec()
