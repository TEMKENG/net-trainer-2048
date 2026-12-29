"""Search-space toggle controls and parameter helpers for ``ExperimentsView``."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from nettrainer.core.config import SearchSpace

AXIS_LABELS: dict[str, str] = {
    "optimizer": "Optimizer",
    "lr": "Learning rate",
    "batch_size": "Batch size",
    "hidden": "Layers",
    "epochs": "Epochs",
    "teacher": "Heuristic",
    "depth": "Look-ahead",
    "val_acc": "Agreement",
    "val_loss": "Loss",
    "score_mean": "Score",
}


class _ToggleGroup(QWidget):
    """Multi-select toggle button row with optional custom-value input (FR-EXP-01..02, FR-UI-10)."""

    changed = Signal()

    def __init__(
        self,
        label: str,
        options: list[tuple[str, Any]],
        defaults: set[str],
        allow_custom: bool = False,
        placeholder: str = "",
        parent: QWidget | None = None,
    ) -> None:
        """Create toggle pill buttons and an optional custom-value input field."""
        super().__init__(parent)
        self._buttons: list[tuple[QPushButton, Any]] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)

        self.title_lbl = QLabel(label)
        self.title_lbl.setProperty("role", "section")
        layout.addWidget(self.title_lbl)
        self._label_key = label

        self._row = QHBoxLayout()
        self._row.setSpacing(4)
        self._row.addStretch()
        for text, val in options:
            self._add_btn(text, val, text in defaults)
        layout.addLayout(self._row)

        self._custom_edit: QLineEdit | None = None
        if allow_custom:
            custom_row = QHBoxLayout()
            self._custom_edit = QLineEdit()
            self._custom_edit.setPlaceholderText(placeholder)
            add_btn = QPushButton("+")
            add_btn.setProperty("variant", "icon")
            add_btn.setFixedSize(30, 30)
            self._add_btn_widget = add_btn
            add_btn.clicked.connect(self._on_add_custom)
            custom_row.addWidget(self._custom_edit, 1)
            custom_row.addWidget(add_btn)
            layout.addLayout(custom_row)

    def _add_btn(self, text: str, val: Any, checked: bool) -> None:
        """Append a checkable pill button bound to ``val``."""
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setProperty("variant", "pill")
        btn.setChecked(checked)
        btn.toggled.connect(lambda _c: self.changed.emit())
        self._buttons.append((btn, val))
        self._row.insertWidget(max(0, self._row.count() - 1), btn)

    def _on_add_custom(self) -> None:
        """Parse the custom text box into int, float, or int list and add a pill."""
        if self._custom_edit is None:
            return
        raw = self._custom_edit.text().strip()
        if not raw:
            return
        try:
            if "," in raw:
                val: Any = [int(x.strip()) for x in raw.split(",") if x.strip()]
            elif "." in raw:
                val = float(raw)
            else:
                val = int(raw)
        except ValueError:
            return
        self._add_btn(raw, val, True)
        self._custom_edit.clear()
        self.changed.emit()

    def retranslate(self, tr: Any) -> None:
        """Update the group heading and custom-add button tooltip."""
        self.title_lbl.setText(tr(self._label_key))
        add = getattr(self, "_add_btn_widget", None)
        if add is not None:
            add.setToolTip(tr("Add a custom value."))

    def selected_values(self) -> list[Any]:
        """Return the typed values of all currently checked toggle pills."""
        return [val for btn, val in self._buttons if btn.isChecked()]


class SearchSpaceControlsMixin:
    """Left-hand search-space builder controls for ``ExperimentsView``."""

    def _build_search_space_panel(self, tr: Any) -> QScrollArea:
        """Construct the scrollable search-space builder panel."""
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(320)
        left = QFrame()
        left.setProperty("card", True)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(16, 14, 16, 14)
        ll.setSpacing(10)

        self._space_title = QLabel(tr("Search space"))
        self._space_title.setProperty("role", "title")
        ll.addWidget(self._space_title)

        self.opt_grp = _ToggleGroup(
            "Optimizer",
            [("SGD", "sgd"), ("Momentum", "momentum"), ("Adam", "adam"), ("AdamW", "adamw")],
            {"Adam"},
        )
        self.lr_grp = _ToggleGroup(
            "Learning rate",
            [("0.001", 0.001), ("0.003", 0.003), ("0.01", 0.01)],
            {"0.003"},
            allow_custom=True,
            placeholder="e.g. 0.005",
        )
        self.bs_grp = _ToggleGroup(
            "Batch size",
            [("16", 16), ("32", 32), ("64", 64)],
            {"32"},
            allow_custom=True,
            placeholder="1–512",
        )
        self.hidden_grp = _ToggleGroup(
            "Layers",
            [("32,16", [32, 16]), ("64,32", [64, 32])],
            {"32,16"},
            allow_custom=True,
            placeholder="e.g. 48,24",
        )
        self.epochs_grp = _ToggleGroup(
            "Epochs",
            [("10", 10), ("15", 15), ("30", 30)],
            {"15"},
            allow_custom=True,
            placeholder="1–300",
        )
        self.teacher_grp = _ToggleGroup(
            "Heuristic",
            [
                ("Corner", "corner"),
                ("Points", "score"),
                ("Room", "space"),
                ("Playouts", "playouts"),
            ],
            {"Corner"},
        )
        self.depth_grp = _ToggleGroup(
            "Look-ahead",
            [("1", 1), ("2", 2), ("3", 3)],
            {"3"},
            allow_custom=True,
            placeholder="1–10",
        )

        self._all_groups = (
            self.opt_grp,
            self.lr_grp,
            self.bs_grp,
            self.hidden_grp,
            self.epochs_grp,
            self.teacher_grp,
            self.depth_grp,
        )
        for grp in self._all_groups:
            grp.changed.connect(self._update_run_count)  # type: ignore[attr-defined]
            ll.addWidget(grp)

        meta_row = QHBoxLayout()
        self._samples_lbl = QLabel()
        meta_row.addWidget(self._samples_lbl)
        self.samples_spin = QSpinBox()
        self.samples_spin.setRange(50, 50000)
        self.samples_spin.setValue(3000)
        meta_row.addWidget(self.samples_spin)
        self._seed_lbl = QLabel()
        meta_row.addWidget(self._seed_lbl)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        meta_row.addWidget(self.seed_spin)
        ll.addLayout(meta_row)

        self.run_count_lbl = QLabel("1 run")
        self.run_count_lbl.setProperty("role", "headline")
        ll.addWidget(self.run_count_lbl)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton(tr("Start experiments"))
        self.start_btn.setProperty("primary", True)
        self.start_btn.clicked.connect(self._start_sweep)  # type: ignore[attr-defined]
        self.cancel_btn = QPushButton(tr("Cancel"))
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._confirm_cancel)  # type: ignore[attr-defined]
        btn_row.addWidget(self.start_btn, 1)
        btn_row.addWidget(self.cancel_btn)
        ll.addLayout(btn_row)
        ll.addStretch()

        left_scroll.setWidget(left)
        return left_scroll

    def build_search_space(self) -> SearchSpace:
        """Build a ``SearchSpace`` from the currently selected controls."""
        return SearchSpace(
            optimizer=self.opt_grp.selected_values(),
            lr=self.lr_grp.selected_values(),
            batch_size=self.bs_grp.selected_values(),
            hidden=self.hidden_grp.selected_values(),
            epochs=self.epochs_grp.selected_values(),
            teacher=self.teacher_grp.selected_values(),
            depth=self.depth_grp.selected_values(),
            samples=self.samples_spin.value(),
            seed=self.seed_spin.value(),
        )
