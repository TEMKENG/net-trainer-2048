"""Experiments tab implementing sections 4.7, 4.8, and 10.3."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nettrainer.core.config import SearchSpace
from nettrainer.core.messages import RunDoneEvent, SweepDoneEvent, SweepProgressEvent
from nettrainer.gui.backend import TrainerBackend
from nettrainer.gui.i18n import Translator
from nettrainer.gui.views.analysis import AnalysisPanel
from nettrainer.gui.widgets.curve import LearningCurveWidget
from nettrainer.gui.widgets.parallel import ParallelCoordinatesWidget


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
        super().__init__(parent)
        self._buttons: list[tuple[QPushButton, Any]] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)

        lbl = QLabel(label)
        lbl.setStyleSheet("font-weight: 600;")
        layout.addWidget(lbl)

        self._row = QHBoxLayout()
        self._row.setSpacing(4)
        for text, val in options:
            self._add_btn(text, val, text in defaults)
        self._row.addStretch()
        layout.addLayout(self._row)

        self._custom_edit: QLineEdit | None = None
        if allow_custom:
            custom_row = QHBoxLayout()
            self._custom_edit = QLineEdit()
            self._custom_edit.setPlaceholderText(placeholder)
            add_btn = QPushButton("+")
            add_btn.setFixedWidth(28)
            add_btn.setToolTip(f"Add a custom {label.lower()} value.")
            add_btn.clicked.connect(self._on_add_custom)
            custom_row.addWidget(self._custom_edit, 1)
            custom_row.addWidget(add_btn)
            layout.addLayout(custom_row)

    def _add_btn(self, text: str, val: Any, checked: bool) -> None:
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.toggled.connect(lambda _c: self.changed.emit())
        self._buttons.append((btn, val))
        self._row.insertWidget(max(0, self._row.count() - 1), btn)

    def _on_add_custom(self) -> None:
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

    def selected_values(self) -> list[Any]:
        return [val for btn, val in self._buttons if btn.isChecked()]


class ExperimentsView(QWidget):
    """The Experiments tab: search space on the left, results and analysis on the right."""

    activity_changed = Signal(bool)
    view_live_requested = Signal(str)

    def __init__(
        self,
        backend: TrainerBackend,
        translator: Translator,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._tr = translator
        self._runs: list[dict[str, Any]] = []
        self._metric = "agreement"
        self._selected_run_id: str | None = None
        self._running = False

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # ---- Left: Search space (FR-UI-10..12) -----------------------------
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(290)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setSpacing(6)

        self._space_title = QLabel(translator.tr_text("Search space"))
        self._space_title.setStyleSheet("font-size: 14px; font-weight: 700;")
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

        for grp in (
            self.opt_grp,
            self.lr_grp,
            self.bs_grp,
            self.hidden_grp,
            self.epochs_grp,
            self.teacher_grp,
            self.depth_grp,
        ):
            grp.changed.connect(self._update_run_count)
            ll.addWidget(grp)

        meta_row = QHBoxLayout()
        meta_row.addWidget(QLabel("Samples"))
        self.samples_spin = QSpinBox()
        self.samples_spin.setRange(50, 50000)
        self.samples_spin.setValue(3000)
        meta_row.addWidget(self.samples_spin)
        meta_row.addWidget(QLabel("Seed"))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        meta_row.addWidget(self.seed_spin)
        ll.addLayout(meta_row)

        self.run_count_lbl = QLabel("1 run")
        self.run_count_lbl.setStyleSheet("font-weight: 600;")
        ll.addWidget(self.run_count_lbl)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton(translator.tr_text("Start experiments"))
        self.start_btn.setProperty("primary", True)
        self.start_btn.clicked.connect(self._start_sweep)
        self.cancel_btn = QPushButton(translator.tr_text("Cancel"))
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._confirm_cancel)
        btn_row.addWidget(self.start_btn, 1)
        btn_row.addWidget(self.cancel_btn)
        ll.addLayout(btn_row)
        ll.addStretch()

        left_scroll.setWidget(left)
        splitter.addWidget(left_scroll)

        # ---- Right: Results & Analysis (FR-UI-13..16) ----------------------
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setSpacing(8)

        self.header_lbl = QLabel(
            "Select one or more values on the left and press Start experiments."
        )
        self.header_lbl.setStyleSheet("font-weight: 600;")
        rl.addWidget(self.header_lbl)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        rl.addWidget(self.progress_bar)

        # Metric switch + Export buttons
        mbar = QHBoxLayout()
        self._metric_btns: dict[str, QPushButton] = {}
        for mkey, mlabel in (
            ("agreement", translator.tr_text("Agreement")),
            ("loss", translator.tr_text("Loss")),
            ("score", translator.tr_text("Score")),
        ):
            b = QPushButton(mlabel)
            b.setCheckable(True)
            b.setChecked(mkey == "agreement")
            b.clicked.connect(lambda _c=False, mk=mkey: self._set_metric(mk))
            mbar.addWidget(b)
            self._metric_btns[mkey] = b
        mbar.addStretch()
        exp_csv = QPushButton(translator.tr_text("Export CSV"))
        exp_csv.clicked.connect(self._export_csv)
        exp_json = QPushButton(translator.tr_text("Export JSON"))
        exp_json.clicked.connect(self._export_json)
        mbar.addWidget(exp_csv)
        mbar.addWidget(exp_json)
        rl.addLayout(mbar)

        self.analysis = AnalysisPanel()
        rl.addWidget(self.analysis)

        rl.addWidget(QLabel("All runs: parallel coordinates"))
        self.parallel = ParallelCoordinatesWidget()
        self.parallel.run_selected.connect(self._select_run)
        rl.addWidget(self.parallel)

        rl.addWidget(QLabel("Run table (click a column to sort, click a row for details)"))
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Run", "Optimizer", "LR", "Agreement", "Loss", "Score", "Best tile"]
        )
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellClicked.connect(self._on_table_click)
        self.table.setMinimumHeight(160)
        rl.addWidget(self.table)

        # Run details box (hidden until a run is selected, FR-UI-14)
        self.detail_box = QFrame()
        self.detail_box.setProperty("panel", True)
        self.detail_box.setVisible(False)
        dl = QVBoxLayout(self.detail_box)
        self.detail_lbl = QLabel()
        self.detail_lbl.setWordWrap(True)
        dl.addWidget(self.detail_lbl)
        self.detail_curve = LearningCurveWidget()
        dl.addWidget(self.detail_curve)
        self.view_live_btn = QPushButton(translator.tr_text("View live"))
        self.view_live_btn.clicked.connect(self._on_view_live)
        dl.addWidget(self.view_live_btn)
        rl.addWidget(self.detail_box)

        rl.addStretch()
        right_scroll.setWidget(right)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        self._update_run_count()

    def set_backend(self, backend: TrainerBackend) -> None:
        self._backend = backend

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self.parallel.set_tokens(tokens)
        self.analysis.set_tokens(tokens)
        self.detail_curve.set_tokens(tokens)

    def retranslate(self) -> None:
        self._space_title.setText(self._tr.tr_text("Search space"))
        self.start_btn.setText(self._tr.tr_text("Start experiments"))
        self.cancel_btn.setText(self._tr.tr_text("Cancel"))
        self.view_live_btn.setText(self._tr.tr_text("View live"))

    def current_run_count(self) -> int:
        dims = [
            len(self.opt_grp.selected_values()),
            len(self.lr_grp.selected_values()),
            len(self.bs_grp.selected_values()),
            len(self.hidden_grp.selected_values()),
            len(self.epochs_grp.selected_values()),
            len(self.teacher_grp.selected_values()),
            len(self.depth_grp.selected_values()),
        ]
        prod = 1
        for d in dims:
            prod *= d
        return prod

    def _update_run_count(self) -> None:
        dims = [
            len(self.opt_grp.selected_values()),
            len(self.lr_grp.selected_values()),
            len(self.bs_grp.selected_values()),
            len(self.hidden_grp.selected_values()),
            len(self.epochs_grp.selected_values()),
            len(self.teacher_grp.selected_values()),
            len(self.depth_grp.selected_values()),
        ]
        prod = 1
        for d in dims:
            prod *= d
        factors = [str(d) for d in dims if d > 1]
        if prod == 0:
            self.run_count_lbl.setText("0 runs (select at least one value per setting)")
        elif len(factors) >= 2:
            self.run_count_lbl.setText(f"{' × '.join(factors)} = {prod} runs")
        else:
            self.run_count_lbl.setText(f"{prod} run{'s' if prod != 1 else ''}")
        self.start_btn.setEnabled(prod > 0 and prod <= 300 and not self._running)

    def _start_sweep(self) -> None:
        space = SearchSpace(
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
        self._runs.clear()
        self._selected_run_id = None
        self.detail_box.setVisible(False)
        self.table.setRowCount(0)
        self._running = True
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.activity_changed.emit(True)
        self._backend.start_sweep(space)

    def _confirm_cancel(self) -> None:
        reply = QMessageBox.question(
            self,
            self._tr.tr_text("Cancel"),
            "Cancel the running sweep? Finished runs will be kept.",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._backend.cancel_sweep()

    def on_sweep_progress(self, evt: SweepProgressEvent) -> None:
        if evt.phase == "dataset":
            pct = int(100 * evt.samples_collected / max(1, evt.total_samples))
            self.progress_bar.setValue(pct)
            self.header_lbl.setText(
                f"Generating dataset: {evt.samples_collected}/{evt.total_samples} · "
                f"Teacher best tile: {evt.teacher_best_tile}"
            )
        else:
            pct = int(
                100
                * ((evt.run_index - 1) + evt.epoch / max(1, evt.total_epochs))
                / max(1, evt.total_runs)
            )
            self.progress_bar.setValue(pct)
            self.header_lbl.setText(
                f"Run {evt.run_index}/{evt.total_runs} · Epoch {evt.epoch}/{evt.total_epochs} · "
                f"Best tile so far: {evt.best_tile_so_far}"
            )

    def on_run_done(self, evt: RunDoneEvent) -> None:
        run_dict = {
            "id": evt.run_id,
            "status": evt.status,
            "config": evt.config,
            "val_acc": evt.val_acc,
            "val_loss": evt.val_loss,
            "score_mean": evt.score_mean,
            "best_tile": evt.best_tile,
            "wins": evt.wins,
            "seconds": evt.seconds,
            "epochs": evt.epochs,
        }
        self._runs.append(run_dict)
        self._refresh_results()

    def on_sweep_done(self, evt: SweepDoneEvent) -> None:
        self._running = False
        self.cancel_btn.setEnabled(False)
        self._update_run_count()
        self.progress_bar.setValue(100 if evt.status == "done" else self.progress_bar.value())
        self.header_lbl.setText(
            f"Sweep {evt.status}: {evt.completed_runs}/{evt.total_runs} runs · "
            f"Best run: {evt.best_run_id or '—'} · Best tile: {evt.best_tile}"
        )
        self.activity_changed.emit(False)

    def _set_metric(self, metric: str) -> None:
        self._metric = metric
        for k, b in self._metric_btns.items():
            b.setChecked(k == metric)
        self._refresh_results()

    def _refresh_results(self) -> None:
        self.analysis.set_data(self._runs, self._metric, self._selected_run_id)
        self.parallel.set_data(self._runs, self._metric, self._selected_run_id)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self._runs))
        for row_idx, r in enumerate(self._runs):
            cfg = r.get("config", {})
            vals = [
                r["id"],
                str(cfg.get("optimizer", "")),
                str(cfg.get("lr", "")),
                f"{(r['val_acc'] or 0.0) * 100:.1f}%" if r.get("val_acc") is not None else "div",
                f"{r['val_loss']:.3f}" if r.get("val_loss") is not None else "div",
                f"{r['score_mean']:.0f}" if r.get("score_mean") is not None else "—",
                str(r.get("best_tile", 0)),
            ]
            for col_idx, txt in enumerate(vals):
                self.table.setItem(row_idx, col_idx, QTableWidgetItem(txt))
        self.table.setSortingEnabled(True)

    def _on_table_click(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        if item is not None:
            self._select_run(item.text())

    def _select_run(self, run_id: str) -> None:
        self._selected_run_id = run_id
        run = next((r for r in self._runs if r["id"] == run_id), None)
        if run is None:
            return
        self.detail_box.setVisible(True)
        self.detail_lbl.setText(
            f"Run {run_id} · {run['config']} · Best tile: {run.get('best_tile', 0)}"
        )
        self.detail_curve.show_experiment_curves(self._runs, run_id, self._metric)
        self.analysis.set_data(self._runs, self._metric, run_id)
        self.parallel.set_data(self._runs, self._metric, run_id)

    def _on_view_live(self) -> None:
        if self._selected_run_id:
            self.view_live_requested.emit(self._selected_run_id)

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "runs.csv", "CSV (*.csv)")
        if not path:
            return
        with Path(path).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "id",
                    "status",
                    "optimizer",
                    "lr",
                    "val_acc",
                    "val_loss",
                    "score_mean",
                    "best_tile",
                ]
            )
            for r in self._runs:
                cfg = r.get("config", {})
                w.writerow(
                    [
                        r["id"],
                        r["status"],
                        cfg.get("optimizer"),
                        cfg.get("lr"),
                        r.get("val_acc"),
                        r.get("val_loss"),
                        r.get("score_mean"),
                        r.get("best_tile"),
                    ]
                )

    def _export_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export JSON", "runs.json", "JSON (*.json)")
        if not path:
            return
        Path(path).write_text(json.dumps(self._runs, indent=2), encoding="utf-8")

    def apply_theme(self, tokens: dict[str, str]) -> None:
        self.parallel.set_tokens(tokens)
        self.detail_curve.set_tokens(tokens)
