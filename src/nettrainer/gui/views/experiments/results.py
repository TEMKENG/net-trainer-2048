"""Results table, parallel plot, run details, and export helpers for ``ExperimentsView``."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nettrainer.gui.views.analysis import AnalysisPanel
from nettrainer.gui.views.experiments.controls import AXIS_LABELS
from nettrainer.gui.widgets.curve import LearningCurveWidget
from nettrainer.gui.widgets.parallel import ParallelCoordinatesWidget


def _short_run_id(run_id: str) -> str:
    """``sw_c912f4_r005`` → ``r005`` (the sweep prefix is the same for every row)."""
    return run_id.rsplit("_", 1)[-1] if "_r" in run_id else run_id


def _fmt_value(v: Any) -> str:
    """Format a scalar or list hyperparameter value for display chips."""
    return ",".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)


def export_runs_csv(parent: QWidget, runs: list[dict[str, Any]]) -> None:
    """Prompt for a destination path and write completed sweep metrics as CSV."""
    path, _ = QFileDialog.getSaveFileName(parent, "Export CSV", "runs.csv", "CSV (*.csv)")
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
        for r in runs:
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


def export_runs_json(parent: QWidget, runs: list[dict[str, Any]]) -> None:
    """Prompt for a destination path and dump all sweep run dicts as JSON."""
    path, _ = QFileDialog.getSaveFileName(parent, "Export JSON", "runs.json", "JSON (*.json)")
    if not path:
        return
    Path(path).write_text(json.dumps(runs, indent=2), encoding="utf-8")


class ResultsPanelMixin:
    """Right-hand results table, charts, detail box, and export handlers."""

    _selected_run_id: str | None

    def _build_results_panel(self, tr: Any, translator: Any) -> QScrollArea:
        """Construct the scrollable results and analysis panel."""
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 4, 0)
        rl.setSpacing(10)

        status_card = QFrame()
        status_card.setProperty("card", True)
        sc = QVBoxLayout(status_card)
        sc.setContentsMargins(16, 12, 16, 12)
        sc.setSpacing(8)
        self.header_lbl = QLabel(
            tr("Select one or more values on the left and press Start experiments.")
        )
        self.header_lbl.setProperty("role", "headline")
        self.header_lbl.setWordWrap(True)
        sc.addWidget(self.header_lbl)
        rl.addWidget(status_card)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        sc.addWidget(self.progress_bar)

        mbar = QHBoxLayout()
        self._metric_btns: dict[str, QPushButton] = {}
        for mkey, mlabel in (
            ("agreement", tr("Agreement")),
            ("loss", tr("Loss")),
            ("score", tr("Score")),
        ):
            b = QPushButton(mlabel)
            b.setCheckable(True)
            b.setProperty("variant", "pill")
            b.setChecked(mkey == "agreement")
            b.clicked.connect(lambda _c=False, mk=mkey: self._set_metric(mk))  # type: ignore[attr-defined]
            mbar.addWidget(b)
            self._metric_btns[mkey] = b
        mbar.addStretch()
        exp_csv = QPushButton(tr("Export CSV"))
        exp_csv.setProperty("variant", "ghost")
        exp_csv.clicked.connect(self._export_csv)  # type: ignore[attr-defined]
        exp_json = QPushButton(tr("Export JSON"))
        exp_json.setProperty("variant", "ghost")
        exp_json.clicked.connect(self._export_json)  # type: ignore[attr-defined]
        self._exp_csv, self._exp_json = exp_csv, exp_json
        mbar.addWidget(exp_csv)
        mbar.addWidget(exp_json)
        rl.addLayout(mbar)

        self.analysis = AnalysisPanel(translator)
        rl.addWidget(self.analysis)

        self._parallel_lbl = QLabel()
        self._parallel_lbl.setProperty("role", "section")
        rl.addWidget(self._parallel_lbl)
        self.parallel = ParallelCoordinatesWidget()
        self.parallel.run_selected.connect(self._select_run)
        rl.addWidget(self.parallel)

        self._table_lbl = QLabel()
        self._table_lbl.setProperty("role", "section")
        rl.addWidget(self._table_lbl)
        self.table = QTableWidget(0, 7)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellClicked.connect(self._on_table_click)
        self.table.setMinimumHeight(160)
        rl.addWidget(self.table)

        self.detail_box = QFrame()
        self.detail_box.setProperty("panel", True)
        self.detail_box.setVisible(False)
        dl = QVBoxLayout(self.detail_box)
        dl.setContentsMargins(16, 12, 16, 12)
        self.detail_lbl = QLabel()
        self.detail_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.detail_lbl.setWordWrap(True)
        dl.addWidget(self.detail_lbl)
        self.detail_curve = LearningCurveWidget()
        dl.addWidget(self.detail_curve)
        self.view_live_btn = QPushButton(tr("View live"))
        self.view_live_btn.clicked.connect(self._on_view_live)  # type: ignore[attr-defined]
        dl.addWidget(self.view_live_btn)
        rl.addWidget(self.detail_box)

        rl.addStretch()
        right_scroll.setWidget(right)
        return right_scroll

    def _refresh_results(self) -> None:
        """Synchronize analysis, parallel coordinates, and sortable run table."""
        self.analysis.set_data(self._runs, self._metric, self._selected_run_id)  # type: ignore[attr-defined]
        self.parallel.set_data(self._runs, self._metric, self._selected_run_id)  # type: ignore[attr-defined]
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self._runs))  # type: ignore[attr-defined]
        for row_idx, r in enumerate(self._runs):  # type: ignore[attr-defined]
            cfg = r.get("config", {})
            vals = [
                _short_run_id(r["id"]),
                str(cfg.get("optimizer", "")),
                str(cfg.get("lr", "")),
                f"{(r['val_acc'] or 0.0) * 100:.1f}%" if r.get("val_acc") is not None else "div",
                f"{r['val_loss']:.3f}" if r.get("val_loss") is not None else "div",
                f"{r['score_mean']:.0f}" if r.get("score_mean") is not None else "—",
                str(r.get("best_tile", 0)),
            ]
            for col_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if col_idx == 0:
                    item.setData(Qt.ItemDataRole.UserRole, r["id"])
                    item.setToolTip(r["id"])
                if col_idx >= 2:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.table.setItem(row_idx, col_idx, item)
        self.table.setSortingEnabled(True)

    def _on_table_click(self, row: int, _col: int) -> None:
        """Select the run corresponding to the clicked table row."""
        item = self.table.item(row, 0)
        if item is not None:
            self._select_run(str(item.data(Qt.ItemDataRole.UserRole) or item.text()))

    def _select_run(self, run_id: str) -> None:
        """Open the run-detail card and highlight ``run_id`` across charts."""
        self._selected_run_id = run_id
        run = next((r for r in self._runs if r["id"] == run_id), None)  # type: ignore[attr-defined]
        if run is None:
            return
        self.detail_box.setVisible(True)
        tr = self._tr.tr_text  # type: ignore[attr-defined]
        cfg = run.get("config", {})
        chips = " &nbsp;·&nbsp; ".join(
            f"<span style='color:{self._tokens['text_muted']}'>{tr(AXIS_LABELS.get(k, k))}</span>"  # type: ignore[attr-defined]
            f" <b>{_fmt_value(cfg.get(k))}</b>"
            for k in ("optimizer", "lr", "batch_size", "hidden", "epochs", "teacher", "depth")
            if k in cfg
        )
        self.detail_lbl.setText(
            f"<div style='font-size:15px;font-weight:600'>{tr('Run')} {_short_run_id(run_id)}"
            f" &nbsp;·&nbsp; {tr('Best tile')} {run.get('best_tile', 0)}</div>"
            f"<div style='margin-top:6px'>{chips}</div>"
        )
        self.detail_curve.show_experiment_curves(self._runs, run_id, self._metric)  # type: ignore[attr-defined]
        self.analysis.set_data(self._runs, self._metric, run_id)  # type: ignore[attr-defined]
        self.parallel.set_data(self._runs, self._metric, run_id)  # type: ignore[attr-defined]
