"""Experiments tab coordinator wiring search-space controls, results, and backend."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QMessageBox, QSplitter, QVBoxLayout, QWidget

from nettrainer.core.messages import RunDoneEvent, SweepDoneEvent, SweepProgressEvent
from nettrainer.gui.backend import TrainerBackend
from nettrainer.gui.i18n import Translator
from nettrainer.gui.theme import LIGHT_TOKENS
from nettrainer.gui.views.experiments.controls import AXIS_LABELS, SearchSpaceControlsMixin
from nettrainer.gui.views.experiments.results import (
    ResultsPanelMixin,
    export_runs_csv,
    export_runs_json,
)


class ExperimentsView(SearchSpaceControlsMixin, ResultsPanelMixin, QWidget):
    """The Experiments tab: search space on the left, results and analysis on the right."""

    activity_changed = Signal(bool)
    view_live_requested = Signal(str)

    def __init__(
        self,
        backend: TrainerBackend,
        translator: Translator,
        parent: QWidget | None = None,
    ) -> None:
        """Build the search-space builder, results table, charts, and detail drawer."""
        super().__init__(parent)
        self._backend = backend
        self._tr = translator
        self._runs: list[dict[str, Any]] = []
        self._metric = "agreement"
        self._selected_run_id: str | None = None
        self._running = False
        self._tokens: dict[str, str] = dict(LIGHT_TOKENS)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(10)
        root.addWidget(splitter, 1)

        tr = translator.tr_text
        splitter.addWidget(self._build_search_space_panel(tr))
        splitter.addWidget(self._build_results_panel(tr, translator))
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        self.retranslate()
        self.detail_curve.ensure_plot()

    def set_backend(self, backend: TrainerBackend) -> None:
        """Swap the active backend reference after a run-mode change."""
        self._backend = backend

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Forward updated theme ``tokens`` to child plots and analysis widgets."""
        self.parallel.set_tokens(tokens)
        self.analysis.set_tokens(tokens)
        self.detail_curve.set_tokens(tokens)

    def retranslate(self) -> None:
        """Refresh all headings, table columns, buttons, and axis labels."""
        tr = self._tr.tr_text
        self._space_title.setText(tr("Search space"))
        self.start_btn.setText(tr("Start experiments"))
        self.cancel_btn.setText(tr("Cancel"))
        self.view_live_btn.setText(tr("View live"))
        for grp in self._all_groups:
            grp.retranslate(tr)
        self._samples_lbl.setText(tr("Samples"))
        self._seed_lbl.setText(tr("Seed"))
        self._parallel_lbl.setText(tr("All runs: parallel coordinates"))
        self._table_lbl.setText(tr("Run table (click a column to sort, click a row for details)"))
        self.table.setHorizontalHeaderLabels(
            [
                tr(k)
                for k in (
                    "Run",
                    "Optimizer",
                    "Learning rate",
                    "Agreement",
                    "Loss",
                    "Score",
                    "Best tile",
                )
            ]
        )
        for key, btn in self._metric_btns.items():
            btn.setText(tr({"agreement": "Agreement", "loss": "Loss", "score": "Score"}[key]))
        self._exp_csv.setText(tr("Export CSV"))
        self._exp_json.setText(tr("Export JSON"))
        self.parallel.set_labels(
            {k: tr(v) for k, v in AXIS_LABELS.items()}
            | {"empty": tr("Run an experiment sweep to view parallel coordinates.")}
        )
        self._update_run_count()
        self.analysis.retranslate()

    def current_run_count(self) -> int:
        """Compute the Cartesian product size of currently selected search dimensions."""
        prod = 1
        for grp in self._all_groups:
            prod *= len(grp.selected_values())
        return prod

    def _update_run_count(self) -> None:
        """Update the run-count formula label and enable/disable the Start button."""
        dims = [len(grp.selected_values()) for grp in self._all_groups]
        prod = 1
        for d in dims:
            prod *= d
        factors = [str(d) for d in dims if d > 1]
        tr = self._tr.tr_text
        if prod == 0:
            self.run_count_lbl.setText(tr("0 runs (select at least one value per setting)"))
        elif len(factors) >= 2:
            self.run_count_lbl.setText(
                tr("{formula} = {n} runs", formula=" × ".join(factors), n=prod)
            )
        else:
            self.run_count_lbl.setText(tr("1 run") if prod == 1 else tr("{n} runs", n=prod))
        self.start_btn.setEnabled(prod > 0 and prod <= 300 and not self._running)

    def _start_sweep(self) -> None:
        """Reset results, build ``SearchSpace`` from UI toggles, and launch the sweep."""
        space = self.build_search_space()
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
        """Prompt for confirmation before requesting sweep cancellation."""
        reply = QMessageBox.question(
            self,
            self._tr.tr_text("Cancel"),
            "Cancel the running sweep? Finished runs will be kept.",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._backend.cancel_sweep()

    def on_sweep_progress(self, evt: SweepProgressEvent) -> None:
        """Update progress bar and status header during dataset or training phases."""
        if evt.phase == "dataset":
            pct = int(100 * evt.samples_collected / max(1, evt.total_samples))
            self.progress_bar.setValue(pct)
            self.header_lbl.setText(
                self._tr.tr_text(
                    "Generating dataset: {done}/{total} · Teacher best tile: {tile}",
                    done=evt.samples_collected,
                    total=evt.total_samples,
                    tile=evt.teacher_best_tile,
                )
            )
        else:
            pct = int(
                100
                * ((evt.run_index - 1) + evt.epoch / max(1, evt.total_epochs))
                / max(1, evt.total_runs)
            )
            self.progress_bar.setValue(pct)
            self.header_lbl.setText(
                self._tr.tr_text(
                    "Run {run}/{runs} · Epoch {epoch}/{epochs} · Best tile so far: {tile}",
                    run=evt.run_index,
                    runs=evt.total_runs,
                    epoch=evt.epoch,
                    epochs=evt.total_epochs,
                    tile=evt.best_tile_so_far,
                )
            )

    def on_run_done(self, evt: RunDoneEvent) -> None:
        """Append a finished run record and refresh table, parallel plot, and analysis."""
        self._runs.append(
            {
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
        )
        self._refresh_results()

    def on_sweep_done(self, evt: SweepDoneEvent) -> None:
        """Finalize sweep controls, display summary, and auto-select the best run."""
        self._running = False
        self.cancel_btn.setEnabled(False)
        self._update_run_count()
        self.progress_bar.setValue(100 if evt.status == "done" else self.progress_bar.value())
        self.header_lbl.setText(
            self._tr.tr_text(
                "Sweep finished: {done}/{total} runs · Best run: {best} · Best tile: {tile}"
                if evt.status == "done"
                else "Sweep cancelled: {done}/{total} runs · Best run: {best} · Best tile: {tile}",
                done=evt.completed_runs,
                total=evt.total_runs,
                best=evt.best_run_id or "—",
                tile=evt.best_tile,
            )
        )
        if evt.best_run_id:
            self._select_run(evt.best_run_id)
        self.activity_changed.emit(False)

    def _set_metric(self, metric: str) -> None:
        """Switch the active comparison metric and redraw all result views."""
        self._metric = metric
        for k, b in self._metric_btns.items():
            b.setChecked(k == metric)
        self._refresh_results()

    def _on_view_live(self) -> None:
        """Emit ``view_live_requested`` for the currently selected run."""
        if self._selected_run_id:
            self.view_live_requested.emit(self._selected_run_id)

    def _export_csv(self) -> None:
        """Prompt for a destination path and write completed sweep metrics as CSV."""
        export_runs_csv(self, self._runs)

    def _export_json(self) -> None:
        """Prompt for a destination path and dump all sweep run dicts as JSON."""
        export_runs_json(self, self._runs)

    def apply_theme(self, tokens: dict[str, str]) -> None:
        """Cache ``tokens`` for rich-text labels and retheme all child charts."""
        self._tokens = dict(tokens)
        self.parallel.set_tokens(tokens)
        self.analysis.set_tokens(tokens)
        self.detail_curve.set_tokens(tokens)
