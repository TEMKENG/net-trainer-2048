"""Learning curve widget using pyqtgraph with new-best-tile markers (FR-LIV-10, FR-REC-11, FR-ANA-03)."""

from __future__ import annotations

from typing import Any

import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from nettrainer.gui.theme import LIGHT_TOKENS


class LearningCurveWidget(QWidget):
    """Plots live agreement over moves (with best-tile marks) or multi-run epoch curves."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = dict(LIGHT_TOKENS)
        self._moves: list[int] = []
        self._agreements: list[float] = []
        self._markers: list[tuple[int, float, int]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._plot = pg.PlotWidget()
        self._plot.setMinimumHeight(140)
        self._plot.showGrid(x=True, y=True, alpha=0.25)
        self._plot.setLabel("left", "Agreement (%)")
        self._plot.setLabel("bottom", "Moves")
        self._curve = self._plot.plot([], [], pen=pg.mkPen(self._tokens["accent_network"], width=2))
        layout.addWidget(self._plot)
        self.set_tokens(self._tokens)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self._plot.setBackground(self._tokens["surface"])
        self._curve.setPen(pg.mkPen(self._tokens["accent_network"], width=2))

    def append_point(
        self, move_num: int, agreement: float, new_best_tile: int | None = None
    ) -> None:
        """Append one live training point and optionally add a labelled best-tile mark."""
        pct = agreement * 100.0
        self._moves.append(move_num)
        self._agreements.append(pct)
        if len(self._moves) > 2000:
            self._moves = self._moves[-2000:]
            self._agreements = self._agreements[-2000:]
        self._curve.setData(self._moves, self._agreements)

        if new_best_tile is not None and new_best_tile >= 64:
            self._markers.append((move_num, pct, new_best_tile))
            txt = pg.TextItem(
                str(new_best_tile), color=self._tokens["accent_path"], anchor=(0.5, 1.2)
            )
            txt.setPos(move_num, pct)
            self._plot.addItem(txt)

    def clear(self) -> None:
        self._moves.clear()
        self._agreements.clear()
        self._markers.clear()
        self._plot.clear()
        self._curve = self._plot.plot([], [], pen=pg.mkPen(self._tokens["accent_network"], width=2))

    def plot_runs(
        self,
        runs: list[dict[str, Any]],
        selected_run_id: str | None = None,
        metric: str = "agreement",
    ) -> None:
        """Plot epoch curves for all runs with ``selected_run_id`` highlighted (FR-ANA-03)."""
        self._plot.clear()
        key = "val_loss" if metric == "loss" else "val_acc"
        scale = 100.0 if key == "val_acc" else 1.0
        self._plot.setLabel("left", "Val Loss" if key == "val_loss" else "Val Agreement (%)")
        self._plot.setLabel("bottom", "Epoch")

        bg_pen = pg.mkPen(self._tokens["accent_inactive"], width=1)
        fg_pen = pg.mkPen(self._tokens["accent_network"], width=3)

        for r in runs:
            epochs = r.get("epochs") or []
            if not epochs:
                continue
            xs = [int(e["epoch"]) for e in epochs]
            ys = [float(e.get(key) or 0.0) * scale for e in epochs]
            is_sel = r.get("id") == selected_run_id
            self._plot.plot(xs, ys, pen=fg_pen if is_sel else bg_pen)

    show_experiment_curves = plot_runs
