"""Learning curve widget (FR-LIV-10, FR-REC-11, FR-ANA-03).

* ``pyqtgraph`` is imported lazily when the plot is first needed. The import costs
  ~0.9 s, so the main window can appear before it is loaded.
* Points are kept in fixed-size NumPy ring buffers; the plot clips to the view and
  downsamples automatically, so appending stays O(1) per update.
* Best-tile marks share one scatter item and keep at most ``MAX_MARKERS`` labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QVBoxLayout, QWidget

from nettrainer.gui.theme import LIGHT_TOKENS, qcolor, tile_colors

MAX_POINTS = 4000
MAX_MARKERS = 12
LAZY_PLOT_DELAY_MS = 300


def style_plot(plot: Any, tokens: dict[str, str]) -> None:
    """Apply the design-system chart style to a pyqtgraph ``PlotWidget``."""
    import pyqtgraph as pg

    plot.setBackground(tokens["surface"])
    item = plot.getPlotItem()
    for name in ("left", "bottom"):
        ax = item.getAxis(name)
        ax.setPen(pg.mkPen(tokens["border"], width=1))
        ax.setTextPen(pg.mkPen(tokens["text_muted"]))
        ax.setStyle(tickLength=-4)
    item.showGrid(x=False, y=True, alpha=0.12)
    item.hideButtons()


class LearningCurveWidget(QWidget):
    """Live agreement over moves (with best-tile marks) or multi-run epoch curves."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize ring buffers and a 5 Hz redraw coalescing timer."""
        super().__init__(parent)
        self._tokens = dict(LIGHT_TOKENS)
        self._x = np.zeros(MAX_POINTS, dtype=np.float64)
        self._y = np.zeros(MAX_POINTS, dtype=np.float64)
        self._n = 0
        self._markers: list[tuple[int, float, int]] = []
        self._axis_labels = ("Agreement (%)", "Moves")
        self._pending_runs: tuple[list[dict[str, Any]], str | None, str] | None = None
        self._exam_points: list[tuple[int, float]] = []
        self._exam_curve: Any = None
        self._series_names = ("Live agreement", "Exam accuracy")
        self._legend: Any = None
        self._plot: Any = None
        self._curve: Any = None
        self._scatter: Any = None
        self._marker_texts: list[Any] = []
        self._drawn_markers: list[tuple[int, float, int]] = []
        self._dirty = False

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.setMinimumHeight(150)

        # Coalesce redraws to <= 5 per second: a learning curve needs no more, and each
        # redraw of a few thousand filled points costs several milliseconds.
        self._redraw = QTimer(self)
        self._redraw.setSingleShot(True)
        self._redraw.setInterval(200)
        self._redraw.timeout.connect(self._flush)

    # ---- Lazy construction --------------------------------------------------

    @property
    def is_built(self) -> bool:
        """Return True once the lazy pyqtgraph ``PlotWidget`` has been created."""
        return self._plot is not None

    def showEvent(self, event: QShowEvent) -> None:
        """Schedule lazy pyqtgraph construction shortly after first becoming visible."""
        super().showEvent(event)
        if self._plot is None:
            # Load pyqtgraph (~0.8 s) once the first frames are on screen.
            QTimer.singleShot(LAZY_PLOT_DELAY_MS, self.ensure_plot)

    def ensure_plot(self) -> Any:
        """Lazily import pyqtgraph, build the plot widget, and render queued data."""
        if self._plot is not None:
            return self._plot
        import pyqtgraph as pg

        self._plot = pg.PlotWidget()
        self._plot.setMinimumHeight(140)
        self._plot.setMenuEnabled(False)
        item = self._plot.getPlotItem()
        # Downsampling keeps redraws cheap; clip-to-view is avoided because it breaks
        # auto-ranging after items are recreated (stale clipped bounds).
        item.setDownsampling(auto=True, mode="peak")
        self._layout.addWidget(self._plot)
        self._make_live_items()
        self._apply_style()
        if self._pending_runs is not None:
            runs, sel, metric = self._pending_runs
            self._pending_runs = None
            self.plot_runs(runs, sel, metric)
        else:
            self._flush()
        return self._plot

    def _make_live_items(self) -> None:
        """Create live curve, best-tile scatter, exam accuracy curve, and legend."""
        import pyqtgraph as pg

        t = self._tokens
        self._plot.clear()
        fill = qcolor(t["accent_network"], 38)
        self._curve = self._plot.plot(
            [], [], pen=pg.mkPen(t["accent_network"], width=2), fillLevel=0, brush=fill
        )
        self._scatter = pg.ScatterPlotItem(size=9, symbol="s", pen=pg.mkPen(t["surface"], width=1))
        self._plot.addItem(self._scatter)
        # Exam accuracy (Learning Lens): neutral dashed line with dots, drawn on top.
        self._exam_curve = self._plot.plot(
            [],
            [],
            pen=pg.mkPen(t["text"], width=1.6, style=Qt.PenStyle.DashLine),
            symbol="o",
            symbolSize=5,
            symbolBrush=t["text"],
            symbolPen=None,
        )
        self._curve.opts["name"] = self._series_names[0]
        self._exam_curve.opts["name"] = self._series_names[1]
        if self._legend is not None:
            self._legend.scene() and self._legend.scene().removeItem(self._legend)
        self._legend = self._plot.getPlotItem().addLegend(offset=(8, 6), labelTextSize="8pt")
        self._legend.addItem(self._curve, self._series_names[0])
        self._legend.addItem(self._exam_curve, self._series_names[1])
        self._marker_texts = []
        self._drawn_markers = []
        self._plot.enableAutoRange(x=True, y=False)
        self._plot.setYRange(0, 100, padding=0.04)
        self._plot.setLabel("left", self._axis_labels[0])
        self._plot.setLabel("bottom", self._axis_labels[1])

    def _apply_style(self) -> None:
        """Reapply theme pens, brushes, and legend colours to the plot."""
        if self._plot is None:
            return
        import pyqtgraph as pg

        style_plot(self._plot, self._tokens)
        if self._curve is not None:
            self._curve.setPen(pg.mkPen(self._tokens["accent_network"], width=2))
            self._curve.setBrush(qcolor(self._tokens["accent_network"], 38))
        if self._exam_curve is not None:
            ink = self._tokens["text"]
            self._exam_curve.setPen(pg.mkPen(ink, width=1.6, style=Qt.PenStyle.DashLine))
            self._exam_curve.setSymbolBrush(ink)
        if self._legend is not None:
            for _sample, label in self._legend.items:
                label.setAttr("color", self._tokens["text_muted"])
                label.setText(label.text)

    # ---- Public API ---------------------------------------------------------

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Store updated theme ``tokens`` and schedule a styled redraw."""
        self._tokens = dict(tokens)
        self._apply_style()
        self._drawn_markers = []
        self._dirty = True
        self._schedule()

    def set_axis_labels(self, left: str, bottom: str) -> None:
        """Update Y and X axis labels immediately if the plot exists."""
        self._axis_labels = (left, bottom)
        if self._plot is not None and self._curve is not None:
            self._plot.setLabel("left", left)
            self._plot.setLabel("bottom", bottom)

    def append_point(
        self, move_num: int, agreement: float, new_best_tile: int | None = None
    ) -> None:
        """Append one live point (O(1)); redraw is coalesced to <= 5 Hz."""
        if self._n >= MAX_POINTS:
            keep = MAX_POINTS // 2
            self._x[:keep] = self._x[self._n - keep : self._n]
            self._y[:keep] = self._y[self._n - keep : self._n]
            self._n = keep
        self._x[self._n] = move_num
        self._y[self._n] = agreement * 100.0
        self._n += 1
        if new_best_tile is not None and new_best_tile >= 64:
            self._markers.append((move_num, agreement * 100.0, new_best_tile))
            self._markers = self._markers[-MAX_MARKERS:]
        self._dirty = True
        self._schedule()

    def set_series_names(self, live: str, exam: str) -> None:
        """Rename the legend entries in place (no item rebuild, keeps the view range)."""
        self._series_names = (live, exam)
        if self._legend is None:
            return
        for (_sample, label), name in zip(self._legend.items, self._series_names, strict=False):
            label.setText(name)

    def set_exam_points(self, points: list[tuple[int, float]]) -> None:
        """Overlay the Learning Lens exam accuracy (moves, 0..1) on the live curve."""
        self._exam_points = list(points)
        self._dirty = True
        self._schedule()

    def flush_now(self) -> None:
        """Stop the coalescing timer and push pending curve data immediately."""
        self._redraw.stop()
        self._flush()

    @property
    def point_count(self) -> int:
        """Number of valid samples currently stored in the ring buffer."""
        return self._n

    def _schedule(self) -> None:
        """Start the coalescing timer when built and not already pending."""
        if self._plot is not None and not self._redraw.isActive():
            self._redraw.start()

    def _flush(self) -> None:
        """Upload buffered curve, exam overlay, and marker updates to pyqtgraph."""
        if self._plot is None or self._curve is None or not self._dirty:
            return
        import pyqtgraph as pg

        self._dirty = False
        self._curve.setData(self._x[: self._n], self._y[: self._n], skipFiniteCheck=True)
        if self._exam_curve is not None:
            self._exam_curve.setData(
                [p[0] for p in self._exam_points], [p[1] * 100.0 for p in self._exam_points]
            )
        markers = list(self._markers)
        if markers == self._drawn_markers:
            return
        # Markers change rarely (new best tile): rebuild their items only then.
        self._drawn_markers = markers
        brushes = [qcolor(tile_colors(v)[0]) for _, _, v in markers]
        self._scatter.setData([m[0] for m in markers], [m[1] for m in markers], brush=brushes)
        for txt in self._marker_texts:
            self._plot.removeItem(txt)
        self._marker_texts = []
        for x, y, v in markers[-6:]:
            txt = pg.TextItem(str(v), color=self._tokens["text_muted"], anchor=(0.5, 1.4))
            txt.setPos(x, y)
            self._plot.addItem(txt)
            self._marker_texts.append(txt)

    def clear(self) -> None:
        """Reset all buffered points and markers and rebuild live plot items."""
        self._n = 0
        self._markers.clear()
        self._dirty = True
        if self._plot is not None:
            self._make_live_items()
            self._apply_style()

    def plot_runs(
        self,
        runs: list[dict[str, Any]],
        selected_run_id: str | None = None,
        metric: str = "agreement",
    ) -> None:
        """Plot epoch curves for all runs with ``selected_run_id`` emphasised (FR-ANA-03)."""
        if self._plot is None:
            self._pending_runs = (runs, selected_run_id, metric)
            if self.isVisible():
                self.ensure_plot()
            return
        import pyqtgraph as pg

        t = self._tokens
        self._plot.clear()
        self._curve = None
        self._exam_curve = None
        if self._legend is not None and self._legend.scene() is not None:
            self._legend.scene().removeItem(self._legend)
        self._legend = None
        key = "val_loss" if metric == "loss" else "val_acc"
        scale = 100.0 if key == "val_acc" else 1.0
        self._plot.setLabel("left", "Val loss" if key == "val_loss" else "Val agreement (%)")
        self._plot.setLabel("bottom", "Epoch")
        self._plot.enableAutoRange()
        bg_pen = pg.mkPen(qcolor(t["accent_inactive"], 110), width=1)
        fg_pen = pg.mkPen(t["text"], width=2.5)
        selected: tuple[list[int], list[float]] | None = None
        for r in runs:
            epochs = r.get("epochs") or []
            if not epochs:
                continue
            xs = [int(e["epoch"]) for e in epochs]
            ys = [float(e.get(key) or 0.0) * scale for e in epochs]
            if r.get("id") == selected_run_id:
                selected = (xs, ys)
            else:
                self._plot.plot(xs, ys, pen=bg_pen)
        if selected is not None:  # drawn last so it sits on top
            self._plot.plot(*selected, pen=fg_pen, symbol="o", symbolSize=5, symbolBrush=t["text"])

    show_experiment_curves = plot_runs
