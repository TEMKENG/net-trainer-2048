"""Custom Parallel Coordinates and Interaction Heat Map widgets (FR-ANA-02, FR-ANA-06)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from nettrainer.gui.theme import LIGHT_TOKENS


class ParallelCoordinatesWidget(QWidget):
    """TensorBoard HParams-style parallel coordinates chart; click selects a run."""

    run_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(190)
        self._runs: list[dict[str, Any]] = []
        self._metric: str = "agreement"
        self._selected_id: str | None = None
        self._tokens = dict(LIGHT_TOKENS)
        self._polylines: list[tuple[str, list[QPointF]]] = []

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_data(
        self,
        runs: list[dict[str, Any]],
        metric: str = "agreement",
        selected_run_id: str | None = None,
    ) -> None:
        self._runs = list(runs)
        self._metric = metric
        self._selected_id = selected_run_id
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        best_id: str | None = None
        best_dist = 18.0
        for run_id, pts in self._polylines:
            for p in pts:
                d = (p.x() - pos.x()) ** 2 + (p.y() - pos.y()) ** 2
                if d < best_dist**2:
                    best_dist = d**0.5
                    best_id = run_id
        if best_id is not None:
            self._selected_id = best_id
            self.run_selected.emit(best_id)
            self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(self._tokens["surface"]))
        self._polylines.clear()

        valid_runs = [r for r in self._runs if r.get("status") == "done"]
        if not valid_runs:
            painter.setPen(QColor(self._tokens["text_muted"]))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Run an experiment sweep to view parallel coordinates.",
            )
            painter.end()
            return

        metric_key = {"agreement": "val_acc", "loss": "val_loss", "score": "score_mean"}.get(
            self._metric, "val_acc"
        )
        axes = ["optimizer", "lr", "batch_size", "hidden", metric_key]
        pad_x, pad_top, pad_bot = 36.0, 26.0, 22.0
        w = max(10.0, self.width() - 2 * pad_x)
        h = max(10.0, self.height() - pad_top - pad_bot)
        xs = [pad_x + w * i / max(1, len(axes) - 1) for i in range(len(axes))]

        # Build value mappings per axis
        axis_maps: list[dict[str, float]] = []
        for ax in axes:
            if ax == metric_key:
                vals = [float(r.get(ax) or 0.0) for r in valid_runs]
                lo, hi = min(vals), max(vals)
                span = max(hi - lo, 1e-9)
                axis_maps.append({str(v): (v - lo) / span for v in vals})
            else:
                distinct = sorted({str(r["config"].get(ax)) for r in valid_runs})
                denom = max(1, len(distinct) - 1)
                axis_maps.append({v: i / denom for i, v in enumerate(distinct)})

        # Draw vertical axes
        painter.setPen(QPen(QColor(self._tokens["border"]), 1))
        painter.setFont(QFont("Segoe UI", 9))
        for ax, x in zip(axes, xs, strict=True):
            painter.drawLine(QPointF(x, pad_top), QPointF(x, pad_top + h))
            painter.setPen(QColor(self._tokens["text_muted"]))
            painter.drawText(QRectF(x - 36, 4, 72, 18), Qt.AlignmentFlag.AlignCenter, ax)
            painter.setPen(QPen(QColor(self._tokens["border"]), 1))

        # Draw run lines
        m_vals = [float(r.get(metric_key) or 0.0) for r in valid_runs]
        m_lo, m_hi = min(m_vals), max(m_vals)
        m_span = max(m_hi - m_lo, 1e-9)

        for r in valid_runs:
            pts: list[QPointF] = []
            for ax, x, amap in zip(axes, xs, axis_maps, strict=True):
                raw = str(r.get(ax) if ax == metric_key else r["config"].get(ax))
                norm = amap.get(raw, 0.5)
                y = pad_top + h * (1.0 - norm)
                pts.append(QPointF(x, y))
            self._polylines.append((r["id"], pts))

            mv = float(r.get(metric_key) or 0.0)
            score_norm = (mv - m_lo) / m_span
            if self._metric == "loss":
                score_norm = 1.0 - score_norm

            is_sel = r["id"] == self._selected_id
            color = (
                QColor(self._tokens["accent_path"])
                if is_sel
                else QColor(self._tokens["accent_network"])
            )
            if not is_sel:
                color.setAlpha(int(60 + 180 * score_norm))
            painter.setPen(QPen(color, 3.0 if is_sel else 1.5))
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])

        painter.end()


class HeatmapWidget(QWidget):
    """2D interaction heat map for two selectable experiment settings (FR-ANA-06)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(140)
        self._data: dict[str, Any] = {}
        self._tokens = dict(LIGHT_TOKENS)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_heatmap(self, data: dict[str, Any]) -> None:
        self._data = dict(data)
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(self._tokens["surface"]))

        matrix = self._data.get("matrix") or []
        vals_a = self._data.get("values_a") or []
        vals_b = self._data.get("values_b") or []
        if not matrix or not vals_a or not vals_b:
            painter.setPen(QColor(self._tokens["text_muted"]))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Select two different varying settings to view interactions.",
            )
            painter.end()
            return

        flat = [v for row in matrix for v in row if v is not None]
        lo = min(flat) if flat else 0.0
        hi = max(flat) if flat else 1.0
        span = max(hi - lo, 1e-9)

        pad_l, pad_t = 68.0, 24.0
        cw = max(24.0, (self.width() - pad_l - 12.0) / len(vals_b))
        ch = max(22.0, (self.height() - pad_t - 12.0) / len(vals_a))

        painter.setFont(QFont("Segoe UI", 9))
        for j, vb in enumerate(vals_b):
            painter.setPen(QColor(self._tokens["text_muted"]))
            painter.drawText(
                QRectF(pad_l + j * cw, 2, cw, 20),
                Qt.AlignmentFlag.AlignCenter,
                str(vb),
            )

        for i, va in enumerate(vals_a):
            painter.setPen(QColor(self._tokens["text_muted"]))
            painter.drawText(
                QRectF(4, pad_t + i * ch, pad_l - 8, ch),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                str(va),
            )
            for j, val in enumerate(matrix[i]):
                rect = QRectF(pad_l + j * cw + 1, pad_t + i * ch + 1, cw - 2, ch - 2)
                if val is None:
                    painter.setBrush(QColor(self._tokens["surface_alt"]))
                    painter.setPen(QPen(QColor(self._tokens["border"]), 1))
                    painter.drawRect(rect)
                    continue
                norm = (val - lo) / span
                c = QColor(self._tokens["accent_network"])
                c.setAlpha(int(45 + 190 * norm))
                painter.setBrush(c)
                painter.setPen(QPen(QColor(self._tokens["border"]), 1))
                painter.drawRect(rect)
                painter.setPen(QColor(self._tokens["text"]))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{val:.3f}")
        painter.end()
