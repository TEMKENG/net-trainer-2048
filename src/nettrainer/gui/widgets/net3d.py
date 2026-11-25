"""Interactive 3D neural network tower view with full firing sequence (section 4.9).

Renders from bottom to top: 4x4 board plate with height-scaled tile blocks,
16-cell input grid with vertical beams, stacked hidden layers, and 4 compass
output arrows. Supports drag rotation, wheel zoom, double-click reset, reduce
motion, turbo mode, and hit/miss firing states (FR-VIS-01..20).
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from nettrainer.core.messages import DecisionPath
from nettrainer.gui.theme import DARK_TOKENS, LIGHT_TOKENS, TILE_COLORS

DIRECTION_ARROWS: tuple[tuple[str, float, float], ...] = (
    ("↑", 0.0, -1.35),  # up at the back (FR-VIS-05)
    ("↓", 0.0, 1.35),  # down at the front
    ("←", -1.35, 0.0),  # left on the left
    ("→", 1.35, 0.0),  # right on the right
)


class Network3DWidget(QWidget):
    """Interactive 3D projected tower visualization of the 2048 board and neural network.

    Uses perspective 3D projection rendered smoothly at 60 FPS with QPainter so it
    works identically with GPU acceleration and under headless ``QT_QPA_PLATFORM=offscreen``.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 420)
        self.setMouseTracking(True)

        self._tokens: dict[str, str] = dict(LIGHT_TOKENS)
        self._hidden_sizes: list[int] = [32, 16]
        self._board: list[int] = [0] * 16
        self._activations: list[list[float]] = []
        self._probs: list[float] = [0.25, 0.25, 0.25, 0.25]
        self._valid: list[bool] = [True, True, True, True]
        self._net_move: int = 0
        self._teacher_move: int | None = None
        self._agree: bool | None = None
        self._path: DecisionPath = DecisionPath()
        self._teacher_path: DecisionPath | None = None

        # Camera state (FR-VIS-18, FR-VIS-19)
        self._yaw: float = 0.0
        self._pitch: float = 0.42
        self._zoom: float = 1.0
        self._auto_rotate: bool = True
        self._reduce_motion: bool = False
        self._turbo: bool = False
        self._dragging: bool = False
        self._last_pos: QPointF = QPointF()

        # Firing sequence animation phase (0.0 .. 1.0)
        self._anim_phase: float = 1.0
        self._pulse_t: float = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 FPS (NFR-UI-03)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # ---- Public inspection properties for automated tests (section 16) -----

    @property
    def hidden_sizes(self) -> list[int]:
        return list(self._hidden_sizes)

    @property
    def current_state(self) -> dict[str, Any]:
        """Expose current visual firing state for unit tests."""
        return {
            "hidden_sizes": list(self._hidden_sizes),
            "board": list(self._board),
            "net_move": self._net_move,
            "teacher_move": self._teacher_move,
            "agree": self._agree,
            "path_nodes": self._path.nodes,
            "path_edges": self._path.edges,
            "teacher_path_nodes": self._teacher_path.nodes if self._teacher_path else [],
            "red_arrow": self._agree is False,
            "green_ring": self._teacher_move,
            "reduce_motion": self._reduce_motion,
        }

    # ---- Configuration & updates -------------------------------------------

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_reduce_motion(self, reduce: bool) -> None:
        self._reduce_motion = bool(reduce)
        self.update()

    def set_auto_rotate(self, enabled: bool) -> None:
        self._auto_rotate = bool(enabled)
        if not enabled:
            self._yaw = 0.0  # FR-HUM-02: front-facing when human plays
        self.update()

    def set_turbo(self, turbo: bool) -> None:
        self._turbo = bool(turbo)

    def rebuild(self, hidden_sizes: list[int]) -> None:
        """Rebuild the tower geometry for a new network architecture (FR-VIS-09)."""
        self._hidden_sizes = list(hidden_sizes)
        self._activations = []
        self._path = DecisionPath()
        self._teacher_path = None
        self.update()

    rebuild_network = rebuild

    def update_state(
        self,
        *,
        board: list[int],
        activations: list[list[float]],
        probs: list[float],
        valid: list[bool],
        net_move: int,
        teacher_move: int | None,
        agree: bool | None,
        path: DecisionPath,
        teacher_path: DecisionPath | None = None,
        hidden_sizes: list[int] | None = None,
    ) -> None:
        """Update board, activations, decision path, and trigger firing sequence."""
        if hidden_sizes is not None and hidden_sizes != self._hidden_sizes:
            self._hidden_sizes = list(hidden_sizes)
        self._board = list(board[:16])
        self._activations = activations
        self._probs = list(probs[:4])
        self._valid = list(valid[:4])
        self._net_move = int(net_move)
        self._teacher_move = teacher_move
        self._agree = agree
        self._path = path
        self._teacher_path = teacher_path
        self._anim_phase = 1.0 if (self._turbo or self._reduce_motion) else 0.0
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 0.0
        self._pitch = 0.42
        self._zoom = 1.0
        self.update()

    # ---- Mouse interaction (FR-VIS-18) -------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_pos = event.position()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            self._yaw += delta.x() * 0.01
            self._pitch = max(0.1, min(1.25, self._pitch + delta.y() * 0.01))
            self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._dragging = False

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        self.reset_camera()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        factor = 1.1 if delta > 0 else 0.9
        self._zoom = max(0.5, min(2.2, self._zoom * factor))
        self.update()

    def _on_tick(self) -> None:
        changed = False
        if not self._reduce_motion:
            if self._auto_rotate and not self._dragging:
                self._yaw = (self._yaw + 0.005) % (2.0 * math.pi)
                changed = True
            if self._anim_phase < 1.0:
                self._anim_phase = min(1.0, self._anim_phase + 0.06)
                changed = True
            self._pulse_t = (self._pulse_t + 0.08) % (2.0 * math.pi)
            if self._path.nodes:
                changed = True
        if changed and self.isVisible():
            self.update()

    # ---- 3D projection & painting ------------------------------------------

    def _project(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Project 3D tower coordinates ``(x, y_height, z_depth)`` onto widget 2D pixels."""
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        rx = x * cy - z * sy
        rz = x * sy + z * cy

        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        ry = y * cp - rz * sp
        rz2 = y * sp + rz * cp

        dist = 9.0
        persp = dist / max(1.5, dist + rz2)
        scale = min(self.width(), self.height()) * 0.145 * self._zoom * persp
        sx = self.width() * 0.54 + rx * scale
        sy_px = self.height() * 0.56 - ry * scale
        return sx, sy_px, persp

    @staticmethod
    def _grid_positions(count: int) -> list[tuple[float, float]]:
        cols = max(1, math.ceil(math.sqrt(count)))
        rows = max(1, math.ceil(count / cols))
        coords: list[tuple[float, float]] = []
        span = 2.1
        for i in range(count):
            r, c = divmod(i, cols)
            x = ((c / max(1, cols - 1)) - 0.5) * span if cols > 1 else 0.0
            z = ((r / max(1, rows - 1)) - 0.5) * span if rows > 1 else 0.0
            coords.append((x, z))
        return coords

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        tokens = self._tokens or DARK_TOKENS
        painter.fillRect(self.rect(), QColor(tokens["scene_bg"]))

        num_hidden = len(self._hidden_sizes)
        # Fixed tower height from y = -2.2 (board) to y = +2.4 (output) (FR-VIS-04)
        total_levels = 3 + num_hidden  # board, input, hidden..., output
        y_levels = [-2.2 + (4.6 * i) / (total_levels - 1) for i in range(total_levels)]
        y_board = y_levels[0]
        y_input = y_levels[1]
        y_hiddens = y_levels[2:-1]
        y_output = y_levels[-1]

        blue = QColor(tokens["accent_network"])
        orange = QColor(tokens["accent_path"])
        green = QColor(tokens["accent_teacher"])
        red = QColor(tokens["accent_fix"])
        grey = QColor(tokens["accent_inactive"])
        text_col = QColor(tokens["text"])

        # 1. Board plate & 4x4 tiles (FR-VIS-02)
        plate_corners = [
            self._project(-1.45, y_board, -1.45),
            self._project(1.45, y_board, -1.45),
            self._project(1.45, y_board, 1.45),
            self._project(-1.45, y_board, 1.45),
        ]
        painter.setBrush(QColor(tokens["surface"]))
        painter.setPen(QPen(QColor(tokens["border"]), 1.2))
        painter.drawPolygon(QPolygonF([QPointF(p[0], p[1]) for p in plate_corners]))

        input_coords = self._grid_positions(16)
        input_path_set = set(self._path.nodes[0]) if self._path.nodes else set()

        for idx in range(16):
            val = self._board[idx] if idx < len(self._board) else 0
            gx, gz = input_coords[idx]
            h = 0.05 + (0.045 * (val.bit_length() - 1) if val > 0 else 0.0)
            bx, by, bp = self._project(gx, y_board + h, gz)
            ix, iy, _ = self._project(gx, y_input, gz)

            # Vertical beam from cell to input neuron (FR-VIS-03)
            beam_col = (
                orange
                if idx in input_path_set
                else QColor(grey.red(), grey.green(), grey.blue(), 70)
            )
            painter.setPen(QPen(beam_col, 2.2 if idx in input_path_set else 0.8))
            painter.drawLine(QPointF(bx, by), QPointF(ix, iy))

            bg_hex, fg_hex = TILE_COLORS.get(val, ("#3C3A32", "#F9F6F2"))
            tile_sz = 18.0 * bp * self._zoom
            painter.setBrush(QColor(bg_hex))
            painter.setPen(
                QPen(
                    orange if idx in input_path_set else QColor(tokens["border"]),
                    1.5 if idx in input_path_set else 0.7,
                )
            )
            painter.drawRoundedRect(
                QRectF(bx - tile_sz / 2, by - tile_sz / 2, tile_sz, tile_sz), 3.0, 3.0
            )
            if val > 0:
                f = QFont("Segoe UI", max(7, int(7.5 * bp)))
                f.setBold(True)
                painter.setFont(f)
                painter.setPen(QColor(fg_hex))
                painter.drawText(
                    QRectF(bx - tile_sz, by - tile_sz / 2, tile_sz * 2, tile_sz),
                    Qt.AlignmentFlag.AlignCenter,
                    str(val),
                )

        # Build projected positions for all network layers (input + hidden + output)
        layer_sizes = [16, *self._hidden_sizes, 4]
        layer_ys = [y_input, *y_hiddens, y_output]
        layer_pts: list[list[tuple[float, float, float]]] = []
        for li, sz in enumerate(layer_sizes):
            if li == len(layer_sizes) - 1:
                pts = [self._project(ax, y_output, az) for _, ax, az in DIRECTION_ARROWS]
            else:
                coords = self._grid_positions(sz)
                pts = [self._project(cx, layer_ys[li], cz) for cx, cz in coords]
            layer_pts.append(pts)

        # 2. Connections (faint rest lines + orange decision path + optional green teacher path + red miss wave)
        path_edges = {(e[0], e[1], e[2]) for e in self._path.edges}
        tpath_edges = (
            {(e[0], e[1], e[2]) for e in self._teacher_path.edges} if self._teacher_path else set()
        )
        miss_wave = self._agree is False

        faint_pen = QPen(QColor(grey.red(), grey.green(), grey.blue(), 32), 0.6)
        for li in range(len(layer_pts) - 1):
            src_pts = layer_pts[li]
            dst_pts = layer_pts[li + 1]
            # Sample faint background mesh so 60 FPS holds easily for 4x64 (NFR-UI-03)
            step_s = max(1, len(src_pts) // 16)
            step_d = max(1, len(dst_pts) // 16)
            painter.setPen(faint_pen)
            for si in range(0, len(src_pts), step_s):
                sx, sy, _ = src_pts[si]
                for di in range(0, len(dst_pts), step_d):
                    dx, dy, _ = dst_pts[di]
                    painter.drawLine(QPointF(sx, sy), QPointF(dx, dy))

        # Teacher path on miss (FR-VIS-17: green and thinner)
        if tpath_edges and miss_wave:
            painter.setPen(QPen(green, 1.5))
            for li, si, di in tpath_edges:
                if (
                    li < len(layer_pts) - 1
                    and si < len(layer_pts[li])
                    and di < len(layer_pts[li + 1])
                ):
                    sx, sy, _ = layer_pts[li][si]
                    dx, dy, _ = layer_pts[li + 1][di]
                    painter.drawLine(QPointF(sx, sy), QPointF(dx, dy))

        # Decision path (orange, thick, pulsing unless reduce_motion)
        pulse = 1.0 if self._reduce_motion else (0.85 + 0.35 * math.sin(self._pulse_t))
        edge_color = red if (miss_wave and self._anim_phase > 0.7) else orange
        painter.setPen(QPen(edge_color, 2.6 * pulse))
        for li, si, di in path_edges:
            if li < len(layer_pts) - 1 and si < len(layer_pts[li]) and di < len(layer_pts[li + 1]):
                sx, sy, _ = layer_pts[li][si]
                dx, dy, _ = layer_pts[li + 1][di]
                painter.drawLine(QPointF(sx, sy), QPointF(dx, dy))

        # 3. Neurons for input and hidden layers (FR-VIS-04, Step 1 & 2)
        for li in range(len(layer_pts) - 1):
            pts = layer_pts[li]
            acts = self._activations[li] if li < len(self._activations) else []
            pnodes = set(self._path.nodes[li]) if li < len(self._path.nodes) else set()
            base_r = max(2.8, min(6.5, 42.0 / math.sqrt(max(4, len(pts)))))
            for ni, (px, py, persp) in enumerate(pts):
                act = acts[ni] if ni < len(acts) else 0.0
                on_path = ni in pnodes
                radius = base_r * persp * (1.25 if on_path else (1.0 + 0.5 * min(1.0, act)))
                if on_path:
                    col = orange
                elif act > 0.01:
                    col = blue
                else:
                    col = grey
                painter.setBrush(col)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(px, py), radius, radius)

        # 4. Output compass arrows (FR-VIS-05, Steps 3-5)
        out_pts = layer_pts[-1]
        for d, (symbol, _, _) in enumerate(DIRECTION_ARROWS):
            px, py, persp = out_pts[d]
            prob = self._probs[d] if d < len(self._probs) else 0.25
            is_valid = self._valid[d] if d < len(self._valid) else True
            is_chosen = d == self._net_move
            is_teacher = d == self._teacher_move

            size = (14.0 + 14.0 * prob) * persp
            if not is_valid:
                col = QColor(grey.red(), grey.green(), grey.blue(), 90)
            elif is_chosen and self._agree is False:
                col = red
            elif is_chosen:
                col = blue
            else:
                col = grey

            # Green ring around teacher's answer (Step 4)
            if is_teacher:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(green, 3.0))
                painter.drawEllipse(QPointF(px, py), size * 0.78, size * 0.78)

            painter.setBrush(col)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(px, py), size * 0.55, size * 0.55)
            f = QFont("Segoe UI", max(9, int(size * 0.55)))
            f.setBold(True)
            painter.setFont(f)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(
                QRectF(px - size, py - size / 2, size * 2, size),
                Qt.AlignmentFlag.AlignCenter,
                symbol,
            )

        # 5. Left-edge level labels (FR-VIS-07)
        labels: list[tuple[str, float]] = [
            ("Board", y_board),
            ("Input · 16 cells", y_input),
        ]
        for hi, width in enumerate(self._hidden_sizes, start=1):
            labels.append((f"Layer {hi} · {width}", y_hiddens[hi - 1]))
        labels.append(("Output · 4 moves", y_output))

        painter.setFont(QFont("Segoe UI", 9))
        painter.setPen(text_col)
        for text, ly in labels:
            _, sy, _ = self._project(-2.3, ly, 0.0)
            painter.drawText(QRectF(10, sy - 10, 130, 20), Qt.AlignmentFlag.AlignVCenter, text)
