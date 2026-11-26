"""Interactive 3D neural-network tower with a staged firing sequence (section 4.9).

From bottom to top: the 4×4 board plate (tiles in true perspective, height = value),
the 16 input cells with vertical beams, the hidden layers and four compass output
arrows. Rendering uses QPainter (works identically on GPU and offscreen platforms).

Performance (NFR-UI-03/04):

* Layer grid geometry is computed once per architecture; each frame projects all
  points in one vectorised NumPy call.
* The background connection mesh is capped (≤ 64 lines per layer pair) and drawn
  with a single non-antialiased ``drawLines`` call; semantic paths stay antialiased.
* Fonts are cached; the frame timer only runs while something moves, advances by
  elapsed time (frame-rate independent) and auto-rotation repaints at ≤ 30 Hz.

Visual encoding (FR-VIS-13/14) never relies on colour alone: activation = node size,
decision path = thick glowing line, teacher = ring / dashed path, correction = cross.

Firing sequence (FR-VIS-10), played on the board the network actually saw
(``prev_board``): forward pass layer by layer → decision path → chosen arrow →
teacher ring → hit/miss → board moves. Turbo and reduce-motion show the final state
(FR-VIS-15). The sequence is time-scaled to the training speed so it always finishes
before the next move arrives.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QElapsedTimer, QLineF, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QHideEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QShowEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from nettrainer.core.messages import DecisionPath
from nettrainer.gui.theme import FONT_FAMILY_QT, LIGHT_TOKENS, mix, qcolor, tile_colors

# Output compass positions in tower coordinates (FR-VIS-05)
DIRECTION_ARROWS: tuple[tuple[str, float, float], ...] = (
    ("↑", 0.0, -1.35),  # up at the back
    ("↓", 0.0, 1.35),  # down at the front
    ("←", -1.35, 0.0),  # left on the left
    ("→", 1.35, 0.0),  # right on the right
)

# Firing-sequence stage boundaries as fractions of the animation (FR-VIS-10)
STAGE_FORWARD_END = 0.40
STAGE_PATH_END = 0.58
STAGE_CHOSEN = 0.58
STAGE_TEACHER = 0.68
STAGE_VERDICT = 0.78
STAGE_BOARD = 0.92

MESH_SAMPLES = 5  # max sampled nodes per layer for the faint background mesh
AUTO_ROTATE_RAD_PER_S = 0.18
FRAME_MS_NAVIGATE = 16  # ~60 FPS while the user drags (NFR-UI-03)
FRAME_MS_ANIMATE = 33  # ~30 FPS for the firing sequence and auto-rotation (>= 30 FPS)


def animation_duration_for_speed(speed: float) -> float:
    """Seconds available for the firing sequence at a given speed slider value.

    Mirrors the session pacing ``delay = (1 - speed)^2 * 0.8`` and keeps a margin so
    the sequence completes before the next move. ``0`` means "show final state".

    Example:
        >>> animation_duration_for_speed(1.0), round(animation_duration_for_speed(0.0), 2)
        (0.0, 0.7)
    """
    if speed >= 0.95:
        return 0.0
    interval = max(0.005, ((1.0 - speed) ** 2) * 0.8) + 0.02
    dur = min(0.7, interval * 0.85)
    return dur if dur >= 0.14 else 0.0


def _grid_coords(count: int, span: float = 2.1) -> np.ndarray:
    cols = max(1, math.ceil(math.sqrt(count)))
    rows = max(1, math.ceil(count / cols))
    out = np.zeros((count, 2), dtype=np.float64)
    for i in range(count):
        r, c = divmod(i, cols)
        out[i, 0] = ((c / max(1, cols - 1)) - 0.5) * span if cols > 1 else 0.0
        out[i, 1] = ((r / max(1, rows - 1)) - 0.5) * span if rows > 1 else 0.0
    return out


class Network3DWidget(QWidget):
    """Interactive 3D tower visualisation of the 2048 board and the neural network."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 420)
        self.setMouseTracking(True)

        self._tokens: dict[str, str] = dict(LIGHT_TOKENS)
        self._labels = {
            "board": "Board",
            "input": "Input · {n} cells",
            "layer": "Layer {i} · {n}",
            "output": "Output · 4 moves",
            "hit": "Hit",
            "miss": "Miss",
            "hint": "Drag to rotate · wheel to zoom · double-click to reset",
        }
        self._hidden_sizes: list[int] = [32, 16]
        self._board: list[int] = [0] * 16
        self._prev_board: list[int] = [0] * 16
        self._activations: list[list[float]] = []
        self._probs: list[float] = [0.25, 0.25, 0.25, 0.25]
        self._valid: list[bool] = [True, True, True, True]
        self._net_move: int = 0
        self._teacher_move: int | None = None
        self._agree: bool | None = None
        self._path: DecisionPath = DecisionPath()
        self._teacher_path: DecisionPath | None = None
        self._has_decision = False

        # Camera (FR-VIS-18, FR-VIS-19)
        self._yaw: float = 0.35
        self._pitch: float = 0.62
        self._zoom: float = 1.0
        self._auto_rotate: bool = True
        self._reduce_motion: bool = False
        self._turbo: bool = False
        self._speed: float = 0.5
        self._dragging: bool = False
        self._last_pos: QPointF = QPointF()

        # Animation state (time based)
        self._anim_t: float = 1.0  # 0..1 progress of the firing sequence
        self._anim_duration: float = animation_duration_for_speed(self._speed)
        self._pulse_t: float = 0.0
        self._clock = QElapsedTimer()
        self._clock.start()
        self._last_tick_ms = 0
        self._last_paint_ms = -1000
        self.frames_painted = 0

        self._fonts: dict[tuple[int, bool], QFont] = {}
        self._sprites: dict[tuple[int, int, int], QPixmap] = {}
        self._sprite_tokens: tuple[str, ...] = ()
        self._layer_xz: list[np.ndarray] = []
        self._rebuild_geometry()

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(FRAME_MS_ANIMATE)
        self._timer.timeout.connect(self._on_tick)
        self._schedule()

    # ---- Inspection properties for automated tests (section 16) -------------

    @property
    def hidden_sizes(self) -> list[int]:
        return list(self._hidden_sizes)

    @property
    def animating(self) -> bool:
        return self._anim_t < 1.0

    @property
    def current_state(self) -> dict[str, Any]:
        """Expose the current visual firing state for unit tests."""
        return {
            "hidden_sizes": list(self._hidden_sizes),
            "board": list(self._board),
            "displayed_board": list(self._displayed_board()),
            "net_move": self._net_move,
            "teacher_move": self._teacher_move,
            "agree": self._agree,
            "path_nodes": self._path.nodes,
            "path_edges": self._path.edges,
            "teacher_path_nodes": self._teacher_path.nodes if self._teacher_path else [],
            "red_arrow": self._agree is False,
            "green_ring": self._teacher_move,
            "reduce_motion": self._reduce_motion,
            "anim_t": self._anim_t,
            "timer_active": self._timer.isActive(),
        }

    # ---- Configuration ------------------------------------------------------

    def set_tokens(self, tokens: dict[str, str]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_labels(self, labels: dict[str, str]) -> None:
        self._labels.update(labels)
        self.update()

    def set_reduce_motion(self, reduce: bool) -> None:
        self._reduce_motion = bool(reduce)
        if reduce:
            self._anim_t = 1.0
        self._schedule()
        self.update()

    def set_auto_rotate(self, enabled: bool) -> None:
        self._auto_rotate = bool(enabled)
        if not enabled:
            self._yaw = 0.0  # FR-HUM-02: front-facing when the human plays
        self._schedule()
        self.update()

    def set_turbo(self, turbo: bool) -> None:
        self._turbo = bool(turbo)
        if turbo:
            self._anim_t = 1.0

    def set_speed(self, speed: float) -> None:
        self._speed = float(speed)
        self._anim_duration = animation_duration_for_speed(self._speed)
        self.set_turbo(speed >= 0.95)

    def rebuild(self, hidden_sizes: list[int]) -> None:
        """Rebuild the tower geometry for a new network architecture (FR-VIS-09)."""
        self._hidden_sizes = list(hidden_sizes)
        self._activations = []
        self._path = DecisionPath()
        self._teacher_path = None
        self._rebuild_geometry()
        self.update()

    rebuild_network = rebuild

    def _rebuild_geometry(self) -> None:
        sizes = [16, *self._hidden_sizes]
        self._layer_xz = [_grid_coords(n) for n in sizes]
        out = np.array([[ax, az] for _, ax, az in DIRECTION_ARROWS], dtype=np.float64)
        self._layer_xz.append(out)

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
        prev_board: list[int] | None = None,
    ) -> None:
        """Show a new decision and (re)start the firing sequence."""
        if hidden_sizes is not None and list(hidden_sizes) != self._hidden_sizes:
            self._hidden_sizes = list(hidden_sizes)
            self._rebuild_geometry()
        self._board = list(board[:16])
        self._prev_board = list(prev_board[:16]) if prev_board else list(self._board)
        self._activations = activations
        self._probs = list(probs[:4])
        self._valid = list(valid[:4])
        self._net_move = int(net_move)
        self._teacher_move = teacher_move
        self._agree = agree
        self._path = path
        self._teacher_path = teacher_path
        self._has_decision = True
        instant = self._turbo or self._reduce_motion or self._anim_duration <= 0.0
        self._anim_t = 1.0 if instant else 0.0
        self._schedule()
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 0.35 if self._auto_rotate else 0.0
        self._pitch = 0.62
        self._zoom = 1.0
        self.update()

    # ---- Frame scheduling ---------------------------------------------------

    def _needs_frames(self) -> bool:
        if not self.isVisible():
            return False
        if self._reduce_motion:
            return False
        return self._anim_t < 1.0 or self._auto_rotate or bool(self._path.nodes)

    def _schedule(self) -> None:
        if self._needs_frames():
            if not self._timer.isActive():
                self._last_tick_ms = self._clock.elapsed()
                self._timer.start()
        elif self._timer.isActive():
            self._timer.stop()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._schedule()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def _on_tick(self) -> None:
        now = self._clock.elapsed()
        dt = max(0.0, min(0.1, (now - self._last_tick_ms) / 1000.0))
        self._last_tick_ms = now
        if not self._needs_frames():
            self._timer.stop()
            return
        animating = self._anim_t < 1.0
        if animating:
            dur = self._anim_duration if self._anim_duration > 0 else 0.0001
            self._anim_t = min(1.0, self._anim_t + dt / dur)
        if self._auto_rotate and not self._dragging:
            self._yaw = (self._yaw + AUTO_ROTATE_RAD_PER_S * dt) % (2.0 * math.pi)
        self._pulse_t = (self._pulse_t + 4.0 * dt) % (2.0 * math.pi)
        if now - self._last_paint_ms >= FRAME_MS_ANIMATE - 4:
            self.update()

    # ---- Mouse interaction (FR-VIS-18) --------------------------------------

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
            # Navigation repaints directly (up to display rate, NFR-UI-03).
            if self._clock.elapsed() - self._last_paint_ms >= FRAME_MS_NAVIGATE - 2:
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

    # ---- Projection ---------------------------------------------------------

    def _scale(self) -> float:
        return min(self.width() * 0.24, self.height() * 0.155) * self._zoom

    def _project_arrays(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorised projection → ``(sx, sy, perspective, depth)`` arrays."""
        cy, sy_ = math.cos(self._yaw), math.sin(self._yaw)
        rx = x * cy - z * sy_
        rz = x * sy_ + z * cy
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        ry = y * cp - rz * sp
        rz2 = y * sp + rz * cp
        dist = 9.0
        persp = dist / np.maximum(1.5, dist + rz2)
        scale = self._scale() * persp
        sx = self.width() * 0.5 + rx * scale
        sy = self.height() * 0.5 - ry * scale
        return sx, sy, persp, rz2

    def _project(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        sx, sy, p, _ = self._project_arrays(np.array([x]), np.array([y]), np.array([z]))
        return float(sx[0]), float(sy[0]), float(p[0])

    def _font(self, px: int, bold: bool = False) -> QFont:
        key = (max(6, px), bold)
        f = self._fonts.get(key)
        if f is None:
            f = QFont(FONT_FAMILY_QT)
            f.setPixelSize(key[0])
            f.setBold(bold)
            self._fonts[key] = f
        return f

    def _sprite(self, palette: tuple[QColor, ...], kind: int, alpha16: int, r4: int) -> QPixmap:
        """Return a cached antialiased circle sprite (much cheaper than drawEllipse)."""
        key = (kind, alpha16, r4)
        pm = self._sprites.get(key)
        if pm is None:
            radius = r4 / 4.0
            dpr = 2.0
            side = math.ceil((radius + 1) * 2 * dpr)
            pm = QPixmap(side, side)
            pm.fill(Qt.GlobalColor.transparent)
            sp = QPainter(pm)
            sp.setRenderHint(QPainter.RenderHint.Antialiasing)
            col = QColor(palette[kind])
            col.setAlpha(min(255, alpha16 * 16 + 8))
            sp.setPen(Qt.PenStyle.NoPen)
            sp.setBrush(col)
            sp.drawEllipse(QPointF(side / 2, side / 2), radius * dpr, radius * dpr)
            sp.end()
            pm.setDevicePixelRatio(dpr)
            if len(self._sprites) > 4000:
                self._sprites.clear()
            self._sprites[key] = pm
        return pm

    def _displayed_board(self) -> list[int]:
        # Stages 1–5 run on the board the network saw; step 6 shows the new board.
        if self._has_decision and self._anim_t < STAGE_BOARD:
            return self._prev_board
        return self._board

    # ---- Painting -----------------------------------------------------------

    def paintEvent(self, _event: QPaintEvent) -> None:
        self._last_paint_ms = self._clock.elapsed()
        self.frames_painted += 1
        t = self._tokens
        painter = QPainter(self)

        # Background: soft radial light behind the tower
        w, h = self.width(), self.height()
        grad = QRadialGradient(QPointF(w * 0.5, h * 0.45), max(w, h) * 0.62)
        grad.setColorAt(0.0, QColor(t["scene_glow"]))
        grad.setColorAt(1.0, QColor(t["scene_bg"]))
        painter.fillRect(self.rect(), grad)

        num_hidden = len(self._hidden_sizes)
        total_levels = 3 + num_hidden
        y_levels = [-2.2 + (4.6 * i) / (total_levels - 1) for i in range(total_levels)]
        y_board = y_levels[0]
        layer_ys = y_levels[1:]
        n_layers = len(layer_ys)  # input + hidden + output

        anim = self._anim_t
        has = self._has_decision
        # Stage gates
        fwd = 1.0 if not has else min(1.0, anim / STAGE_FORWARD_END)
        path_prog = (
            1.0
            if not has
            else max(
                0.0,
                min(1.0, (anim - STAGE_FORWARD_END) / (STAGE_PATH_END - STAGE_FORWARD_END)),
            )
        )
        show_chosen = (not has) or anim >= STAGE_CHOSEN
        show_teacher = (not has) or anim >= STAGE_TEACHER
        show_verdict = (not has) or anim >= STAGE_VERDICT
        miss = self._agree is False

        blue = QColor(t["accent_network"])
        orange = QColor(t["accent_path"])
        green = QColor(t["accent_teacher"])
        red = QColor(t["accent_fix"])
        grey = QColor(t["accent_inactive"])

        # Project all layers in one call
        counts = [len(a) for a in self._layer_xz]
        xs = np.concatenate([a[:, 0] for a in self._layer_xz])
        zs = np.concatenate([a[:, 1] for a in self._layer_xz])
        ys = np.concatenate([np.full(c, layer_ys[i]) for i, c in enumerate(counts)])
        sx, sy, persp, depth = self._project_arrays(xs, ys, zs)
        offsets = np.cumsum([0, *counts])
        layer_pts = [
            (sx[offsets[i] : offsets[i + 1]], sy[offsets[i] : offsets[i + 1]])
            for i in range(n_layers)
        ]

        # 1. Board plate and tiles (FR-VIS-02), tiles in perspective
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        corners = np.array([[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]])
        px_, py_, _, _ = self._project_arrays(corners[:, 0], np.full(4, y_board), corners[:, 1])
        painter.setBrush(qcolor(t["board_bg"], 235))
        painter.setPen(QPen(qcolor(t["border"], 160), 1.0))
        painter.drawPolygon(QPolygonF([QPointF(a, b) for a, b in zip(px_, py_, strict=True)]))

        board = self._displayed_board()
        in_xz = self._layer_xz[0]
        input_path = set(self._path.nodes[0]) if (self._path.nodes and path_prog > 0) else set()
        half = 0.3
        tile_x = np.concatenate(
            [[cx - half, cx + half, cx + half, cx - half] for cx in in_xz[:, 0]]
        )
        tile_z = np.concatenate(
            [[cz - half, cz - half, cz + half, cz + half] for cz in in_xz[:, 1]]
        )
        heights = np.repeat(
            [0.02 + (0.018 * (v.bit_length() - 1) if v > 0 else 0.0) for v in board[:16]], 4
        )
        tx, ty, _tp, tdepth = self._project_arrays(tile_x, y_board + heights, tile_z)
        order = np.argsort(-tdepth.reshape(16, 4).mean(axis=1)).tolist()
        in_sx, in_sy = layer_pts[0]
        txl, tyl = tx.tolist(), ty.tolist()
        cx_l = tx.reshape(16, 4).mean(axis=1).tolist()
        cy_l = ty.reshape(16, 4).mean(axis=1).tolist()
        in_x, in_y = in_sx.tolist(), in_sy.tolist()
        # Beams from each tile to its input neuron (FR-VIS-03): one batch + path overlay
        plain = [
            QLineF(cx_l[i], cy_l[i], in_x[i], in_y[i]) for i in range(16) if i not in input_path
        ]
        hot = [QLineF(cx_l[i], cy_l[i], in_x[i], in_y[i]) for i in range(16) if i in input_path]
        painter.setPen(QPen(qcolor(t["accent_inactive"], 70), 0.8))
        painter.drawLines(plain)
        if hot:
            painter.setPen(QPen(qcolor(t["accent_path"], 90), 6.0))
            painter.drawLines(hot)
            painter.setPen(QPen(orange, 2.2))
            painter.drawLines(hot)
        tile_pen = QPen(qcolor(t["border"], 200), 0.8)
        path_pen = QPen(orange, 2.0)
        for idx in order:
            val = board[idx] if idx < len(board) else 0
            b4 = idx * 4
            poly = QPolygonF([QPointF(txl[b4 + k], tyl[b4 + k]) for k in range(4)])
            bg_hex, fg_hex = tile_colors(val)
            painter.setBrush(QColor(bg_hex))
            painter.setPen(path_pen if idx in input_path else tile_pen)
            painter.drawPolygon(poly)
            if val > 0:
                edge = abs(txl[b4 + 1] - txl[b4])
                # Quantised to 2 px steps so rotation does not re-rasterise glyphs.
                size = int(max(8, min(22, edge * (0.42 if val < 1000 else 0.32)))) // 2 * 2
                painter.setFont(self._font(size, True))
                painter.setPen(QColor(fg_hex))
                painter.drawText(
                    QRectF(cx_l[idx] - 40, cy_l[idx] - 14, 80, 28),
                    Qt.AlignmentFlag.AlignCenter,
                    str(val),
                )

        # 2. Background mesh: capped, single non-AA batch
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        mesh: list[QLineF] = []
        for li in range(n_layers - 1):
            sxa, sya = layer_pts[li]
            sxb, syb = layer_pts[li + 1]
            ia = np.linspace(0, len(sxa) - 1, min(MESH_SAMPLES, len(sxa))).astype(int)
            ib = np.linspace(0, len(sxb) - 1, min(MESH_SAMPLES, len(sxb))).astype(int)
            for a in ia:
                for b in ib:
                    mesh.append(QLineF(sxa[a], sya[a], sxb[b], syb[b]))
        # Opaque pre-blended colour: no per-pixel alpha blending on the hot path.
        painter.setPen(QPen(QColor(mix(t["accent_inactive"], t["scene_bg"], 0.22)), 1.0))
        painter.drawLines(mesh)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        def edge_line(li: int, si: int, di: int) -> QLineF | None:
            if li >= n_layers - 1:
                return None
            sxa, sya = layer_pts[li]
            sxb, syb = layer_pts[li + 1]
            if si >= len(sxa) or di >= len(sxb):
                return None
            return QLineF(sxa[si], sya[si], sxb[di], syb[di])

        # 3. Teacher path on a miss: dashed green (FR-VIS-17)
        if self._teacher_path and miss and show_verdict:
            pen = QPen(green, 1.8, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            t_lines = [edge_line(*e) for e in self._teacher_path.edges]
            painter.drawLines([ln for ln in t_lines if ln is not None])

        # 4. Decision path: glow + core, grows upward during its stage (FR-VIS-06)
        if self._path.edges and path_prog > 0:
            visible_layers = path_prog * (n_layers - 1)
            pulse = 1.0 if self._reduce_motion else (0.9 + 0.2 * math.sin(self._pulse_t))
            core_col = red if (miss and show_verdict) else orange
            lines: list[QLineF] = []
            for li, si, di in self._path.edges:
                if li >= visible_layers:
                    continue
                ln = edge_line(li, si, di)
                if ln is None:
                    continue
                frac = min(1.0, visible_layers - li)
                if frac < 1.0:
                    ln = QLineF(ln.p1(), ln.pointAt(frac))
                lines.append(ln)
            glow = QColor(core_col)
            glow.setAlpha(60)
            painter.setPen(QPen(glow, 7.0 * pulse, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLines(lines)
            painter.setPen(
                QPen(core_col, 2.4 * pulse, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            )
            painter.drawLines(lines)

        # 5. Neurons (input + hidden): far → near, size = activation (FR-VIS-14)
        painter.setPen(Qt.PenStyle.NoPen)
        p_min, p_max = float(persp.min()), float(persp.max())
        p_span = max(1e-6, p_max - p_min)
        n_nodes = int(offsets[-2])  # input + hidden nodes (outputs are drawn as arrows)
        act_n = np.zeros(n_nodes)
        on_path = np.zeros(n_nodes, dtype=bool)
        base_r = np.zeros(n_nodes)
        for li in range(n_layers - 1):
            start, n = int(offsets[li]), counts[li]
            base_r[start : start + n] = max(2.6, min(7.5, 46.0 / math.sqrt(max(4, n))))
            acts = self._activations[li] if li < len(self._activations) else []
            if acts and fwd * (n_layers - 1) >= li:  # forward pass reached this layer
                arr = np.abs(np.asarray(acts[:n], dtype=np.float64))
                amax = float(arr.max()) if arr.size else 0.0
                act_n[start : start + len(arr)] = np.clip(arr / (amax or 1.0), 0.0, 1.0)
            if li < len(self._path.nodes) and path_prog * (n_layers - 1) >= li:
                for ni in self._path.nodes[li]:
                    if 0 <= ni < n:
                        on_path[start + ni] = True
        pp = persp[:n_nodes]
        radius = (base_r * 0.45 + base_r * 0.8 * np.sqrt(act_n)) * pp
        radius = np.where(on_path, np.maximum(radius, base_r * 1.05 * pp), radius)
        active = act_n > 0.02
        cue = 0.55 + 0.45 * (pp - p_min) / p_span
        alpha = np.clip(np.where(active | on_path, 1.0, 0.45) * cue * 255, 0, 255).astype(int)
        kind = np.where(on_path, 2, np.where(active, 1, 0))
        palette = (grey, blue, orange)
        order = np.argsort(-depth[:n_nodes], kind="stable")
        sprite_key = (t["accent_network"], t["accent_path"], t["accent_inactive"])
        if sprite_key != self._sprite_tokens:
            self._sprites.clear()
            self._sprite_tokens = sprite_key
        for k in order.tolist():
            r2 = max(2, round(float(radius[k]) * 4))  # quarter-pixel radius buckets
            sprite = self._sprite(palette, int(kind[k]), int(alpha[k]) // 16, r2)
            half_px = sprite.width() / (2 * sprite.devicePixelRatio())
            painter.drawPixmap(QPointF(float(sx[k]) - half_px, float(sy[k]) - half_px), sprite)

        # 6. Output compass arrows (FR-VIS-05, steps 3–5)
        out_sx, out_sy = layer_pts[-1]
        out_start = int(offsets[-2])
        out_order = sorted(range(4), key=lambda d: -float(depth[out_start + d]))
        for d in out_order:
            ox, oy = float(out_sx[d]), float(out_sy[d])
            op = float(persp[out_start + d])
            prob = self._probs[d] if d < len(self._probs) else 0.25
            is_valid = self._valid[d] if d < len(self._valid) else True
            is_chosen = d == self._net_move and show_chosen
            is_teacher = d == self._teacher_move and show_teacher
            osize = (13.0 + 16.0 * prob * fwd) * op * min(1.4, self._zoom)
            symbol = DIRECTION_ARROWS[d][0]
            if not is_valid:  # hollow + strike-through = illegal move
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(qcolor(t["accent_inactive"], 200), 1.4))
                painter.drawEllipse(QPointF(ox, oy), osize * 0.5, osize * 0.5)
                painter.drawLine(
                    QPointF(ox - osize * 0.35, oy + osize * 0.35),
                    QPointF(ox + osize * 0.35, oy - osize * 0.35),
                )
                continue
            if is_chosen and miss and show_verdict:
                fill = QColor(red)
            elif is_chosen:
                fill = QColor(blue)
            else:
                fill = qcolor(t["accent_inactive"], 210)
            if is_chosen:
                glow = QColor(fill)
                glow.setAlpha(55)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(glow)
                painter.drawEllipse(QPointF(ox, oy), osize * 0.85, osize * 0.85)
            if is_teacher:  # green ring = teacher's answer (step 4)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(green, 3.0))
                painter.drawEllipse(QPointF(ox, oy), osize * 0.74, osize * 0.74)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.drawEllipse(QPointF(ox, oy), osize * 0.52, osize * 0.52)
            painter.setFont(self._font(int(osize * 0.55), True))
            painter.setPen(QColor(t["on_accent"]) if is_chosen else QColor(t["surface"]))
            painter.drawText(
                QRectF(ox - osize, oy - osize / 2, osize * 2, osize),
                Qt.AlignmentFlag.AlignCenter,
                symbol,
            )
            if is_chosen and show_verdict and self._agree is not None:
                # Verdict badge: ✕ correction on a miss, ✓ on a hit (shape, not only colour)
                bx, by = ox + osize * 0.48, oy - osize * 0.48
                badge = red if miss else green
                painter.setBrush(badge)
                painter.setPen(QPen(QColor(t["scene_bg"]), 1.5))
                painter.drawEllipse(QPointF(bx, by), 7.5, 7.5)
                painter.setPen(
                    QPen(
                        QColor(t["on_accent"]), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap
                    )
                )
                if miss:
                    painter.drawLine(QPointF(bx - 3, by - 3), QPointF(bx + 3, by + 3))
                    painter.drawLine(QPointF(bx + 3, by - 3), QPointF(bx - 3, by + 3))
                else:
                    painter.drawLine(QPointF(bx - 3.5, by), QPointF(bx - 1, by + 2.8))
                    painter.drawLine(QPointF(bx - 1, by + 2.8), QPointF(bx + 3.5, by - 3))

        # 7. Level labels anchored to each layer on a left rail (FR-VIS-07)
        labels: list[tuple[str, float, float]] = []
        bx_ = float(px_.min())
        labels.append((self._labels["board"], float(py_.mean()), bx_))
        names = [self._labels["input"].format(n=16)]
        names += [
            self._labels["layer"].format(i=i, n=n) for i, n in enumerate(self._hidden_sizes, 1)
        ]
        names.append(self._labels["output"])
        for li, name in enumerate(names):
            lxs, lys = layer_pts[li]
            labels.append((name, float(np.mean(lys)), float(np.min(lxs))))
        painter.setFont(self._font(11, True))
        fm = painter.fontMetrics()
        rail_x = 14.0
        last_y = -1e9
        for text, raw_y, anchor_x in sorted(labels, key=lambda r: r[1]):
            ly = max(raw_y, last_y + 22)  # avoid overlapping chips
            last_y = ly
            tw = fm.horizontalAdvance(text) + 14
            chip = QRectF(rail_x, ly - 10, tw, 20)
            painter.setPen(QPen(qcolor(t["text_muted"], 90), 1.0, Qt.PenStyle.DotLine))
            painter.drawLine(
                QPointF(chip.right() + 2, ly), QPointF(max(chip.right() + 4, anchor_x - 10), ly)
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(t["surface"], 210))
            painter.drawRoundedRect(chip, 6, 6)
            painter.setPen(QColor(t["text_muted"]))
            painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, text)

        # 8. Hint (bottom-right, subtle)
        painter.setFont(self._font(11))
        painter.setPen(qcolor(t["text_muted"], 180))
        painter.drawText(
            QRectF(0, h - 24, w - 12, 20),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            self._labels["hint"],
        )
        painter.end()
