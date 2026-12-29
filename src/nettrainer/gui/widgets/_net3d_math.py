"""Constants, 3D geometry/projection math, and label painting helpers for ``Network3DWidget``."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from nettrainer.gui.theme import qcolor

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
    """Arrange ``count`` neuron positions evenly on a centered 2D square grid."""
    cols = max(1, math.ceil(math.sqrt(count)))
    rows = max(1, math.ceil(count / cols))
    out = np.zeros((count, 2), dtype=np.float64)
    for i in range(count):
        r, c = divmod(i, cols)
        out[i, 0] = ((c / max(1, cols - 1)) - 0.5) * span if cols > 1 else 0.0
        out[i, 1] = ((r / max(1, rows - 1)) - 0.5) * span if rows > 1 else 0.0
    return out


def project_points(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    yaw: float,
    pitch: float,
    scale_base: float,
    width: float,
    height: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised perspective projection -> ``(sx, sy, perspective, depth)`` arrays."""
    cy, sy_ = math.cos(yaw), math.sin(yaw)
    rx = x * cy - z * sy_
    rz = x * sy_ + z * cy
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = y * cp - rz * sp
    rz2 = y * sp + rz * cp
    dist = 9.0
    persp = dist / np.maximum(1.5, dist + rz2)
    scale = scale_base * persp
    sx = width * 0.5 + rx * scale
    sy = height * 0.5 - ry * scale
    return sx, sy, persp, rz2


def draw_level_labels(
    painter: QPainter,
    *,
    tokens: dict[str, str],
    labels_map: dict[str, str],
    hidden_sizes: list[int],
    board_px: np.ndarray,
    board_py: np.ndarray,
    layer_pts: list[tuple[np.ndarray, np.ndarray]],
    font_fn: Callable[[int, bool], QFont],
    width: int,
    height: int,
) -> None:
    """Paint level chips on the left rail and the interaction hint at bottom-right."""
    labels: list[tuple[str, float, float]] = []
    labels.append((labels_map["board"], float(board_py.mean()), float(board_px.min())))
    names = [labels_map["input"].format(n=16)]
    names += [labels_map["layer"].format(i=i, n=n) for i, n in enumerate(hidden_sizes, 1)]
    names.append(labels_map["output"])
    for li, name in enumerate(names):
        lxs, lys = layer_pts[li]
        labels.append((name, float(np.mean(lys)), float(np.min(lxs))))
    painter.setFont(font_fn(11, True))
    fm = painter.fontMetrics()
    rail_x = 14.0
    last_y = -1e9
    for text, raw_y, anchor_x in sorted(labels, key=lambda r: r[1]):
        ly = max(raw_y, last_y + 22)  # avoid overlapping chips
        last_y = ly
        tw = fm.horizontalAdvance(text) + 14
        chip = QRectF(rail_x, ly - 10, tw, 20)
        painter.setPen(QPen(qcolor(tokens["text_muted"], 90), 1.0, Qt.PenStyle.DotLine))
        painter.drawLine(
            QPointF(chip.right() + 2, ly), QPointF(max(chip.right() + 4, anchor_x - 10), ly)
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(tokens["surface"], 210))
        painter.drawRoundedRect(chip, 6, 6)
        painter.setPen(QColor(tokens["text_muted"]))
        painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, text)

    painter.setFont(font_fn(11, False))
    painter.setPen(qcolor(tokens["text_muted"], 180))
    painter.drawText(
        QRectF(0, height - 24, width - 12, 20),
        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        labels_map["hint"],
    )
