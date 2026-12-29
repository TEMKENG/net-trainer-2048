#!/usr/bin/env python3
"""Generate a crisp multi-size 2048 Net Trainer icon (`.ico` and `.png`)."""

from __future__ import annotations

import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QLinearGradient, QPainter, QPixmap


def render_icon(size: int) -> bytes:
    """Render a square ``size x size`` PNG icon of a stylized 2048 tile."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    pad = size * 0.06
    rect = QRectF(pad, pad, size - 2 * pad, size - 2 * pad)
    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#2563EB"))
    grad.setColorAt(1.0, QColor("#0F172A"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(grad)
    p.drawRoundedRect(rect, size * 0.22, size * 0.22)

    # Accent dot representing the teacher/decision path
    dot_r = size * 0.09
    p.setBrush(QColor("#F97316"))
    p.drawEllipse(QRectF(size * 0.72 - dot_r, size * 0.22 - dot_r, dot_r * 2, dot_r * 2))

    # Centered "2048" label for >= 32px, "2K" for tiny 16px
    font = QFont("Segoe UI")
    font.setBold(True)
    font.setPixelSize(max(7, int(size * (0.28 if size >= 32 else 0.42))))
    p.setFont(font)
    p.setPen(QColor("#F8FAFC"))
    text = "2048" if size >= 32 else "2K"
    p.drawText(rect.translated(0, size * 0.04), Qt.AlignmentFlag.AlignCenter, text)
    p.end()

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    pm.save(buf, "PNG")
    return bytes(buf.data().data())


def write_ico(out_path: Path, sizes: tuple[int, ...] = (16, 32, 48, 256)) -> None:
    """Pack multiple PNG frames into a standard Windows `.ico` file."""
    pngs = [(s, render_icon(s)) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = bytearray()
    payload = bytearray()
    for s, data in pngs:
        dim = 0 if s >= 256 else s
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + bytes(entries) + bytes(payload))


def main() -> None:
    """Generate icon assets in ``packaging/assets`` and ``src/nettrainer/gui/assets``."""
    _app = QGuiApplication.instance() or QGuiApplication([])
    root = Path(__file__).resolve().parent.parent
    ico_pkg = root / "packaging" / "assets" / "nettrainer.ico"
    write_ico(ico_pkg)
    png_pkg = root / "packaging" / "assets" / "nettrainer.png"
    png_pkg.write_bytes(render_icon(256))
    print(f"Wrote {ico_pkg} ({ico_pkg.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
