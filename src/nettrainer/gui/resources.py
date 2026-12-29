"""Resource path resolver compatible with both source checkouts and PyInstaller bundles."""

from __future__ import annotations

import sys
from pathlib import Path


def gui_asset_path(*parts: str) -> Path:
    """Resolve a path inside ``nettrainer/gui`` for source or frozen ``_MEIPASS`` builds."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(sys._MEIPASS) / "nettrainer" / "gui" / Path(*parts)
        if bundled.exists():
            return bundled
    return Path(__file__).resolve().parent / Path(*parts)
