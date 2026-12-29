"""Shared custom-painted UI components split into ``icons.py`` and ``charts.py``."""

from __future__ import annotations

from nettrainer.gui.theme import FONT_LG
from nettrainer.gui.widgets.common.charts import (
    Card,
    KpiTile,
    LegendWidget,
    ProbabilityBars,
    SegmentedBars,
)
from nettrainer.gui.widgets.common.icons import (
    StatusDot,
    TileBadge,
    caption,
    divider,
    make_icon,
    ui_font,
)

__all__ = [
    "FONT_LG",
    "Card",
    "KpiTile",
    "LegendWidget",
    "ProbabilityBars",
    "SegmentedBars",
    "StatusDot",
    "TileBadge",
    "caption",
    "divider",
    "make_icon",
    "ui_font",
]
