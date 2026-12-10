"""Live training session package (re-exports public API from split modules)."""

from __future__ import annotations

from nettrainer.core.session.cli import cli_main
from nettrainer.core.session.live import (
    MOVE_EVENT_MIN_INTERVAL,
    RECORD_MIN_INTERVAL,
    EventCallback,
    LiveSession,
)

__all__ = [
    "MOVE_EVENT_MIN_INTERVAL",
    "RECORD_MIN_INTERVAL",
    "EventCallback",
    "LiveSession",
    "cli_main",
]
