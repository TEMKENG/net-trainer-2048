"""Lightweight worker bootstrap imported by spawned subprocesses.

Lives outside ``nettrainer.gui`` so a spawned worker process on Windows never
imports PySide6, PyQtGraph, or OpenGL before starting PyTorch and the session.
"""

from __future__ import annotations

import importlib
from multiprocessing.connection import Connection
from typing import Any


def run_worker_bootstrap(conn: Connection, settings_dict: dict[str, Any]) -> None:
    """Import and execute ``nettrainer.worker.main.run_worker`` in the child process."""
    mod = importlib.import_module("nettrainer.worker.main")
    mod.run_worker(conn, settings_dict)
