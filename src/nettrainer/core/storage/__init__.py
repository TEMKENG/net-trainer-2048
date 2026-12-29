"""SQLite persistence and data-folder file management (D-06, ARC-07).

Only this package touches the SQLite database and the data directory.
Split into ``schema.py``, ``games.py``, and ``sweeps.py`` so agents working
on game records and experiment sweeps rarely edit the same file.
"""

from __future__ import annotations

from nettrainer.core.storage.games import GameStorageMixin
from nettrainer.core.storage.schema import (
    SCHEMA_SQL,
    TILE_LADDER_VALUES,
    StorageBase,
    StorageBusyError,
    utc_now_iso,
)
from nettrainer.core.storage.sweeps import SweepStorageMixin


class Storage(GameStorageMixin, SweepStorageMixin, StorageBase):
    """SQLite and filesystem storage manager for 2048 Net Trainer.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as d:
        ...     s = Storage(Path(d))
        ...     s.close()
    """


__all__ = ["SCHEMA_SQL", "TILE_LADDER_VALUES", "Storage", "StorageBusyError", "utc_now_iso"]
