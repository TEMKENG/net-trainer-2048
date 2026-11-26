"""Shared pytest fixtures.

Every test runs hermetically: UI settings go to a temporary INI file and the data
directory to a temporary folder, so the developer's real QSettings (registry on
Windows) and data folder are never read or modified.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _hermetic_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("NETTRAINER_SETTINGS_FILE", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("NETTRAINER_DATA_DIR", str(tmp_path / "data"))
    yield
