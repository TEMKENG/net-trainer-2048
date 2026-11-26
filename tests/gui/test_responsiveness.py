"""UI responsiveness under load (NFR-UI-04, requirements section 5 test procedure).

A 5 ms precise timer runs in the UI thread while the real worker trains in turbo
mode (Live tab with the 3D view visible = worst case) and while an 8-run sweep runs.
No tick may arrive more than ``NT_RESP_MAX_LATE_MS`` (default 50 ms) late.

Durations scale via environment variables so CI can run a short version:
``NT_RESP_TURBO_S`` (default 60) — set e.g. ``NT_RESP_TURBO_S=10`` in CI.
Marked ``slow``; skip with ``-m "not slow"``.
"""

from __future__ import annotations

import os
import statistics
from collections.abc import Iterator

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QElapsedTimer, Qt, QTimer

from nettrainer.core.config import SearchSpace
from nettrainer.gui.main import MainWindow

TURBO_S = float(os.environ.get("NT_RESP_TURBO_S", "60"))
MAX_LATE_MS = float(os.environ.get("NT_RESP_MAX_LATE_MS", "50"))


class LatenessProbe:
    """Measures how late a 5 ms PreciseTimer fires in the UI thread."""

    def __init__(self) -> None:
        self.timer = QTimer()
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(5)
        self.timer.timeout.connect(self._tick)
        self.clock = QElapsedTimer()
        self.late: list[float] = []
        self._last = 0

    def start(self) -> None:
        self.late.clear()
        self.clock.start()
        self._last = self.clock.nsecsElapsed()
        self.timer.start()

    def stop(self) -> None:
        self.timer.stop()

    def _tick(self) -> None:
        now = self.clock.nsecsElapsed()
        self.late.append((now - self._last) / 1e6 - 5.0)
        self._last = now

    def summary(self) -> str:
        s = sorted(self.late) or [0.0]
        return (
            f"ticks={len(s)} mean={statistics.mean(s):.1f} p99={s[int(0.99 * (len(s) - 1))]:.1f} "
            f"max={s[-1]:.1f} ms, >{MAX_LATE_MS:.0f} ms: {sum(x > MAX_LATE_MS for x in s)}"
        )


@pytest.fixture()
def window(qtbot: object) -> Iterator[MainWindow]:
    win = MainWindow(start_backend=True, show_tour=False)
    qtbot.addWidget(win)  # type: ignore[attr-defined]
    win.resize(1360, 820)
    win.show()
    with qtbot.waitSignal(win.backend.ready, timeout=120_000):  # type: ignore[attr-defined]
        pass
    yield win
    win.backend.stop_backend()


@pytest.mark.slow
def test_turbo_training_keeps_ui_timer_on_time(window: MainWindow, qtbot: object) -> None:
    window.tabs.setCurrentIndex(0)  # 3D network view visible = worst case
    window.live_view.speed_slider.setValue(100)  # turbo
    probe = LatenessProbe()
    window.backend.run()
    qtbot.wait(1500)  # type: ignore[attr-defined]  # warm-up: first moves and plot creation
    probe.start()
    qtbot.wait(int(TURBO_S * 1000))  # type: ignore[attr-defined]
    probe.stop()
    window.backend.pause()
    print(
        "turbo:",
        probe.summary(),
        "| events received",
        window.backend.events_received,
        "dispatched",
        window.backend.events_dispatched,
    )
    assert window.live_view.net3d.frames_painted > TURBO_S * 10  # view kept animating
    assert max(probe.late) <= MAX_LATE_MS, probe.summary()


@pytest.mark.slow
def test_eight_run_sweep_keeps_ui_timer_on_time(window: MainWindow, qtbot: object) -> None:
    window.tabs.setCurrentIndex(1)
    space = SearchSpace(
        optimizer=["adam", "sgd"],
        lr=[0.003, 0.01],
        batch_size=[32, 64],
        hidden=[[32, 16]],
        epochs=[2],
        teacher=["corner"],
        depth=[1],
        samples=200,
    )
    probe = LatenessProbe()
    probe.start()
    with qtbot.waitSignal(window.backend.sweep_done, timeout=300_000):  # type: ignore[attr-defined]
        window.backend.start_sweep(space)
    probe.stop()
    print("sweep:", probe.summary())
    assert len(window.exp_view._runs) == 8
    assert max(probe.late) <= MAX_LATE_MS, probe.summary()
