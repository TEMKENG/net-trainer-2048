"""Headless Qt GUI tests covering themes, translations, 3D view, and experiments UI."""

from __future__ import annotations

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from nettrainer.core.messages import DecisionPath
from nettrainer.gui.i18n import check_missing_translations
from nettrainer.gui.main import MainWindow
from nettrainer.gui.theme import DARK_TOKENS, LIGHT_TOKENS, contrast_ratio


def test_translations_complete() -> None:
    """CI check FR-I18N-07: German and French must translate every English string."""
    assert check_missing_translations() == {}


def test_theme_contrast_ratios() -> None:
    """FR-THM-06: text contrast ratio must be >= 4.5:1 in both themes."""
    for tokens in (LIGHT_TOKENS, DARK_TOKENS):
        assert contrast_ratio(tokens["text"], tokens["bg"]) >= 4.5
        assert contrast_ratio(tokens["text"], tokens["surface"]) >= 4.5
        assert contrast_ratio(tokens["text_muted"], tokens["surface"]) >= 4.5


@pytest.mark.parametrize("lang", ["de", "en", "fr"])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_mainwindow_starts_and_switches_controls(qtbot: object, lang: str, theme: str) -> None:
    win = MainWindow(start_backend=False)
    qtbot.addWidget(win)  # type: ignore[attr-defined]
    win.translator.set_language(lang)
    win.theme_manager.set_mode(theme)

    assert win.tabs.count() == 2

    # Verify 3D scene updates for hit and miss and rebuilds cleanly
    win.live_view.net3d.update_state(
        board=[2, 4, 0, 0] + [0] * 12,
        valid=[True, True, True, True],
        probs=[0.5, 0.2, 0.2, 0.1],
        activations=[[0.1] * 16, [0.5] * 32, [0.5] * 16, [0.5, 0.2, 0.2, 0.1]],
        path=DecisionPath(nodes=[[0], [0], [0], [0]], edges=[[0, 0, 0]]),
        teacher_path=None,
        net_move=0,
        teacher_move=2,
        agree=False,
    )
    assert win.live_view.net3d.current_state["red_arrow"] is True
    win.live_view.net3d.rebuild([24, 12, 8])
    assert win.live_view.net3d.hidden_sizes == [24, 12, 8]

    # Verify multi-select updates run count in Experiments
    assert win.exp_view.current_run_count() == 1
    assert win.exp_view.run_count_lbl.text().startswith("1 ")  # translated "1 run"
    win.exp_view.lr_grp._buttons[0][0].setChecked(True)  # add a second learning rate
    assert win.exp_view.current_run_count() == 2
    win.close()


def test_gui_module_does_not_import_torch() -> None:
    """D-13 / ARC-06: verify nettrainer.gui imports cleanly without pulling in torch."""
    import subprocess

    code = "import sys; sys.modules['torch'] = None; import nettrainer.gui.main; print('OK')"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_local_backend_worker_starts_steps_and_handles_keys(
    qtbot: object, tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end regression test: real LocalBackend worker spawns, steps, and keyPressEvent works."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    monkeypatch.setenv("NETTRAINER_DATA_DIR", str(tmp_path))
    win = MainWindow(start_backend=True, show_tour=False)
    qtbot.addWidget(win)  # type: ignore[attr-defined]
    try:
        with qtbot.waitSignal(win.backend.ready, timeout=45000):  # type: ignore[attr-defined]
            pass
        assert win.live_view.start_btn.isEnabled()

        with qtbot.waitSignal(win.backend.move_played, timeout=15000):  # type: ignore[attr-defined]
            win.backend.step(None)

        # Ensure keyPressEvent never raises AttributeError
        ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier)
        win.keyPressEvent(ev)
    finally:
        win.close()


def test_snapshot_enables_controls_without_ready_event(qtbot: object) -> None:
    """Service mode never sends ``ready``; the first snapshot must enable Start/Step."""
    from nettrainer.core.messages import SnapshotEvent

    win = MainWindow(start_backend=False, show_tour=False)
    qtbot.addWidget(win)  # type: ignore[attr-defined]
    assert not win.live_view.start_btn.isEnabled()
    win.live_view.on_snapshot(SnapshotEvent(session_id="s1"))
    assert win.live_view.start_btn.isEnabled()
    assert win.live_view.step_btn.isEnabled()
    win.close()


def test_language_switch_keeps_connection_state(qtbot: object) -> None:
    """A language switch must not claim 'Connected' while the backend is down."""
    win = MainWindow(start_backend=False, show_tour=False)
    qtbot.addWidget(win)  # type: ignore[attr-defined]
    win.translator.set_language("en")
    assert win._st_conn.text() == "Disconnected"
    win.close()
