"""Main Qt desktop window for 2048 Net Trainer (sections 10.1, 10.6, 11.12, NFR-UI-07).

Never imports PyTorch (D-13, ARC-06). Starts the local worker in the background
so the window appears within 2 seconds.
"""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QWidget,
)

from nettrainer.core.config import AppSettings, default_threads
from nettrainer.core.messages import ErrorEvent, McpStatusEvent, ReadyEvent
from nettrainer.gui.backend import LocalBackend, ServiceBackend, TrainerBackend
from nettrainer.gui.i18n import Translator
from nettrainer.gui.theme import ThemeManager
from nettrainer.gui.views.experiments import ExperimentsView
from nettrainer.gui.views.live import LiveTrainingView
from nettrainer.gui.views.settings import SettingsDialog
from nettrainer.gui.widgets.tour import GuidedTourDialog, HelpDialog


def open_app_settings() -> QSettings:
    """Return the persistent UI settings store.

    ``NETTRAINER_SETTINGS_FILE`` redirects settings to an INI file so tests, benchmarks
    and screenshot scripts never read or overwrite the user's real preferences.
    """
    path = os.environ.get("NETTRAINER_SETTINGS_FILE")
    if path:
        return QSettings(path, QSettings.Format.IniFormat)
    return QSettings("NetTrainer", "2048NetTrainer")


class MainWindow(QMainWindow):
    """Two-tab main window with top-right Settings & Help icons and live status bar."""

    def __init__(self, start_backend: bool = True, show_tour: bool = True) -> None:
        super().__init__()
        self._qsettings = open_app_settings()
        self._connected = False
        self.settings = self._load_settings()

        self.translator = Translator(self.settings.language)
        self.theme_manager = ThemeManager(self.settings.theme)
        self.backend: TrainerBackend = self._create_backend()

        self.setWindowTitle(self.translator.tr_text("2048 Net Trainer"))
        self.resize(1280, 760)
        self._restore_geometry()

        # Exactly two tabs (FR-UI-01)
        self.tabs = QTabWidget()
        self.live_view = LiveTrainingView(self.backend, self.translator)
        self.exp_view = ExperimentsView(self.backend, self.translator)
        self.tabs.addTab(self.live_view, self.translator.tr_text("Live training"))
        self.tabs.addTab(self.exp_view, self.translator.tr_text("Experiments"))

        # Top-right gear and '?' icons (FR-UI-06)
        corner = QWidget()
        c_layout = QHBoxLayout(corner)
        c_layout.setContentsMargins(0, 2, 6, 2)
        c_layout.setSpacing(6)
        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setFixedSize(30, 26)
        self.settings_btn.setToolTip("Settings (Ctrl+,)")
        self.settings_btn.clicked.connect(self.open_settings)

        self.help_btn = QPushButton("?")
        self.help_btn.setFixedSize(30, 26)
        self.help_btn.setToolTip("Help & User Guide (F1)")
        self.help_btn.clicked.connect(lambda: self.open_help(None))
        c_layout.addWidget(self.settings_btn)
        c_layout.addWidget(self.help_btn)
        self.tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.setCentralWidget(self.tabs)

        # Status bar (FR-UI-07, FR-UI-20)
        self._st_mode = QLabel()
        self._st_conn = QLabel()
        self._st_threads = QLabel()
        self._st_mcp = QLabel()
        for lbl in (self._st_mode, self._st_conn, self._st_threads, self._st_mcp):
            self.statusBar().addPermanentWidget(lbl)

        self._wire_backend(self.backend)
        self.live_view.help_requested.connect(self.open_help)
        self.live_view.open_settings_requested.connect(self.open_settings)
        self.live_view.activity_changed.connect(lambda active: self._set_tab_dot(0, active))
        self.exp_view.activity_changed.connect(lambda active: self._set_tab_dot(1, active))
        self.exp_view.view_live_requested.connect(self._on_view_live)

        self.theme_manager.theme_changed.connect(self._on_theme_changed)
        self.translator.language_changed.connect(lambda _: self._retranslate())
        self.theme_manager.set_mode(self.settings.theme)
        self.live_view.set_reduce_motion(self.settings.reduce_motion)
        self._refresh_status_bar(connected=False)

        self._setup_shortcuts()

        if start_backend:
            QTimer.singleShot(0, self.backend.start_backend)

        if show_tour and not self._qsettings.value("tour_shown", False, type=bool):
            self._qsettings.setValue("tour_shown", True)
            if start_backend:
                QTimer.singleShot(400, self._show_tour)

    def _create_backend(self) -> TrainerBackend:
        if self.settings.run_mode == "service":
            return ServiceBackend(self.settings.service_url, self)
        return LocalBackend(self.settings, self)

    def _wire_backend(self, backend: TrainerBackend) -> None:
        backend.ready.connect(self._on_ready)
        backend.snapshot.connect(self.live_view.on_snapshot)
        backend.move_played.connect(self.live_view.on_move)
        backend.sweep_progress.connect(self.exp_view.on_sweep_progress)
        backend.run_done.connect(self.exp_view.on_run_done)
        backend.sweep_done.connect(self.exp_view.on_sweep_done)
        backend.mcp_status.connect(self._on_mcp_status)
        backend.failed.connect(self._on_error)
        backend.connection_changed.connect(self._refresh_status_bar)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Space"), self, self.live_view.toggle_run)
        QShortcut(QKeySequence("N"), self, lambda: self.backend.step(None))
        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self.tabs.setCurrentIndex(0))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self.tabs.setCurrentIndex(1))
        QShortcut(QKeySequence("Ctrl+,"), self, self.open_settings)
        QShortcut(QKeySequence("F1"), self, lambda: self.open_help(None))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Route arrow keys and WASD to human play only when no text field has focus (10.6)."""
        focus = QApplication.focusWidget()
        if (
            self.tabs.currentIndex() == 0
            and self.live_view.is_human_mode()
            and not isinstance(focus, (QLineEdit, QSpinBox))
        ):
            key_map: dict[int, int] = {
                int(Qt.Key.Key_Up): 0,
                int(Qt.Key.Key_W): 0,
                int(Qt.Key.Key_Down): 1,
                int(Qt.Key.Key_S): 1,
                int(Qt.Key.Key_Left): 2,
                int(Qt.Key.Key_A): 2,
                int(Qt.Key.Key_Right): 3,
                int(Qt.Key.Key_D): 3,
            }
            if event.key() in key_map:
                self.live_view.play_human_direction(key_map[event.key()])
                event.accept()
                return
        super().keyPressEvent(event)

    def _on_ready(self, evt: ReadyEvent) -> None:
        self.live_view.on_ready()
        self._st_threads.setText(f"{self.translator.tr_text('CPU threads')}: {evt.threads}")

    def _on_mcp_status(self, evt: McpStatusEvent) -> None:
        if not evt.enabled:
            self._st_mcp.setText(self.translator.tr_text("AI agents: off"))
        elif evt.open_games:
            self._st_mcp.setText(
                self.translator.tr_text("AI agents: {count} playing", count=len(evt.open_games))
            )
        else:
            self._st_mcp.setText(self.translator.tr_text("AI agents: ready"))

    def _on_error(self, evt: ErrorEvent) -> None:
        msg = self.translator.error_text(evt.code, evt.params)
        self.statusBar().showMessage(msg, 5000)
        if evt.code == "WORKER_CRASHED":
            ans = QMessageBox.warning(
                self,
                self.translator.tr_text("2048 Net Trainer"),
                msg,
                QMessageBox.StandardButton.Retry | QMessageBox.StandardButton.Cancel,
            )
            if ans == QMessageBox.StandardButton.Retry:
                self.backend.start_backend()

    def _on_view_live(self, run_id: str) -> None:
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage(f"Loaded run {run_id} into Live training.", 4000)

    def _set_tab_dot(self, index: int, active: bool) -> None:
        base = self.translator.tr_text("Live training" if index == 0 else "Experiments")
        self.tabs.setTabText(index, f"{base} ●" if active else base)

    def _on_theme_changed(self, tokens: dict[str, str]) -> None:
        self.live_view.apply_theme(tokens)
        self.exp_view.apply_theme(tokens)

    def _retranslate(self) -> None:
        self.setWindowTitle(self.translator.tr_text("2048 Net Trainer"))
        self.tabs.setTabText(0, self.translator.tr_text("Live training"))
        self.tabs.setTabText(1, self.translator.tr_text("Experiments"))
        self.live_view.retranslate()
        self.exp_view.retranslate()
        self._refresh_status_bar(self._connected)

    def _refresh_status_bar(self, connected: bool) -> None:
        self._connected = bool(connected)
        mode_lbl = self.translator.tr_text(
            "Local" if self.settings.run_mode == "local" else "Service"
        )
        conn_lbl = self.translator.tr_text("Connected" if connected else "Disconnected")
        threads = self.settings.threads or default_threads()
        self._st_mode.setText(f"{self.translator.tr_text('Run mode')}: {mode_lbl}")
        self._st_conn.setText(conn_lbl)
        self._st_threads.setText(f"{self.translator.tr_text('CPU threads')}: {threads}")
        if not self._st_mcp.text():
            self._st_mcp.setText(self.translator.tr_text("AI agents: off"))

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self.translator, self)
        dlg.settings_changed.connect(self._apply_settings)
        dlg.exec()

    def open_help(self, anchor: str | None = None) -> None:
        dlg = HelpDialog(self.translator, anchor=anchor, parent=self)
        dlg.exec()

    def _show_tour(self) -> None:
        dlg = GuidedTourDialog(self)
        dlg.exec()

    def _apply_settings(self, new_settings: AppSettings) -> None:
        mode_changed = new_settings.run_mode != self.settings.run_mode
        self.settings = new_settings
        self._save_settings(new_settings)
        self.translator.set_language(new_settings.language)
        self.theme_manager.set_mode(new_settings.theme)
        self.live_view.set_reduce_motion(new_settings.reduce_motion)

        if mode_changed:
            self.backend.stop_backend()
            self.backend = self._create_backend()
            self._wire_backend(self.backend)
            self.live_view.set_backend(self.backend)
            self.exp_view.set_backend(self.backend)
            self.backend.start_backend()
        else:
            self.backend.configure(new_settings)
        self._refresh_status_bar(self._connected)

    def _load_settings(self) -> AppSettings:
        raw = self._qsettings.value("app_settings_json", "", type=str)
        if isinstance(raw, str) and raw:
            try:
                return AppSettings.model_validate_json(raw)
            except Exception:
                pass
        return AppSettings()

    def _save_settings(self, settings: AppSettings) -> None:
        self._qsettings.setValue("app_settings_json", settings.model_dump_json())

    def _restore_geometry(self) -> None:
        geom = self._qsettings.value("geometry")
        if geom is not None:
            self.restoreGeometry(geom)

    def closeEvent(self, event: object) -> None:
        self._qsettings.setValue("geometry", self.saveGeometry())
        self.backend.stop_backend()
        super().closeEvent(event)  # type: ignore[arg-type]


def main() -> None:
    """Entry point for the ``nettrainer`` desktop application."""
    app = QApplication(sys.argv)
    app.setApplicationName("2048 Net Trainer")
    win = MainWindow(start_backend=True)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
