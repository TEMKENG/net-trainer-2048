"""Main Qt desktop window for 2048 Net Trainer (sections 10.1, 10.6, 11.12, NFR-UI-07).

Never imports PyTorch (D-13, ARC-06). The window is shown before heavy parts are
built: the worker starts in the background, pyqtgraph loads after the first frame
and the Experiments tab is constructed on first use (or when the UI is idle).
"""

from __future__ import annotations

import gc
import multiprocessing
import os
import sys

from PySide6.QtCore import QEvent, QObject, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QKeyEvent, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from nettrainer.core.config import AppSettings, default_threads
from nettrainer.core.messages import ErrorEvent, McpStatusEvent, ReadyEvent
from nettrainer.gui.backend import LocalBackend, ServiceBackend, TrainerBackend
from nettrainer.gui.i18n import Translator
from nettrainer.gui.resources import gui_asset_path
from nettrainer.gui.theme import ThemeManager
from nettrainer.gui.views.live import LiveTrainingView
from nettrainer.gui.widgets.common import StatusDot, make_icon

EXPERIMENTS_IDLE_BUILD_MS = 1500


def open_app_settings() -> QSettings:
    """Return the persistent UI settings store.

    ``NETTRAINER_SETTINGS_FILE`` redirects settings to an INI file so tests, benchmarks
    and screenshot scripts never read or overwrite the user's real preferences.
    """
    path = os.environ.get("NETTRAINER_SETTINGS_FILE")
    if path:
        return QSettings(path, QSettings.Format.IniFormat)
    return QSettings("NetTrainer", "2048NetTrainer")


def _dot_icon(color_hex: str) -> QIcon:
    """Render a small circular status dot icon used on active tabs."""
    pm = QPixmap(16, 16)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color_hex))
    p.drawEllipse(5, 5, 7, 7)
    p.end()
    return QIcon(pm)


class MainWindow(QMainWindow):
    """Two-tab main window with top-right Settings & Help icons and live status bar."""

    def __init__(self, start_backend: bool = True, show_tour: bool = True) -> None:
        """Build the main window shell, status bar, shortcuts, and lazy Experiments host."""
        super().__init__()
        self._qsettings = open_app_settings()
        self._connected = False
        self._mcp_evt: McpStatusEvent | None = None
        self._tab_active = [False, False]
        self.settings = self._load_settings()

        self.translator = Translator(self.settings.language)
        self.theme_manager = ThemeManager(self.settings.theme)
        self.backend: TrainerBackend = self._create_backend()

        self.setWindowTitle(self.translator.tr_text("2048 Net Trainer"))
        self.resize(1360, 820)
        self.setMinimumSize(1024, 680)
        self._restore_geometry()

        # Exactly two tabs (FR-UI-01); Experiments is built lazily.
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.live_view = LiveTrainingView(self.backend, self.translator)
        self._exp_view = None
        self._exp_host = QWidget()
        self._exp_host_layout = QVBoxLayout(self._exp_host)
        self._exp_host_layout.setContentsMargins(0, 0, 0, 0)
        self.tabs.addTab(self.live_view, self.translator.tr_text("Live training"))
        self.tabs.addTab(self._exp_host, self.translator.tr_text("Experiments"))
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # Top-right settings and help icons (FR-UI-06)
        corner = QWidget()
        c_layout = QHBoxLayout(corner)
        c_layout.setContentsMargins(0, 0, 8, 0)
        c_layout.setSpacing(4)
        self.settings_btn = QToolButton()
        self.help_btn = QToolButton()
        for btn in (self.settings_btn, self.help_btn):
            btn.setProperty("variant", "icon")
            btn.setFixedSize(32, 32)
            btn.setIconSize(QSize(18, 18))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            c_layout.addWidget(btn)
        self.settings_btn.clicked.connect(self.open_settings)
        self.help_btn.clicked.connect(lambda: self.open_help(None))
        self.tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.setCentralWidget(self.tabs)

        # Status bar segments (FR-UI-07, FR-UI-20): text always carries the meaning.
        self._st_conn = StatusDot()
        self._st_mcp = StatusDot()
        self._st_mode = QLabel()
        self._st_threads = QLabel()
        sb = self.statusBar()
        sb.setSizeGripEnabled(False)
        for w in (self._st_conn, self._st_mode, self._st_threads, self._st_mcp):
            sb.addPermanentWidget(w)

        self._wire_backend(self.backend)
        self.live_view.help_requested.connect(self.open_help)
        self.live_view.open_settings_requested.connect(self.open_settings)
        self.live_view.activity_changed.connect(lambda active: self._set_tab_dot(0, active))

        self.theme_manager.theme_changed.connect(self._on_theme_changed)
        self.translator.language_changed.connect(lambda _: self._retranslate())
        self.theme_manager.set_mode(self.settings.theme)
        self.live_view.set_reduce_motion(self.settings.reduce_motion)
        self._retranslate_chrome()
        self._refresh_status_bar(connected=False)

        self._setup_shortcuts()
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.installEventFilter(self)

        if start_backend:
            QTimer.singleShot(0, self.backend.start_backend)
        # Build the Experiments tab while the user looks at the first frame.
        QTimer.singleShot(EXPERIMENTS_IDLE_BUILD_MS, self._ensure_exp_view)

        if show_tour and not self._qsettings.value("tour_shown", False, type=bool):
            self._qsettings.setValue("tour_shown", True)
            if start_backend:
                QTimer.singleShot(400, self._show_tour)

    # ── Experiments tab (lazy) ───────────────────────────────────────────────

    @property
    def exp_view(self):  # type: ignore[no-untyped-def]  # -> ExperimentsView
        """Return the Experiments tab widget, building it on first access."""
        return self._ensure_exp_view()

    @property
    def exp_view_built(self) -> bool:
        """Return True once the lazy Experiments view has been instantiated."""
        return self._exp_view is not None

    def _ensure_exp_view(self):  # type: ignore[no-untyped-def]
        """Lazily construct, theme, polish, and freeze the Experiments tab."""
        if self._exp_view is None:
            from nettrainer.gui.views.experiments import ExperimentsView

            view = ExperimentsView(self.backend, self.translator)
            view.activity_changed.connect(lambda active: self._set_tab_dot(1, active))
            view.view_live_requested.connect(self._on_view_live)
            view.apply_theme(self.theme_manager.tokens)
            self._exp_host_layout.addWidget(view)
            self._exp_view = view
            # Polish (apply the stylesheet to) every child now, at idle time, instead of
            # on the first tab switch (otherwise ~0.9 s on that first click).
            view.ensurePolished()
            for child in view.findChildren(QWidget):
                child.ensurePolished()
            self._exp_host_layout.activate()
            # Long-lived UI objects now exist: move them out of the cyclic GC's
            # generations so full collections no longer walk them (UI-thread pauses).
            gc.collect()
            gc.freeze()
        return self._exp_view

    def _on_tab_changed(self, index: int) -> None:
        """Ensure the Experiments view exists when the user selects its tab."""
        if index == 1:
            self._ensure_exp_view()

    # ── Backend wiring ───────────────────────────────────────────────────────

    def _create_backend(self) -> TrainerBackend:
        """Instantiate either ``LocalBackend`` or ``ServiceBackend`` from settings."""
        if self.settings.run_mode == "service":
            return ServiceBackend(self.settings.service_url, self)
        return LocalBackend(self.settings, self)

    def _wire_backend(self, backend: TrainerBackend) -> None:
        """Connect all backend signals to main window and view slots."""
        backend.ready.connect(self._on_ready)
        backend.snapshot.connect(self.live_view.on_snapshot)
        backend.move_played.connect(self.live_view.on_move)
        backend.sweep_progress.connect(lambda e: self.exp_view.on_sweep_progress(e))
        backend.run_done.connect(lambda e: self.exp_view.on_run_done(e))
        backend.sweep_done.connect(lambda e: self.exp_view.on_sweep_done(e))
        backend.mcp_status.connect(self._on_mcp_status)
        backend.lens_updated.connect(self.live_view.on_lens)
        backend.failed.connect(self._on_error)
        backend.connection_changed.connect(self._refresh_status_bar)

    def _setup_shortcuts(self) -> None:
        """Register global keyboard shortcuts for run/pause, step, tabs, settings, and help."""
        QShortcut(QKeySequence("Space"), self, self.live_view.toggle_run)
        QShortcut(QKeySequence("N"), self, lambda: self.backend.step(None))
        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self.tabs.setCurrentIndex(0))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self.tabs.setCurrentIndex(1))
        QShortcut(QKeySequence("Ctrl+,"), self, self.open_settings)
        QShortcut(QKeySequence("F1"), self, lambda: self.open_help(None))

    def _human_direction_for_key(self, key: int) -> int | None:
        """Map arrow keys and WASD to 2048 directions when human play is active."""
        focus = QApplication.focusWidget()
        if (
            self.tabs.currentIndex() != 0
            or not self.live_view.is_human_mode()
            or QApplication.activeModalWidget() is not None
            or isinstance(focus, (QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit))
        ):
            return None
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
        return key_map.get(key)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Intercept arrow/WASD keys before combo boxes/sliders consume them in human mode."""
        if (
            event.type() == QEvent.Type.KeyPress
            and self.isActiveWindow()
            and isinstance(event, QKeyEvent)
        ):
            direction = self._human_direction_for_key(event.key())
            if direction is not None:
                self.live_view.play_human_direction(direction)
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Route arrow keys and WASD to human play only when no text field has focus (10.6)."""
        direction = self._human_direction_for_key(event.key())
        if direction is not None:
            self.live_view.play_human_direction(direction)
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_ready(self, evt: ReadyEvent) -> None:
        """Mark the live view ready and display the worker's CPU thread count."""
        self.live_view.on_ready()
        self._st_threads.setText(f"{self.translator.tr_text('CPU threads')}: {evt.threads}")

    def _on_mcp_status(self, evt: McpStatusEvent) -> None:
        """Cache the latest MCP status event and update the status bar indicator."""
        self._mcp_evt = evt
        self._refresh_mcp_label()

    def _refresh_mcp_label(self) -> None:
        """Render the AI agents status dot text and semantic colour."""
        t, tr = self.theme_manager.tokens, self.translator.tr_text
        evt = self._mcp_evt
        if evt is None or not evt.enabled:
            self._st_mcp.set_state(tr("AI agents: off"), t["status_off"], t["text_muted"])
        elif evt.open_games:
            self._st_mcp.set_state(
                tr("AI agents: {count} playing", count=len(evt.open_games)),
                t["accent_network"],
                t["text_muted"],
            )
        else:
            self._st_mcp.set_state(tr("AI agents: ready"), t["status_ok"], t["text_muted"])

    def _on_error(self, evt: ErrorEvent) -> None:
        """Show translated backend errors and offer retry if the worker crashed."""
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
        elif evt.code == "SERVICE_UNREACHABLE":
            ans = QMessageBox.warning(
                self,
                self.translator.tr_text("2048 Net Trainer"),
                msg,
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Retry
                | QMessageBox.StandardButton.Cancel,
            )
            if ans == QMessageBox.StandardButton.Yes:
                self._apply_settings(self.settings.model_copy(update={"run_mode": "local"}))
            elif ans == QMessageBox.StandardButton.Retry:
                self.backend.start_backend()

    def _on_view_live(self, run_id: str) -> None:
        """Switch to the Live training tab after loading a sweep run."""
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage(
            self.translator.tr_text("Loaded run {run} into Live training.", run=run_id), 4000
        )

    def _set_tab_dot(self, index: int, active: bool) -> None:
        """Show or clear the green activity dot icon on tab ``index``."""
        self._tab_active[index] = active
        t = self.theme_manager.tokens
        self.tabs.setTabIcon(index, _dot_icon(t["status_ok"]) if active else QIcon())
        self.tabs.setTabToolTip(index, self.translator.tr_text("Running") if active else "")

    def _on_theme_changed(self, tokens: dict[str, str]) -> None:
        """Propagate updated theme tokens to views, icons, tab dots, and status bar."""
        self.live_view.apply_theme(tokens)
        if self._exp_view is not None:
            self._exp_view.apply_theme(tokens)
        self.settings_btn.setIcon(make_icon("gear", tokens["text_muted"], 18))
        self.help_btn.setIcon(make_icon("help", tokens["text_muted"], 18))
        for i, active in enumerate(self._tab_active):
            self._set_tab_dot(i, active)
        self._refresh_status_bar(self._connected)
        self._refresh_mcp_label()

    def _retranslate_chrome(self) -> None:
        """Update window title, tab labels, and corner button tooltips."""
        tr = self.translator.tr_text
        self.setWindowTitle(tr("2048 Net Trainer"))
        self.tabs.setTabText(0, tr("Live training"))
        self.tabs.setTabText(1, tr("Experiments"))
        self.settings_btn.setToolTip(tr("Settings (Ctrl+,)"))
        self.help_btn.setToolTip(tr("Help & User Guide (F1)"))

    def _retranslate(self) -> None:
        """Retranslate window chrome, views, and status bar immediately."""
        self._retranslate_chrome()
        self.live_view.retranslate()
        if self._exp_view is not None:
            self._exp_view.retranslate()
        self._refresh_status_bar(self._connected)
        self._refresh_mcp_label()

    def _refresh_status_bar(self, connected: bool) -> None:
        """Update connection state, run mode, and CPU thread count in the status bar."""
        self._connected = bool(connected)
        t, tr = self.theme_manager.tokens, self.translator.tr_text
        mode_lbl = tr("Local" if self.settings.run_mode == "local" else "Service")
        if connected:
            self._st_conn.set_state(tr("Connected"), t["status_ok"], t["text_muted"])
        elif getattr(self.backend, "_proc", None) is not None:
            self._st_conn.set_state(tr("Starting…"), t["accent_teacher"], t["text_muted"])
        else:
            self._st_conn.set_state(tr("Disconnected"), t["status_off"], t["text_muted"])
        threads = self.settings.threads or default_threads()
        self._st_mode.setText(f"{tr('Run mode')}: {mode_lbl}")
        self._st_threads.setText(f"{tr('CPU threads')}: {threads}")
        if not self._st_mcp.text():
            self._refresh_mcp_label()

    def open_settings(self) -> None:
        """Open the modal Settings dialog with live-applied changes."""
        from nettrainer.gui.views.settings import SettingsDialog

        dlg = SettingsDialog(self.settings, self.translator, self)
        dlg.settings_changed.connect(self._apply_settings)
        dlg.exec()

    def open_help(self, anchor: str | None = None) -> None:
        """Open the Help & User Guide dialog, optionally scrolled to ``anchor``."""
        from nettrainer.gui.widgets.tour import HelpDialog

        dlg = HelpDialog(self.translator, anchor=anchor, parent=self)
        dlg.exec()

    def _show_tour(self) -> None:
        """Display the first-run guided tour dialog."""
        from nettrainer.gui.widgets.tour import GuidedTourDialog

        dlg = GuidedTourDialog(self)
        dlg.exec()

    def _apply_settings(self, new_settings: AppSettings) -> None:
        """Persist new settings, update UI chrome, and restart the backend if mode changed."""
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
            if self._exp_view is not None:
                self._exp_view.set_backend(self.backend)
            self.backend.start_backend()
        else:
            self.backend.configure(new_settings)
        self._refresh_status_bar(self._connected)

    def _load_settings(self) -> AppSettings:
        """Load persisted ``AppSettings`` from ``QSettings`` or return defaults."""
        raw = self._qsettings.value("app_settings_json", "", type=str)
        if isinstance(raw, str) and raw:
            try:
                return AppSettings.model_validate_json(raw)
            except Exception:
                pass
        return AppSettings()

    def _save_settings(self, settings: AppSettings) -> None:
        """Serialize and store ``settings`` in ``QSettings``."""
        self._qsettings.setValue("app_settings_json", settings.model_dump_json())

    def _restore_geometry(self) -> None:
        """Restore saved window size and position if previously stored."""
        geom = self._qsettings.value("geometry")
        if geom is not None:
            self.restoreGeometry(geom)

    def closeEvent(self, event: object) -> None:
        """Save window geometry and shut down the backend before closing."""
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.removeEventFilter(self)
        self._qsettings.setValue("geometry", self.saveGeometry())
        self.backend.stop_backend()
        super().closeEvent(event)  # type: ignore[arg-type]


def main() -> None:
    """Entry point for the ``nettrainer`` desktop application."""
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    app.setApplicationName("2048 Net Trainer")
    icon_path = gui_asset_path("assets", "nettrainer.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    win = MainWindow(start_backend=True)
    if icon_path.exists():
        win.setWindowIcon(QIcon(str(icon_path)))
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
