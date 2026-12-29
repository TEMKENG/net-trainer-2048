"""Settings dialog covering language, theme, threads, run mode, and AI agents (10.7, 11.11)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from nettrainer.core.config import AppSettings, default_threads, generate_mcp_token
from nettrainer.gui.i18n import Translator


class SettingsDialog(QDialog):
    """Immediate-effect settings dialog including MCP AI agent setup snippets (FR-UI-17)."""

    settings_changed = Signal(object)  # AppSettings

    def __init__(
        self,
        settings: AppSettings,
        translator: Translator,
        parent: QWidget | None = None,
    ) -> None:
        """Build general and MCP AI agent configuration controls from ``settings``."""
        super().__init__(parent)
        self._settings = settings.model_copy(deep=True)
        self._tr = translator
        self._token_visible = False
        self.setWindowTitle(translator.tr_text("Settings"))
        self.resize(560, 620)

        root = QVBoxLayout(self)

        # General settings
        gen_box = QGroupBox("General")
        form = QFormLayout(gen_box)

        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Deutsch", "de")
        self.lang_combo.addItem("English", "en")
        self.lang_combo.addItem("Français", "fr")
        self._select_combo(self.lang_combo, self._settings.language)
        self.lang_combo.currentIndexChanged.connect(self._emit_update)

        self.theme_combo = QComboBox()
        self.theme_combo.addItem(translator.tr_text("System"), "system")
        self.theme_combo.addItem(translator.tr_text("Light"), "light")
        self.theme_combo.addItem(translator.tr_text("Dark"), "dark")
        self._select_combo(self.theme_combo, self._settings.theme)
        self.theme_combo.currentIndexChanged.connect(self._emit_update)

        self.reduce_motion_chk = QCheckBox(translator.tr_text("Reduce motion"))
        self.reduce_motion_chk.setChecked(self._settings.reduce_motion)
        self.reduce_motion_chk.toggled.connect(self._emit_update)

        self.target_combo = QComboBox()
        for t in (2048, 4096, 8192, 16384, 32768):
            self.target_combo.addItem(str(t), t)
        self._select_combo(self.target_combo, self._settings.win_target)
        self.target_combo.currentIndexChanged.connect(self._emit_update)

        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 64)
        self.threads_spin.setValue(self._settings.threads or default_threads())
        self.threads_spin.valueChanged.connect(self._emit_update)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem(translator.tr_text("Local"), "local")
        self.mode_combo.addItem(translator.tr_text("Service"), "service")
        self._select_combo(self.mode_combo, self._settings.run_mode)
        self.mode_combo.currentIndexChanged.connect(self._emit_update)

        self.service_url_edit = QLineEdit(self._settings.service_url)
        self.service_url_edit.editingFinished.connect(self._emit_update)

        form.addRow(translator.tr_text("Language"), self.lang_combo)
        form.addRow(translator.tr_text("Theme"), self.theme_combo)
        form.addRow("", self.reduce_motion_chk)
        form.addRow(translator.tr_text("Win target"), self.target_combo)
        form.addRow(translator.tr_text("CPU threads"), self.threads_spin)
        form.addRow(translator.tr_text("Run mode"), self.mode_combo)
        form.addRow("Service URL", self.service_url_edit)
        root.addWidget(gen_box)

        # AI agents (MCP) section (FR-UI-17, FR-AGT-14)
        mcp_box = QGroupBox(translator.tr_text("AI agents"))
        mcp_layout = QVBoxLayout(mcp_box)

        self.mcp_allowed_chk = QCheckBox(translator.tr_text("Allow AI agents"))
        self.mcp_allowed_chk.setChecked(self._settings.mcp.allowed)
        self.mcp_allowed_chk.toggled.connect(self._emit_update)

        self.mcp_hints_chk = QCheckBox(translator.tr_text("Allow hints"))
        self.mcp_hints_chk.setChecked(self._settings.mcp.hints)
        self.mcp_hints_chk.toggled.connect(self._emit_update)

        addr = f"http://127.0.0.1:{self._settings.mcp.port}/mcp"
        self._addr_lbl = QLabel(f"Address: {addr}")

        tok_row = QHBoxLayout()
        self._token_edit = QLineEdit(self._settings.mcp.token)
        self._token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._token_edit.setReadOnly(True)
        show_btn = QPushButton(translator.tr_text("Show"))
        show_btn.clicked.connect(self._toggle_token)
        copy_btn = QPushButton(translator.tr_text("Copy"))
        copy_btn.clicked.connect(lambda: self._copy_text(self._settings.mcp.token))
        regen_btn = QPushButton(translator.tr_text("Regenerate"))
        regen_btn.clicked.connect(self._regen_token)
        tok_row.addWidget(QLabel("Token:"))
        tok_row.addWidget(self._token_edit, 1)
        tok_row.addWidget(show_btn)
        tok_row.addWidget(copy_btn)
        tok_row.addWidget(regen_btn)

        self._snippets = QTextEdit()
        self._snippets.setReadOnly(True)
        self._snippets.setMinimumHeight(140)
        copy_snip_btn = QPushButton("Copy setup snippets")
        copy_snip_btn.clicked.connect(lambda: self._copy_text(self._snippets.toPlainText()))

        mcp_layout.addWidget(self.mcp_allowed_chk)
        mcp_layout.addWidget(self.mcp_hints_chk)
        mcp_layout.addWidget(self._addr_lbl)
        mcp_layout.addLayout(tok_row)
        mcp_layout.addWidget(self._snippets)
        mcp_layout.addWidget(copy_snip_btn)
        root.addWidget(mcp_box)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        root.addWidget(close_btn)
        self._refresh_snippets()

    @staticmethod
    def _select_combo(combo: QComboBox, value: object) -> None:
        """Select the combo box entry whose item data matches ``value``."""
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _toggle_token(self) -> None:
        """Toggle masking of the MCP bearer token text field."""
        self._token_visible = not self._token_visible
        self._token_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if self._token_visible else QLineEdit.EchoMode.Password
        )

    def _regen_token(self) -> None:
        """Generate a new MCP bearer token, refresh snippets, and emit settings."""
        self._settings.mcp.token = generate_mcp_token()
        self._token_edit.setText(self._settings.mcp.token)
        self._refresh_snippets()
        self._emit_update()

    @staticmethod
    def _copy_text(text: str) -> None:
        """Copy ``text`` to the system clipboard when available."""
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(text)

    def _refresh_snippets(self) -> None:
        """Regenerate copy-pasteable MCP client configuration snippets."""
        addr = f"http://127.0.0.1:{self._settings.mcp.port}/mcp"
        tok = self._settings.mcp.token
        self._snippets.setPlainText(
            "# Claude Code (stdio)\n"
            "claude mcp add nettrainer -- nettrainer-mcp\n\n"
            "# Claude Code (HTTP)\n"
            f'claude mcp add --transport http nettrainer {addr} --header "Authorization: Bearer {tok}"\n\n'
            "# Claude Desktop (claude_desktop_config.json)\n"
            '{ "mcpServers": { "nettrainer": { "command": "nettrainer-mcp" } } }\n\n'
            "# Codex (~/.codex/config.toml)\n"
            "[mcp_servers.nettrainer]\n"
            'command = "nettrainer-mcp"\n'
        )

    def _emit_update(self) -> None:
        """Read all form controls into ``_settings`` and emit a deep copy."""
        self._settings.language = self.lang_combo.currentData()
        self._settings.theme = self.theme_combo.currentData()
        self._settings.reduce_motion = self.reduce_motion_chk.isChecked()
        self._settings.win_target = self.target_combo.currentData()
        self._settings.threads = self.threads_spin.value()
        self._settings.run_mode = self.mode_combo.currentData()
        self._settings.service_url = self.service_url_edit.text().strip() or "http://127.0.0.1:8000"
        self._settings.mcp.allowed = self.mcp_allowed_chk.isChecked()
        self._settings.mcp.hints = self.mcp_hints_chk.isChecked()
        self.settings_changed.emit(self._settings.model_copy(deep=True))
