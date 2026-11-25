"""Token-based Light and Dark theme system (sections 4.10, FR-VIS-13, NFR-07).

All widget, chart, and 3D colours come from this single token table. Text tokens
maintain at least a 4.5:1 contrast ratio against their backgrounds (FR-THM-06).
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QGuiApplication

LIGHT_TOKENS: dict[str, str] = {
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "surface_alt": "#F1F5F9",
    "border": "#CBD5E1",
    "text": "#0F172A",
    "text_muted": "#475569",
    "primary": "#1D4ED8",
    "primary_text": "#FFFFFF",
    "primary_hover": "#1E40AF",
    "accent_network": "#2563EB",  # Blue: network activity & prediction (FR-VIS-13)
    "accent_path": "#EA580C",  # Orange: decision path
    "accent_teacher": "#15803D",  # Green: teacher
    "accent_fix": "#DC2626",  # Red: correction / miss
    "accent_inactive": "#94A3B8",  # Grey: inactive
    "scene_bg": "#EEF2F6",
    "badge_bg": "#DBEAFE",
    "badge_text": "#1E3A8A",
    "highlight_bg": "#FEF3C7",
}

DARK_TOKENS: dict[str, str] = {
    "bg": "#0F172A",
    "surface": "#1E293B",
    "surface_alt": "#0B1220",
    "border": "#334155",
    "text": "#F8FAFC",
    "text_muted": "#CBD5E1",
    "primary": "#3B82F6",
    "primary_text": "#FFFFFF",
    "primary_hover": "#2563EB",
    "accent_network": "#60A5FA",
    "accent_path": "#FB923C",
    "accent_teacher": "#4ADE80",
    "accent_fix": "#F87171",
    "accent_inactive": "#64748B",
    "scene_bg": "#0B1120",
    "badge_bg": "#1E3A8A",
    "badge_text": "#DBEAFE",
    "highlight_bg": "#78350F",
}

# Classic 2048 tile colours kept in both themes (FR-THM-04)
TILE_COLORS: dict[int, tuple[str, str]] = {
    0: ("#CDC1B4", "#776E65"),
    2: ("#EEE4DA", "#776E65"),
    4: ("#EDE0C8", "#776E65"),
    8: ("#F2B179", "#F9F6F2"),
    16: ("#F59563", "#F9F6F2"),
    32: ("#F67C5F", "#F9F6F2"),
    64: ("#F65E3B", "#F9F6F2"),
    128: ("#EDCF72", "#F9F6F2"),
    256: ("#EDCC61", "#F9F6F2"),
    512: ("#EDC850", "#F9F6F2"),
    1024: ("#EDC53F", "#F9F6F2"),
    2048: ("#EDC22E", "#F9F6F2"),
    4096: ("#3C3A32", "#F9F6F2"),
    8192: ("#2E2C26", "#F9F6F2"),
    16384: ("#1F1E1A", "#F9F6F2"),
    32768: ("#121210", "#F9F6F2"),
}


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for a ``#RRGGBB`` colour."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG contrast ratio between two ``#RRGGBB`` colours (FR-THM-06)."""
    l1 = relative_luminance(fg_hex)
    l2 = relative_luminance(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def build_stylesheet(tokens: dict[str, str]) -> str:
    """Build the application-wide Qt stylesheet from theme tokens."""
    return f"""
    QMainWindow, QDialog, QWidget {{
        background-color: {tokens["bg"]};
        color: {tokens["text"]};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}
    QFrame[panel="true"], QGroupBox {{
        background-color: {tokens["surface"]};
        border: 1px solid {tokens["border"]};
        border-radius: 6px;
        padding: 6px;
    }}
    QPushButton {{
        background-color: {tokens["surface"]};
        color: {tokens["text"]};
        border: 1px solid {tokens["border"]};
        border-radius: 5px;
        padding: 5px 10px;
    }}
    QPushButton:hover {{
        border-color: {tokens["primary"]};
    }}
    QPushButton:checked {{
        background-color: {tokens["primary"]};
        color: {tokens["primary_text"]};
        border-color: {tokens["primary"]};
    }}
    QPushButton[primary="true"] {{
        background-color: {tokens["primary"]};
        color: {tokens["primary_text"]};
        border: none;
        font-weight: 600;
        padding: 6px 14px;
    }}
    QPushButton[primary="true"]:hover {{
        background-color: {tokens["primary_hover"]};
    }}
    QPushButton:disabled {{
        color: {tokens["accent_inactive"]};
        border-color: {tokens["border"]};
    }}
    QTabWidget::pane {{
        border: 1px solid {tokens["border"]};
        background-color: {tokens["bg"]};
    }}
    QTabBar::tab {{
        background-color: {tokens["surface_alt"]};
        color: {tokens["text_muted"]};
        padding: 8px 16px;
        border: 1px solid {tokens["border"]};
        border-bottom: none;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
    }}
    QTabBar::tab:selected {{
        background-color: {tokens["surface"]};
        color: {tokens["text"]};
        font-weight: 600;
    }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextBrowser {{
        background-color: {tokens["surface"]};
        color: {tokens["text"]};
        border: 1px solid {tokens["border"]};
        border-radius: 4px;
        padding: 4px 6px;
    }}
    QTableWidget {{
        background-color: {tokens["surface"]};
        alternate-background-color: {tokens["surface_alt"]};
        gridline-color: {tokens["border"]};
        color: {tokens["text"]};
    }}
    QHeaderView::section {{
        background-color: {tokens["surface_alt"]};
        color: {tokens["text"]};
        border: 1px solid {tokens["border"]};
        padding: 4px 6px;
    }}
    QStatusBar {{
        background-color: {tokens["surface"]};
        color: {tokens["text_muted"]};
        border-top: 1px solid {tokens["border"]};
    }}
    QToolTip {{
        background-color: {tokens["surface"]};
        color: {tokens["text"]};
        border: 1px solid {tokens["border"]};
        padding: 4px 6px;
    }}
    """


class ThemeManager(QObject):
    """Manages System / Light / Dark themes and emits immediate updates (FR-THM-01..07)."""

    theme_changed = Signal(dict)

    def __init__(self, initial_mode: str = "system") -> None:
        super().__init__()
        self._mode = initial_mode
        self._tokens = self._resolve_tokens(initial_mode)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def tokens(self) -> dict[str, str]:
        return dict(self._tokens)

    def _resolve_tokens(self, mode: str) -> dict[str, str]:
        if mode == "dark":
            return dict(DARK_TOKENS)
        if mode == "light":
            return dict(LIGHT_TOKENS)
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication):
            scheme = app.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Dark:
                return dict(DARK_TOKENS)
        return dict(LIGHT_TOKENS)

    def set_mode(self, mode: str) -> None:
        if mode not in ("system", "light", "dark"):
            mode = "system"
        self._mode = mode
        self._tokens = self._resolve_tokens(mode)
        app = QGuiApplication.instance()
        if app is not None and hasattr(app, "setStyleSheet"):
            app.setStyleSheet(build_stylesheet(self._tokens))
        self.theme_changed.emit(dict(self._tokens))
