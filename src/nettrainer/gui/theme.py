"""Token-based Light and Dark design system (sections 4.10, FR-VIS-13, NFR-07).

Every colour, font size, spacing and radius used by widgets, charts and the 3D view
comes from this module ("instrument panel" design language: calm neutral surfaces,
colour reserved for meaning). Text tokens keep at least 4.5:1 contrast against the
surfaces they are used on (FR-THM-06); ``tests/gui`` verifies this for every pair.

Semantic colours are fixed (FR-VIS-13): blue = network activity & prediction,
orange = decision path, green = teacher, red = correction, grey = inactive.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPalette

# ── Typography, spacing, radii ──────────────────────────────────────────────

FONT_FAMILY = '"Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", sans-serif'
FONT_FAMILY_QT = "Segoe UI"  # family name for QFont in custom-painted widgets
FONT_MONO_QT = "Cascadia Mono"
FONT_XS, FONT_SM, FONT_BASE, FONT_MD, FONT_LG, FONT_XL = 11, 12, 13, 15, 20, 28
SPACE_1, SPACE_2, SPACE_3, SPACE_4, SPACE_5, SPACE_6 = 4, 8, 12, 16, 24, 32
RADIUS_CONTROL, RADIUS_PANEL = 6, 10


def mix(fg_hex: str, bg_hex: str, amount: float) -> str:
    """Blend ``fg`` over ``bg`` (``amount`` = share of fg) and return ``#RRGGBB``.

    Example:
        >>> mix("#FFFFFF", "#000000", 0.5)
        '#808080'
    """
    f = fg_hex.lstrip("#")
    b = bg_hex.lstrip("#")
    out = []
    for i in (0, 2, 4):
        fc, bc = int(f[i : i + 2], 16), int(b[i : i + 2], 16)
        out.append(round(fc * amount + bc * (1.0 - amount)))
    return "#" + "".join(f"{c:02X}" for c in out)


def _with_soft_variants(tokens: dict[str, str]) -> dict[str, str]:
    """Add ``*_soft`` fills (14 % semantic colour over the surface) for badges and bars."""
    for key in ("accent_network", "accent_path", "accent_teacher", "accent_fix"):
        tokens[f"{key}_soft"] = mix(tokens[key], tokens["surface"], 0.14)
    tokens["badge_bg"] = tokens["accent_network_soft"]
    return tokens


LIGHT_TOKENS: dict[str, str] = _with_soft_variants(
    {
        # Neutral surfaces
        "bg": "#F4F5F7",
        "surface": "#FFFFFF",
        "surface_alt": "#EEF0F3",
        "surface_raised": "#FFFFFF",
        "border": "#C9CFD8",
        "border_subtle": "#E2E5EA",
        "text": "#12161C",
        "text_muted": "#4A5361",
        "text_faint": "#5F6876",
        "inverse_bg": "#1B212A",
        "inverse_text": "#F4F6F9",
        # UI accent is neutral ink so it never competes with "network blue"
        "primary": "#1B212A",
        "primary_text": "#FFFFFF",
        "primary_hover": "#343D4A",
        "focus": "#2563EB",
        # Semantic colours (FR-VIS-13)
        "accent_network": "#2563EB",
        "accent_path": "#E8590C",
        "accent_teacher": "#0F7B55",
        "accent_fix": "#D92D20",
        "accent_inactive": "#A3ACB8",
        # Scene & misc
        "scene_bg": "#EEF1F5",
        "scene_glow": "#FFFFFF",
        "badge_text": "#1E3A8A",
        "highlight_bg": "#FEF3C7",
        "on_accent": "#FFFFFF",
        "status_ok": "#0F7B55",
        "status_warn": "#B54708",
        "status_off": "#7A8494",
        # Classic 2048 board frame (FR-THM-04)
        "board_bg": "#BBADA0",
        "tile_fallback_bg": "#3C3A32",
        "tile_fallback_fg": "#F9F6F2",
    }
)

DARK_TOKENS: dict[str, str] = _with_soft_variants(
    {
        "bg": "#0E1218",
        "surface": "#161C24",
        "surface_alt": "#1D2430",
        "surface_raised": "#1C2430",
        "border": "#323C4A",
        "border_subtle": "#252D39",
        "text": "#EEF1F5",
        "text_muted": "#B4BDCA",
        "text_faint": "#9AA4B2",
        "inverse_bg": "#EEF1F5",
        "inverse_text": "#12161C",
        "primary": "#EEF1F5",
        "primary_text": "#0E1218",
        "primary_hover": "#C9D1DC",
        "focus": "#5B9BFF",
        "accent_network": "#5B9BFF",
        "accent_path": "#FF9548",
        "accent_teacher": "#3DD68C",
        "accent_fix": "#FF6B5E",
        "accent_inactive": "#4A5462",
        "scene_bg": "#0A0E13",
        "scene_glow": "#141B25",
        "badge_text": "#DBEAFE",
        "highlight_bg": "#78350F",
        "on_accent": "#0A0E13",
        "status_ok": "#3DD68C",
        "status_warn": "#F5A524",
        "status_off": "#7A8494",
        "board_bg": "#BBADA0",
        "tile_fallback_bg": "#3C3A32",
        "tile_fallback_fg": "#F9F6F2",
    }
)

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
TILE_FALLBACK: tuple[str, str] = ("#3C3A32", "#F9F6F2")


def tile_colors(value: int) -> tuple[str, str]:
    """Return ``(background, foreground)`` hex colours for a tile value."""
    return TILE_COLORS.get(value, TILE_FALLBACK)


def qcolor(hex_color: str, alpha: int | None = None) -> QColor:
    """Return a ``QColor`` from a token hex value with optional alpha (0–255)."""
    c = QColor(hex_color)
    if alpha is not None:
        c.setAlpha(max(0, min(255, alpha)))
    return c


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for a ``#RRGGBB`` colour."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        """Linearize a normalized sRGB channel value for luminance calculation."""
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG contrast ratio between two ``#RRGGBB`` colours (FR-THM-06)."""
    l1 = relative_luminance(fg_hex)
    l2 = relative_luminance(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def build_stylesheet(tokens: dict[str, str]) -> str:
    """Build the application-wide Qt stylesheet from theme tokens.

    Only containers paint backgrounds; labels and plain widgets stay transparent so
    panels never show "patches" of the window colour.
    """
    t = tokens
    return f"""
    QMainWindow, QDialog {{ background-color: {t["bg"]}; }}
    QWidget {{
        color: {t["text"]};
        font-family: {FONT_FAMILY};
        font-size: {FONT_BASE}px;
    }}
    QLabel {{ background: transparent; }}
    QLabel[role="caption"] {{ color: {t["text_muted"]}; font-size: {FONT_XS}px; }}
    QLabel[role="muted"] {{ color: {t["text_muted"]}; }}
    QLabel[role="title"] {{ font-size: {FONT_MD}px; font-weight: 600; }}
    QLabel[role="section"] {{
        color: {t["text_muted"]}; font-size: {FONT_XS}px; font-weight: 700;
    }}
    QLabel[role="kpi"] {{ font-size: {FONT_LG}px; font-weight: 600; }}
    QLabel[role="headline"] {{ font-size: {FONT_MD}px; font-weight: 600; }}
    QLabel[role="banner"] {{
        background-color: {t["highlight_bg"]}; border-radius: {RADIUS_CONTROL}px;
        padding: {SPACE_2}px {SPACE_3}px; font-weight: 600;
    }}
    QFrame[panel="true"], QFrame[card="true"] {{
        background-color: {t["surface"]};
        border: 1px solid {t["border_subtle"]};
        border-radius: {RADIUS_PANEL}px;
    }}
    QFrame[strip="true"] {{
        background-color: {t["surface"]};
        border: 1px solid {t["border_subtle"]};
        border-radius: {RADIUS_PANEL}px;
    }}
    QFrame[divider="true"] {{ background-color: {t["border_subtle"]}; border: none; }}
    QScrollArea {{ background: transparent; border: none; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QSplitter::handle {{ background: transparent; }}
    QSplitter::handle:hover {{ background: {t["border_subtle"]}; }}

    QPushButton, QToolButton {{
        background-color: {t["surface"]};
        color: {t["text"]};
        border: 1px solid {t["border"]};
        border-radius: {RADIUS_CONTROL}px;
        padding: 5px 12px;
        min-height: 20px;
    }}
    QPushButton:hover, QToolButton:hover {{ background-color: {t["surface_alt"]}; }}
    QPushButton:pressed, QToolButton:pressed {{ background-color: {t["border_subtle"]}; }}
    QPushButton:focus, QToolButton:focus {{ border-color: {t["focus"]}; }}
    QPushButton:checked {{
        background-color: {t["primary"]};
        color: {t["primary_text"]};
        border-color: {t["primary"]};
    }}
    QPushButton[primary="true"] {{
        background-color: {t["primary"]};
        color: {t["primary_text"]};
        border: 1px solid {t["primary"]};
        font-weight: 600;
        padding: 6px 16px;
    }}
    QPushButton[primary="true"]:hover {{ background-color: {t["primary_hover"]}; }}
    QPushButton:disabled, QToolButton:disabled {{
        color: {t["text_faint"]};
        background-color: {t["surface_alt"]};
        border-color: {t["border_subtle"]};
    }}
    QPushButton[variant="ghost"], QToolButton[variant="ghost"] {{
        background: transparent; border: 1px solid transparent;
    }}
    QPushButton[variant="ghost"]:hover, QToolButton[variant="ghost"]:hover {{
        background-color: {t["surface_alt"]};
    }}
    QPushButton[variant="icon"], QToolButton[variant="icon"] {{
        background: transparent; border: 1px solid transparent;
        padding: 0px; min-height: 0px;
    }}
    QPushButton[variant="icon"]:hover, QToolButton[variant="icon"]:hover {{
        background-color: {t["surface_alt"]}; border-color: {t["border_subtle"]};
    }}
    QPushButton[variant="pill"] {{
        border-radius: 13px; padding: 3px 12px; min-height: 18px;
    }}

    QTabWidget::pane {{ border: none; border-top: 1px solid {t["border_subtle"]}; }}
    QTabBar::tab {{
        background: transparent;
        color: {t["text_muted"]};
        padding: 10px 18px 9px 18px;
        border: none;
        border-bottom: 2px solid transparent;
        font-weight: 600;
    }}
    QTabBar::tab:hover {{ color: {t["text"]}; }}
    QTabBar::tab:selected {{ color: {t["text"]}; border-bottom: 2px solid {t["primary"]}; }}

    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextBrowser, QPlainTextEdit {{
        background-color: {t["surface"]};
        color: {t["text"]};
        border: 1px solid {t["border"]};
        border-radius: {RADIUS_CONTROL}px;
        padding: 4px 8px;
        selection-background-color: {t["accent_network_soft"]};
        selection-color: {t["text"]};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border-color: {t["focus"]};
    }}
    QComboBox QAbstractItemView {{
        background-color: {t["surface_raised"]};
        color: {t["text"]};
        border: 1px solid {t["border"]};
        selection-background-color: {t["surface_alt"]};
        selection-color: {t["text"]};
        outline: none;
    }}

    QProgressBar {{
        background-color: {t["surface_alt"]};
        border: none;
        border-radius: 4px;
        min-height: 8px;
        max-height: 8px;
        text-align: center;
        color: transparent;
    }}
    QProgressBar::chunk {{ background-color: {t["accent_network"]}; border-radius: 4px; }}

    QSlider::groove:horizontal {{
        height: 4px; background: {t["border_subtle"]}; border-radius: 2px;
    }}
    QSlider::sub-page:horizontal {{ background: {t["text_muted"]}; border-radius: 2px; }}
    QSlider::handle:horizontal {{
        background: {t["surface"]};
        border: 2px solid {t["primary"]};
        width: 12px; height: 12px;
        margin: -6px 0;
        border-radius: 8px;
    }}

    QCheckBox {{ spacing: 8px; background: transparent; }}
    QCheckBox::indicator {{
        width: 16px; height: 16px;
        border: 1px solid {t["border"]};
        border-radius: 4px;
        background: {t["surface"]};
    }}
    QCheckBox::indicator:hover {{ border-color: {t["focus"]}; }}
    QCheckBox::indicator:checked {{
        background: {t["primary"]};
        border: 1px solid {t["primary"]};
    }}

    QGroupBox {{
        background-color: {t["surface"]};
        border: 1px solid {t["border_subtle"]};
        border-radius: {RADIUS_PANEL}px;
        margin-top: 18px;
        padding: 14px 10px 10px 10px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 4px;
        color: {t["text_muted"]};
        font-weight: 600;
    }}

    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
    QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
        background: {t["border"]}; border-radius: 3px; min-height: 28px; min-width: 28px;
    }}
    QScrollBar::handle:hover {{ background: {t["text_faint"]}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

    QTableWidget, QTableView, QListWidget {{
        background-color: {t["surface"]};
        alternate-background-color: {t["surface_alt"]};
        gridline-color: {t["border_subtle"]};
        color: {t["text"]};
        border: 1px solid {t["border_subtle"]};
        border-radius: {RADIUS_CONTROL}px;
        selection-background-color: {t["accent_network_soft"]};
        selection-color: {t["text"]};
    }}
    QHeaderView::section {{
        background-color: {t["surface"]};
        color: {t["text_muted"]};
        border: none;
        border-bottom: 1px solid {t["border"]};
        padding: 6px 8px;
        font-weight: 600;
    }}
    QTableCornerButton::section {{ background: {t["surface"]}; border: none; }}

    QStatusBar {{
        background-color: {t["surface"]};
        color: {t["text_muted"]};
        border-top: 1px solid {t["border_subtle"]};
    }}
    QStatusBar::item {{ border: none; }}
    QStatusBar QLabel {{ color: {t["text_muted"]}; padding: 0 6px; }}

    QToolTip {{
        background-color: {t["inverse_bg"]};
        color: {t["inverse_text"]};
        border: none;
        padding: 6px 8px;
        border-radius: {RADIUS_CONTROL}px;
    }}
    QMenu {{
        background-color: {t["surface_raised"]};
        border: 1px solid {t["border"]};
        padding: 4px;
    }}
    QMenu::item {{ padding: 6px 18px; border-radius: 4px; }}
    QMenu::item:selected {{ background-color: {t["surface_alt"]}; }}
    """


def build_palette(tokens: dict[str, str]) -> QPalette:
    """Build a QPalette so native-drawn parts (popups, focus rings) match the tokens."""
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: tokens["bg"],
        QPalette.ColorRole.WindowText: tokens["text"],
        QPalette.ColorRole.Base: tokens["surface"],
        QPalette.ColorRole.AlternateBase: tokens["surface_alt"],
        QPalette.ColorRole.Text: tokens["text"],
        QPalette.ColorRole.Button: tokens["surface"],
        QPalette.ColorRole.ButtonText: tokens["text"],
        QPalette.ColorRole.Highlight: tokens["accent_network"],
        QPalette.ColorRole.HighlightedText: tokens["on_accent"],
        QPalette.ColorRole.ToolTipBase: tokens["inverse_bg"],
        QPalette.ColorRole.ToolTipText: tokens["inverse_text"],
        QPalette.ColorRole.PlaceholderText: tokens["text_faint"],
        QPalette.ColorRole.Link: tokens["accent_network"],
    }
    for role, hex_color in roles.items():
        pal.setColor(role, QColor(hex_color))
    return pal


class ThemeManager(QObject):
    """Manages System / Light / Dark themes and emits immediate updates (FR-THM-01..07)."""

    theme_changed = Signal(dict)

    def __init__(self, initial_mode: str = "system") -> None:
        """Resolve the initial theme tokens without yet polishing the app."""
        super().__init__()
        self._mode = initial_mode
        self._tokens = self._resolve_tokens(initial_mode)
        self._applied_signature: str | None = None

    @property
    def mode(self) -> str:
        """Configured theme mode (``system``, ``light``, or ``dark``)."""
        return self._mode

    @property
    def tokens(self) -> dict[str, str]:
        """Copy of the active colour token dictionary."""
        return dict(self._tokens)

    @property
    def is_dark(self) -> bool:
        """Return True when the resolved palette is the dark theme."""
        return self._tokens["bg"] == DARK_TOKENS["bg"]

    def _resolve_tokens(self, mode: str) -> dict[str, str]:
        """Map ``mode`` (or the OS colour scheme for ``system``) to theme tokens."""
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
        """Apply ``mode``'s palette/stylesheet when changed and emit ``theme_changed``."""
        if mode not in ("system", "light", "dark"):
            mode = "system"
        self._mode = mode
        self._tokens = self._resolve_tokens(mode)
        signature = self._tokens["bg"]
        app = QGuiApplication.instance()
        if (
            app is not None
            and hasattr(app, "setStyleSheet")
            and signature != self._applied_signature
        ):
            # Re-polishing every widget is the expensive part of a theme switch, so
            # skip it when the resolved palette did not change (e.g. system -> light).
            app.setPalette(build_palette(self._tokens))  # type: ignore[attr-defined]
            app.setStyleSheet(build_stylesheet(self._tokens))
            self._applied_signature = signature
        self.theme_changed.emit(dict(self._tokens))
