"""Runtime translation loader for German, English, and French (section 4.11)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from PySide6.QtCore import QLocale, QObject, Signal

from nettrainer.gui.resources import gui_asset_path

I18N_DIR = gui_asset_path("i18n")
SUPPORTED_LANGUAGES: tuple[str, ...] = ("de", "en", "fr")


def load_ts_catalog(lang: str) -> dict[str, str]:
    """Parse a Qt Linguist ``.ts`` file into a ``{source: translation}`` dictionary."""
    path = I18N_DIR / f"{lang}.ts"
    if not path.exists():
        return {}
    tree = ET.parse(path)
    root = tree.getroot()
    catalog: dict[str, str] = {}
    for msg in root.findall(".//message"):
        src_el = msg.find("source")
        tr_el = msg.find("translation")
        if src_el is not None and src_el.text is not None:
            text = tr_el.text if (tr_el is not None and tr_el.text) else src_el.text
            catalog[src_el.text] = text
    return catalog


def check_missing_translations() -> dict[str, list[str]]:
    """Return missing translation keys for German and French compared to English (FR-I18N-07)."""
    en = load_ts_catalog("en")
    missing: dict[str, list[str]] = {}
    for lang in ("de", "fr"):
        cat = load_ts_catalog(lang)
        miss = [k for k in en if k not in cat or not cat[k].strip()]
        if miss:
            missing[lang] = miss
    return missing


class Translator(QObject):
    """Runtime UI translator with instant language switching and locale formatting."""

    language_changed = Signal(str)

    def __init__(self, initial_language: str = "de") -> None:
        """Load all ``.ts`` catalogs and select the initial language and locale."""
        super().__init__()
        self._catalogs: dict[str, dict[str, str]] = {
            lang: load_ts_catalog(lang) for lang in SUPPORTED_LANGUAGES
        }
        self._language = initial_language if initial_language in SUPPORTED_LANGUAGES else "de"
        self._locale = self._make_locale(self._language)

    @property
    def language(self) -> str:
        """Active two-letter language code (``de``, ``en``, or ``fr``)."""
        return self._language

    @property
    def locale(self) -> QLocale:
        """Qt locale corresponding to the active language."""
        return self._locale

    @staticmethod
    def _make_locale(lang: str) -> QLocale:
        """Return the ``QLocale`` matching language code ``lang``."""
        if lang == "de":
            return QLocale(QLocale.Language.German, QLocale.Country.Germany)
        if lang == "fr":
            return QLocale(QLocale.Language.French, QLocale.Country.France)
        return QLocale(QLocale.Language.English, QLocale.Country.UnitedStates)

    def set_language(self, lang: str) -> None:
        """Switch the active language and emit ``language_changed``."""
        if lang not in SUPPORTED_LANGUAGES:
            lang = "en"
        self._language = lang
        self._locale = self._make_locale(lang)
        self.language_changed.emit(lang)

    def tr_text(self, source: str, **kwargs: object) -> str:
        """Translate ``source`` into the active language, falling back to English (FR-I18N-07)."""
        cat = self._catalogs.get(self._language, {})
        text = cat.get(source) or self._catalogs.get("en", {}).get(source) or source
        if kwargs:
            try:
                return text.format(**kwargs)
            except KeyError:
                return text
        return text

    def fmt_float(self, value: float, decimals: int = 3) -> str:
        """Format a floating-point number using the active language locale (FR-I18N-05)."""
        return self._locale.toString(float(value), "f", decimals)

    def fmt_int(self, value: int) -> str:
        """Format an integer with locale grouping separators (FR-I18N-05)."""
        return self._locale.toString(int(value))

    def error_text(self, code: str, params: dict[str, object] | None = None) -> str:
        """Turn a backend error code into a translated user-facing sentence (FR-I18N-06)."""
        key = f"ERR_{code}"
        return self.tr_text(key, **(params or {}))
