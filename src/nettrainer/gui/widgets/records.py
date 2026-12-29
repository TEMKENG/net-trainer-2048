"""Records panel, best-tile badges and tile ladder (section 4.6).

Badges are custom painted (no per-move ``setStyleSheet``, which re-polished three
widgets on every move before) and all labels are translated.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nettrainer.core.messages import BestTileTriple, RecordSummary
from nettrainer.gui.i18n import Translator
from nettrainer.gui.widgets.common import SegmentedBars, TileBadge, caption


def _tr(translator: Translator | None, key: str, **kw: object) -> str:
    """Translate ``key`` when a translator is provided, else format ``key`` directly."""
    if translator is None:
        return key.format(**kw) if kw else key
    return translator.tr_text(key, **kw)


class BestTileBar(QWidget):
    """Always-visible best tile triple: game, session, all time (FR-REC-10, FR-REC-11)."""

    def __init__(self, translator: Translator | None = None, parent: QWidget | None = None) -> None:
        """Build the game, session, and all-time tile badges with flash timer."""
        super().__init__(parent)
        self._tr = translator
        self._reduce_motion = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self._title = caption("", "caption")
        self._title.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._game_badge = TileBadge()
        self._sess_badge = TileBadge()
        self._all_badge = TileBadge()
        layout.addWidget(self._title)
        layout.addSpacing(6)
        for b in (self._game_badge, self._sess_badge, self._all_badge):
            layout.addWidget(b)

        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.setInterval(2000)
        self._highlight_timer.timeout.connect(self._clear_highlight)
        self._last_triple = BestTileTriple()
        self.retranslate()

    def retranslate(self) -> None:
        """Refresh the heading, badge captions, and tooltip text."""
        self._title.setText(_tr(self._tr, "Best tile"))
        self._game_badge.set_label(_tr(self._tr, "game"))
        self._sess_badge.set_label(_tr(self._tr, "session"))
        self._all_badge.set_label(_tr(self._tr, "all time"))
        self.setToolTip(_tr(self._tr, "Best tile in this game, this session and of all time."))

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Forward theme colour ``tokens`` to all three tile badges."""
        for b in (self._game_badge, self._sess_badge, self._all_badge):
            b.set_tokens(tokens)

    def set_reduce_motion(self, reduce: bool) -> None:
        """Disable the timed session-record flash when reduced motion is enabled."""
        self._reduce_motion = reduce

    def update_tiles(self, triple: BestTileTriple, highlight_session: bool = False) -> None:
        """Update badge values and optionally flash the session badge outline."""
        self._last_triple = triple
        self._game_badge.set_value(triple.game)
        sticky = self._highlight_timer.isActive()
        self._sess_badge.set_value(triple.session, highlight=highlight_session or sticky)
        self._all_badge.set_value(triple.all_time)
        # Reduce motion keeps the outline (static cue) but skips the timed flash.
        if highlight_session and not self._reduce_motion:
            self._highlight_timer.start()

    def _clear_highlight(self) -> None:
        """Clear the temporary session-record outline after the flash timer expires."""
        self._sess_badge.set_value(self._last_triple.session, highlight=False)

    @property
    def values(self) -> tuple[int, int, int]:
        """Tuple of ``(game, session, all_time)`` best tile values."""
        return (self._game_badge.value, self._sess_badge.value, self._all_badge.value)


class RecordsPanel(QWidget):
    """Best so far: session and all-time records (FR-REC-01..09)."""

    reset_requested = Signal()

    def __init__(self, translator: Translator, parent: QWidget | None = None) -> None:
        """Build the session vs. all-time records grid and reset button."""
        super().__init__(parent)
        self._tr = translator
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)
        self._lbl_score = QLabel()
        self._lbl_tile = QLabel()
        self._lbl_len = QLabel()
        self._lbl_agree = QLabel()
        self._hdr_session = caption("", "caption")
        self._hdr_all = caption("", "caption")
        grid.addWidget(self._hdr_session, 0, 1, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(self._hdr_all, 0, 2, Qt.AlignmentFlag.AlignRight)

        self._s_score, self._a_score = QLabel("0"), QLabel("0")
        self._s_tile, self._a_tile = QLabel("0"), QLabel("0")
        self._s_len, self._a_len = QLabel("0"), QLabel("0")
        self._s_agree, self._a_agree = QLabel("0%"), QLabel("0%")
        rows = [
            (self._lbl_score, self._s_score, self._a_score),
            (self._lbl_tile, self._s_tile, self._a_tile),
            (self._lbl_len, self._s_len, self._a_len),
            (self._lbl_agree, self._s_agree, self._a_agree),
        ]
        for r_idx, (lbl, sv, av) in enumerate(rows, start=1):
            grid.addWidget(lbl, r_idx, 0)
            grid.addWidget(sv, r_idx, 1, Qt.AlignmentFlag.AlignRight)
            grid.addWidget(av, r_idx, 2, Qt.AlignmentFlag.AlignRight)
        grid.setColumnStretch(0, 1)
        layout.addLayout(grid)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._reset_btn = QPushButton()
        self._reset_btn.setProperty("variant", "ghost")
        self._reset_btn.clicked.connect(self.reset_requested.emit)
        btn_row.addWidget(self._reset_btn)
        layout.addLayout(btn_row)
        self.retranslate()

    def retranslate(self) -> None:
        """Update row labels, column headers, and reset button copy."""
        tr = self._tr.tr_text
        self._reset_btn.setText(tr("Reset records"))
        self._reset_btn.setToolTip(tr("Clear all stored games and all-time records."))
        self._lbl_score.setText(tr("Score"))
        self._lbl_tile.setText(tr("Best tile"))
        self._lbl_len.setText(tr("Longest game"))
        self._lbl_agree.setText(tr("Agreement"))
        self._hdr_session.setText(tr("Session"))
        self._hdr_all.setText(tr("All time"))

    def update_records(self, rec: RecordSummary) -> None:
        """Format and populate session and all-time metrics from ``rec``."""
        fi, ff = self._tr.fmt_int, self._tr.fmt_float
        self._s_score.setText(fi(rec.session_score))
        self._a_score.setText(fi(rec.all_time_score))
        self._s_tile.setText(fi(rec.session_best_tile))
        self._a_tile.setText(fi(rec.all_time_best_tile))
        self._s_len.setText(fi(rec.session_longest_game))
        self._a_len.setText(fi(rec.all_time_longest_game))
        self._s_agree.setText(f"{ff(rec.session_best_agreement * 100, 1)}%")
        self._a_agree.setText(f"{ff(rec.all_time_best_agreement * 100, 1)}%")


class TileLadderWidget(QWidget):
    """How many finished games reached each tile from 256 up to the win target (FR-REC-12)."""

    def __init__(self, translator: Translator | None = None, parent: QWidget | None = None) -> None:
        """Create the tile-ladder section title and segmented bar widget."""
        super().__init__(parent)
        self._tr = translator
        self._ladder: dict[int, int] = {}
        self._total = 0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(4)
        self._title = caption("", "section")
        self._bars = SegmentedBars()
        lay.addWidget(self._title)
        lay.addWidget(self._bars)
        self.retranslate()

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Apply theme colour ``tokens`` to the underlying segmented bars."""
        self._bars.set_tokens(tokens)

    def retranslate(self) -> None:
        """Refresh the title, empty-state text, and redraw ladder rows."""
        self._title.setText(_tr(self._tr, "Tile ladder"))
        self._bars.set_empty_text(_tr(self._tr, "No finished games yet."))
        self.update_ladder(self._ladder, self._total)

    def update_ladder(self, ladder: dict[int, int], total_games: int) -> None:
        """Update ladder bars with counts and shares across ``total_games``."""
        if ladder == self._ladder and total_games == self._total and self._bars._rows:
            return
        self._ladder, self._total = dict(ladder), int(total_games)
        if not ladder or total_games <= 0:
            self._bars.set_rows([])
            return
        rows = []
        for tile in sorted(ladder):
            cnt = ladder[tile]
            share = cnt / total_games
            rows.append((f"≥ {tile}", share, f"{cnt} · {share * 100:.0f}%", "accent_network"))
        self._bars.set_rows(rows)

    @property
    def text(self) -> str:
        """Compact ``tile: count`` summary string for testing."""
        return " · ".join(f"{t}: {c}" for t, c in sorted(self._ladder.items()))
