"""Records panel, Best Tile bar, and Tile Ladder widgets (section 4.6)."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nettrainer.core.messages import BestTileTriple, RecordSummary
from nettrainer.gui.i18n import Translator
from nettrainer.gui.theme import LIGHT_TOKENS, TILE_COLORS


def _tile_badge_style(value: int, highlight: bool = False) -> str:
    bg, fg = TILE_COLORS.get(value, ("#3C3A32", "#F9F6F2"))
    border = "2px solid #EA580C" if highlight else "1px solid rgba(0,0,0,0.15)"
    return (
        f"background-color: {bg}; color: {fg}; border: {border}; "
        "border-radius: 4px; padding: 2px 7px; font-weight: 700;"
    )


class BestTileBar(QWidget):
    """Always-visible best tile triple under the network view (FR-REC-10, FR-REC-11)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._reduce_motion = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)

        self._title = QLabel("Best tile:")
        self._game_badge = QLabel("0")
        self._game_lbl = QLabel("game")
        self._sess_badge = QLabel("0")
        self._sess_lbl = QLabel("session")
        self._all_badge = QLabel("0")
        self._all_lbl = QLabel("all time")

        for w in (
            self._title,
            self._game_badge,
            self._game_lbl,
            self._sess_badge,
            self._sess_lbl,
            self._all_badge,
            self._all_lbl,
        ):
            layout.addWidget(w)
        layout.addStretch()

        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.setInterval(2000)
        self._highlight_timer.timeout.connect(self._clear_highlight)
        self._last_triple = BestTileTriple()
        self.update_tiles(self._last_triple, highlight_session=False)

    def set_reduce_motion(self, reduce: bool) -> None:
        self._reduce_motion = reduce

    def update_tiles(self, triple: BestTileTriple, highlight_session: bool = False) -> None:
        self._last_triple = triple
        self._game_badge.setText(str(triple.game))
        self._sess_badge.setText(str(triple.session))
        self._all_badge.setText(str(triple.all_time))
        self._game_badge.setStyleSheet(_tile_badge_style(triple.game))
        self._sess_badge.setStyleSheet(
            _tile_badge_style(triple.session, highlight=highlight_session)
        )
        self._all_badge.setStyleSheet(_tile_badge_style(triple.all_time))
        if highlight_session and not self._reduce_motion:
            self._highlight_timer.start()

    def _clear_highlight(self) -> None:
        self._sess_badge.setStyleSheet(_tile_badge_style(self._last_triple.session, False))


class RecordsPanel(QFrame):
    """Best so far panel showing current, session, and all-time records (FR-REC-01..09)."""

    reset_requested = Signal()

    def __init__(self, translator: Translator, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("panel", True)
        self._tr = translator
        self._tokens = dict(LIGHT_TOKENS)

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self._title = QLabel(translator.tr_text("Best so far"))
        self._title.setStyleSheet("font-weight: 600;")
        self._reset_btn = QPushButton(translator.tr_text("Reset records"))
        self._reset_btn.setToolTip("Clear all stored games and all-time records.")
        self._reset_btn.clicked.connect(self.reset_requested.emit)
        header.addWidget(self._title)
        header.addStretch()
        header.addWidget(self._reset_btn)
        layout.addLayout(header)

        grid = QGridLayout()
        self._lbl_score = QLabel(translator.tr_text("Score"))
        self._lbl_tile = QLabel(translator.tr_text("Best tile"))
        self._lbl_len = QLabel(translator.tr_text("Longest game"))
        self._lbl_agree = QLabel(translator.tr_text("Agreement"))

        grid.addWidget(QLabel(""), 0, 0)
        grid.addWidget(QLabel("Session"), 0, 1, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(QLabel("All time"), 0, 2, Qt.AlignmentFlag.AlignRight)

        self._s_score = QLabel("0")
        self._a_score = QLabel("0")
        self._s_tile = QLabel("0")
        self._a_tile = QLabel("0")
        self._s_len = QLabel("0")
        self._a_len = QLabel("0")
        self._s_agree = QLabel("0%")
        self._a_agree = QLabel("0%")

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
        layout.addLayout(grid)

    def retranslate(self) -> None:
        self._title.setText(self._tr.tr_text("Best so far"))
        self._reset_btn.setText(self._tr.tr_text("Reset records"))
        self._lbl_score.setText(self._tr.tr_text("Score"))
        self._lbl_tile.setText(self._tr.tr_text("Best tile"))
        self._lbl_len.setText(self._tr.tr_text("Longest game"))
        self._lbl_agree.setText(self._tr.tr_text("Agreement"))

    def update_records(self, rec: RecordSummary) -> None:
        self._s_score.setText(self._tr.fmt_int(rec.session_score))
        self._a_score.setText(self._tr.fmt_int(rec.all_time_score))
        self._s_tile.setText(self._tr.fmt_int(rec.session_best_tile))
        self._a_tile.setText(self._tr.fmt_int(rec.all_time_best_tile))
        self._s_len.setText(self._tr.fmt_int(rec.session_longest_game))
        self._a_len.setText(self._tr.fmt_int(rec.all_time_longest_game))
        self._s_agree.setText(f"{self._tr.fmt_float(rec.session_best_agreement * 100, 1)}%")
        self._a_agree.setText(f"{self._tr.fmt_float(rec.all_time_best_agreement * 100, 1)}%")


class TileLadderWidget(QWidget):
    """Displays how many games reached each tile from 256 up to win target (FR-REC-12)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 4, 0, 0)
        self._label = QLabel("Tile ladder: no finished games yet.")
        self._label.setWordWrap(True)
        self._layout.addWidget(self._label)

    def update_ladder(self, ladder: dict[int, int], total_games: int) -> None:
        if not ladder or total_games <= 0:
            self._label.setText("Tile ladder: no finished games yet.")
            return
        parts = []
        for tile in sorted(ladder.keys()):
            cnt = ladder[tile]
            pct = (cnt / total_games) * 100.0
            parts.append(f"{tile}: {cnt} ({pct:.0f}%)")
        self._label.setText("Tile ladder — " + " · ".join(parts))
