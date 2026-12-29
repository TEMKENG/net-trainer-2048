"""Learning Lens panel: regret-aware view of what the network has really learned.

Renders ``LensEvent`` payloads only (computation lives in ``core.lens`` in the worker).
"""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from nettrainer.core.messages import LensEvent, MoveLensInfo
from nettrainer.gui.i18n import Translator
from nettrainer.gui.theme import LIGHT_TOKENS
from nettrainer.gui.widgets.common import KpiTile, SegmentedBars, StatusDot, caption

CATEGORY_KEYS = {
    "opening": "Opening",
    "midgame": "Midgame",
    "endgame": "Endgame",
    "crowded": "Crowded board",
}
TEACHER_KEYS = {
    "corner": "Hold the corner",
    "score": "Collect points",
    "space": "Make room",
    "playouts": "Random playouts",
}


def _pct(v: float | None, tr: Translator, decimals: int = 0) -> str:
    """Format a 0..1 ratio as a locale-aware percentage string, or ``–``."""
    return "–" if v is None else f"{tr.fmt_float(v * 100, decimals)}%"


class LearningLensPanel(QWidget):
    """KPIs, insight sentence and per-phase exam breakdown."""

    def __init__(self, translator: Translator, parent: QWidget | None = None) -> None:
        """Build Learning Lens status dot, KPI row, insight label, and phase bars."""
        super().__init__(parent)
        self._tr = translator
        self._tokens = dict(LIGHT_TOKENS)
        self._evt: LensEvent | None = None
        self.history: list[tuple[int, float]] = []  # (moves, exam accuracy)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.status = StatusDot()
        lay.addWidget(self.status)

        kpis = QHBoxLayout()
        kpis.setSpacing(16)
        self.kpi_exam = KpiTile("Exam accuracy")
        self.kpi_regret = KpiTile("Exam regret")
        self.kpi_blunder = KpiTile("Blunders")
        self.kpi_ties = KpiTile("Near-ties (live)")
        for k in (self.kpi_exam, self.kpi_regret, self.kpi_blunder, self.kpi_ties):
            kpis.addWidget(k)
        kpis.addStretch()
        lay.addLayout(kpis)

        self.insight = caption("", "muted")
        self.insight.setWordWrap(True)
        lay.addWidget(self.insight)
        self._cat_title = caption("", "section")
        lay.addWidget(self._cat_title)
        self.categories = SegmentedBars()
        lay.addWidget(self.categories)
        self.retranslate()

    # ---- API ------------------------------------------------------------------

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Apply theme ``tokens`` to child bars and re-render status colours."""
        self._tokens = dict(tokens)
        self.categories.set_tokens(tokens)
        self._render()

    def retranslate(self) -> None:
        """Refresh captions, tooltips, empty text, and narrative insight copy."""
        tr = self._tr.tr_text
        self.kpi_exam.set_caption(tr("Exam accuracy"))
        self.kpi_regret.set_caption(tr("Exam regret"))
        self.kpi_blunder.set_caption(tr("Blunders"))
        self.kpi_ties.set_caption(tr("Near-ties (live)"))
        self.kpi_exam.setToolTip(
            tr("Share of held-out exam positions where the network picks the teacher's move.")
        )
        self.kpi_regret.setToolTip(
            tr(
                "Average value the network's move loses, as a share of the gap between the best and the worst move."
            )
        )
        self.kpi_blunder.setToolTip(
            tr(
                "Exam positions where the network's move is closer to the worst move than to the best."
            )
        )
        self.kpi_ties.setToolTip(
            tr(
                "Live positions where the two best moves are almost equal — a miss there is harmless."
            )
        )
        self._cat_title.setText(tr("Skills by game phase (exam)"))
        self.categories.set_empty_text(tr("The first exam runs after about 100 moves."))
        self._render()

    def on_lens(self, evt: LensEvent) -> None:
        """Record new exam accuracy history and re-render the lens panel."""
        if evt.exam is not None and (not self.history or self.history[-1][0] != evt.exam.moves):
            if self.history and evt.exam.moves < self.history[-1][0]:
                self.history.clear()  # network rebuilt: a new learning curve starts
            self.history.append((evt.exam.moves, evt.exam.accuracy))
        if evt.exam is None and self.history and self._evt is not None and self._evt.exam:
            self.history.clear()  # reference teacher changed
        self._evt = evt
        self._render()

    @staticmethod
    def describe_move(info: MoveLensInfo | None, tr: Translator) -> str:
        """One-line regret description for the Last-decision panel."""
        if info is None:
            return ""
        regret = tr.fmt_float(info.regret * 100, 1)
        if info.near_tie:
            return tr.tr_text("Regret {r}% · near-tie: two moves are almost equal", r=regret)
        return tr.tr_text("Regret {r}% of the gap between best and worst move", r=regret)

    # ---- Rendering --------------------------------------------------------------

    def _render(self) -> None:
        """Populate status text, KPI values, narrative summary, and phase bar rows."""
        tr, t = self._tr.tr_text, self._tokens
        evt = self._evt
        if evt is None or evt.status == "off":
            self.status.set_state(tr("Learning Lens is off"), t["status_off"], t["text_muted"])
            return
        teacher = tr(TEACHER_KEYS.get(evt.reference_teacher, evt.reference_teacher))
        if evt.status == "building":
            self.status.set_state(
                tr(
                    "Preparing exam: {done}/{total} positions labelled by {teacher}",
                    done=evt.build_done,
                    total=evt.build_total,
                    teacher=teacher,
                ),
                t["status_warn"],
                t["text_muted"],
            )
        elif evt.status == "ready":
            self.status.set_state(
                tr(
                    "Exam: {n} held-out positions · reference {teacher}, look-ahead {d}",
                    n=evt.exam_size,
                    teacher=teacher,
                    d=evt.reference_depth,
                ),
                t["status_ok"],
                t["text_muted"],
            )
        else:
            self.status.set_state(tr("Exam unavailable"), t["status_off"], t["text_muted"])

        live, exam = evt.live, evt.exam
        self.kpi_exam.set_value(_pct(exam.accuracy if exam else None, self._tr, 1))
        self.kpi_regret.set_value(_pct(exam.regret_mean if exam else None, self._tr, 1))
        self.kpi_blunder.set_value(_pct(exam.blunder_rate if exam else None, self._tr))
        self.kpi_ties.set_value(_pct(live.near_tie_share, self._tr))

        parts: list[str] = []
        if live.n and live.hard_agreement is not None and live.soft_agreement is not None:
            parts.append(
                tr(
                    "Last {n} moves: {hard} exact matches, {soft} as good as the teacher "
                    "(misses on near-ties are harmless).",
                    n=live.n,
                    hard=_pct(live.hard_agreement, self._tr),
                    soft=_pct(live.soft_agreement, self._tr),
                )
            )
        if live.agreement_on_sharp is not None and live.agreement_on_near_ties is not None:
            parts.append(
                tr(
                    "Agreement on clear positions {sharp} vs. near-ties {tie}.",
                    sharp=_pct(live.agreement_on_sharp, self._tr),
                    tie=_pct(live.agreement_on_near_ties, self._tr),
                )
            )
        if exam is not None:
            line = tr(
                "Exam after {moves} moves: {soft} as good as the teacher, {flips} answers changed.",
                moves=self._tr.fmt_int(exam.moves),
                soft=_pct(exam.soft_accuracy, self._tr),
                flips=exam.flips,
            )
            if exam.excluded:
                line += " " + tr(
                    "{n} positions skipped because they are in the training buffer.",
                    n=exam.excluded,
                )
            parts.append(line)
        self.insight.setText(" ".join(parts))

        rows = []
        if exam is not None:
            for cat in exam.categories:
                rows.append(
                    (
                        tr(CATEGORY_KEYS.get(cat.name, cat.name)),
                        cat.accuracy,
                        f"{_pct(cat.accuracy, self._tr)} · n={cat.n}",
                        "accent_network",
                    )
                )
        self.categories.set_rows(rows)
