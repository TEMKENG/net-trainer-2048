"""Analysis sub-views: Main effects summary and Shapley breakdown (section 4.8).

Pure Python / Qt — does not import ``core.analysis`` to satisfy ARC-06.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from nettrainer.gui.widgets.common import SegmentedBars

_SETTINGS = ("optimizer", "lr", "batch_size", "hidden", "epochs", "teacher", "depth")
_METRIC_MAP = {"agreement": "val_acc", "loss": "val_loss", "score": "score_mean"}


def _canon(v: Any) -> Any:
    """Convert list hyperparameter values to hashable tuples for grouping."""
    return tuple(v) if isinstance(v, list) else v


def _fmt(v: Any) -> str:
    """Format a scalar or sequence hyperparameter value as a compact label."""
    return ",".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)


class AnalysisSummaryWidget(QWidget):
    """Main effects per setting (bars with range) and Shapley contributions of a run."""

    def __init__(self, translator: Any = None, parent: QWidget | None = None) -> None:
        """Create stacked main-effects and Shapley bar sections."""
        super().__init__(parent)
        self._tr = translator
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._effects_title = QLabel()
        self._effects_title.setProperty("role", "section")
        self._effects = SegmentedBars()
        self._shapley_title = QLabel()
        self._shapley_title.setProperty("role", "section")
        self._shapley_title.setWordWrap(True)
        self._shapley = SegmentedBars()
        for w in (self._effects_title, self._effects, self._shapley_title, self._shapley):
            layout.addWidget(w)
        self._last: tuple[list[dict[str, Any]], str, str | None] = ([], "agreement", None)
        self.retranslate()

    def _t(self, key: str, **kw: object) -> str:
        """Translate ``key`` with optional formatting keywords."""
        if self._tr is None:
            return key.format(**kw) if kw else key
        return str(self._tr.tr_text(key, **kw))

    def retranslate(self) -> None:
        """Refresh headings, empty-state text, and recompute displayed analysis."""
        self._effects_title.setText(self._t("Effect of each setting"))
        self._effects.set_empty_text(self._t("Main effects will appear here once runs finish."))
        self._shapley.set_empty_text(
            self._t("Click a run in the table or chart to see its breakdown.")
        )
        self.update_analysis(*self._last)

    def set_tokens(self, tokens: dict[str, str]) -> None:
        """Apply theme colour ``tokens`` to both bar charts."""
        self._effects.set_tokens(tokens)
        self._shapley.set_tokens(tokens)

    def set_data(
        self,
        runs: list[dict[str, Any]],
        metric: str,
        selected_run_id: str | None,
    ) -> None:
        """Alias for ``update_analysis`` matching the panel API."""
        self.update_analysis(runs, metric, selected_run_id)

    def update_analysis(
        self,
        runs: list[dict[str, Any]],
        metric: str,
        selected_run_id: str | None,
    ) -> None:
        """Recompute main-effect averages and exact Shapley contributions for the selected run."""
        self._last = (runs, metric, selected_run_id)
        mkey = _METRIC_MAP.get(metric, "val_acc")
        valid = [r for r in runs if r.get("status") == "done" and r.get(mkey) is not None]
        self._shapley_title.setText(self._t("Why this result?"))
        if not valid:
            self._effects.set_rows([])
            self._shapley.set_rows([])
            return

        varying = [k for k in _SETTINGS if len({_canon(r["config"].get(k)) for r in valid}) > 1]
        all_vals = [float(r[mkey]) for r in valid]
        lo_all, hi_all = min(all_vals), max(all_vals)
        span_all = max(hi_all - lo_all, 1e-9)
        rows: list[tuple[str, float, str, str]] = []
        for k in varying:
            buckets: dict[Any, list[float]] = {}
            for r in valid:
                buckets.setdefault(_canon(r["config"].get(k)), []).append(float(r[mkey]))
            for val, nums in sorted(buckets.items(), key=lambda kv: _fmt(kv[0])):
                mean = sum(nums) / len(nums)
                norm = (mean - lo_all) / span_all
                if metric == "loss":
                    norm = 1.0 - norm
                text = f"{mean * 100:.1f}%" if metric == "agreement" else f"{mean:.3f}"
                rows.append((f"{k}={_fmt(val)}", 0.08 + 0.92 * norm, text, "accent_network"))
        self._effects.set_rows(rows)

        if selected_run_id is None:
            self._shapley.set_rows([])
            return
        target = next((r for r in valid if r["id"] == selected_run_id), None)
        if target is None or not varying:
            self._shapley.set_empty_text(
                self._t("Only one configuration was tested; no setting differences.")
            )
            self._shapley.set_rows([])
            return

        overall = sum(all_vals) / len(valid)
        t_vals = [_canon(target["config"].get(k)) for k in varying]
        n = len(varying)
        fact = [math.factorial(i) for i in range(n + 1)]
        denom = float(fact[n])

        def v_sub(mask: int) -> float:
            """Average metric over completed runs matching the coalition bitmask."""
            if mask == 0:
                return overall
            idxs = [i for i in range(n) if (mask >> i) & 1]
            matched = [
                float(r[mkey])
                for r in valid
                if all(_canon(r["config"].get(varying[i])) == t_vals[i] for i in idxs)
            ]
            return sum(matched) / len(matched) if matched else overall

        phis: list[tuple[str, float]] = []
        for i, feat in enumerate(varying):
            bit_i = 1 << i
            others = [j for j in range(n) if j != i]
            phi = 0.0
            for sz in range(n):
                w = (fact[sz] * fact[n - sz - 1]) / denom
                for comb in itertools.combinations(others, sz):
                    mask = 0
                    for j in comb:
                        mask |= 1 << j
                    phi += w * (v_sub(mask | bit_i) - v_sub(mask))
            phis.append((f"{feat}={_fmt(t_vals[i])}", phi))
        self._shapley_title.setText(
            self._t(
                "Why this result? Mean {mean} → run {run}",
                mean=f"{overall:.3f}",
                run=f"{float(target[mkey]):.3f}",
            )
        )
        biggest = max((abs(v) for _, v in phis), default=0.0) or 1.0
        self._shapley.set_rows(
            [
                (
                    name,
                    abs(phi) / biggest,
                    f"{phi:+.4f}",
                    "accent_network" if (phi >= 0) != (metric == "loss") else "accent_inactive",
                )
                for name, phi in phis
            ]
        )

    @property
    def effects_text(self) -> str:
        """Pipe-joined summary of main-effect rows for testing and accessibility."""
        return " | ".join(f"{r[0]}: {r[2]}" for r in self._effects._rows)


AnalysisPanel = AnalysisSummaryWidget
