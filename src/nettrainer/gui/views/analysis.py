"""Analysis sub-views: Main effects summary and Shapley breakdown (section 4.8).

Pure Python / Qt — does not import ``core.analysis`` to satisfy ARC-06.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

_SETTINGS = ("optimizer", "lr", "batch_size", "hidden", "epochs", "teacher", "depth")
_METRIC_MAP = {"agreement": "val_acc", "loss": "val_loss", "score": "score_mean"}


def _canon(v: Any) -> Any:
    return tuple(v) if isinstance(v, list) else v


def _fmt(v: Any) -> str:
    return ",".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)


class AnalysisSummaryWidget(QWidget):
    """Displays main effects per setting and Shapley contribution for the selected run."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._effects_lbl = QLabel("Main effects will appear here once runs finish.")
        self._effects_lbl.setWordWrap(True)
        self._shapley_lbl = QLabel("Select a run to see how each setting shifted its result.")
        self._shapley_lbl.setWordWrap(True)
        layout.addWidget(self._effects_lbl)
        layout.addWidget(self._shapley_lbl)

    def set_tokens(self, _tokens: dict[str, str]) -> None:
        self.update()

    def set_data(
        self,
        runs: list[dict[str, Any]],
        metric: str,
        selected_run_id: str | None,
    ) -> None:
        self.update_analysis(runs, metric, selected_run_id)

    def update_analysis(
        self,
        runs: list[dict[str, Any]],
        metric: str,
        selected_run_id: str | None,
    ) -> None:
        mkey = _METRIC_MAP.get(metric, "val_acc")
        valid = [r for r in runs if r.get("status") == "done" and r.get(mkey) is not None]
        if not valid:
            self._effects_lbl.setText("Main effects will appear here once runs finish.")
            self._shapley_lbl.setText("Select a run to see its Shapley contributions.")
            return

        varying = [k for k in _SETTINGS if len({_canon(r["config"].get(k)) for r in valid}) > 1]
        lines = ["Effect of each setting:"]
        for k in varying:
            buckets: dict[Any, list[float]] = {}
            for r in valid:
                buckets.setdefault(_canon(r["config"].get(k)), []).append(float(r[mkey]))
            parts = []
            for val, nums in sorted(buckets.items(), key=lambda kv: _fmt(kv[0])):
                mean = sum(nums) / len(nums)
                lo, hi = min(nums), max(nums)
                if metric == "agreement":
                    parts.append(f"{_fmt(val)}: {mean * 100:.1f}% ({lo * 100:.0f}–{hi * 100:.0f}%)")
                else:
                    parts.append(f"{_fmt(val)}: {mean:.3f} ({lo:.2f}–{hi:.2f})")
            lines.append(f"• {k}: " + " | ".join(parts))
        self._effects_lbl.setText("\n".join(lines))

        if selected_run_id is None:
            self._shapley_lbl.setText("Click a run in the table or chart to see its breakdown.")
            return

        target = next((r for r in valid if r["id"] == selected_run_id), None)
        if target is None or not varying:
            self._shapley_lbl.setText("Only one configuration was tested; no setting differences.")
            return

        overall = sum(float(r[mkey]) for r in valid) / len(valid)
        t_vals = [_canon(target["config"].get(k)) for k in varying]
        n = len(varying)
        fact = [math.factorial(i) for i in range(n + 1)]
        denom = float(fact[n])

        def v_sub(mask: int) -> float:
            if mask == 0:
                return overall
            idxs = [i for i in range(n) if (mask >> i) & 1]
            matched = [
                float(r[mkey])
                for r in valid
                if all(_canon(r["config"].get(varying[i])) == t_vals[i] for i in idxs)
            ]
            return sum(matched) / len(matched) if matched else overall

        s_parts = [f"Why this result? (mean={overall:.3f}, run={float(target[mkey]):.3f}):"]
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
            s_parts.append(f"  {feat}={_fmt(t_vals[i])}: {phi:+.4f}")
        self._shapley_lbl.setText("\n".join(s_parts))


AnalysisPanel = AnalysisSummaryWidget
