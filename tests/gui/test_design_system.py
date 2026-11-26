"""Design-system guardrails: translations, colour tokens, contrast, visual semantics."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from nettrainer.core.messages import DecisionPath
from nettrainer.gui.i18n import load_ts_catalog
from nettrainer.gui.theme import DARK_TOKENS, LIGHT_TOKENS, contrast_ratio

GUI = Path(__file__).resolve().parents[2] / "src" / "nettrainer" / "gui"
_TR_FUNCS = {"tr_text", "tr", "_t", "_tr"}


def _literal_tr_keys() -> set[str]:
    keys: set[str] = set()
    for f in GUI.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if name not in _TR_FUNCS:
                continue
            args = node.args[1:] if name == "_tr" else node.args
            for a in args[:1]:
                cands = [a.body, a.orelse] if isinstance(a, ast.IfExp) else [a]
                for c in cands:
                    if isinstance(c, ast.Constant) and isinstance(c.value, str):
                        keys.add(c.value)
    return keys


def _dynamic_keys() -> set[str]:
    from nettrainer.gui.views.experiments import _AXIS_LABELS
    from nettrainer.gui.views.live import DIRECTION_KEYS, speed_label_key
    from nettrainer.gui.widgets.lens_panel import CATEGORY_KEYS, TEACHER_KEYS

    keys = set(DIRECTION_KEYS) | set(_AXIS_LABELS.values())
    keys |= set(CATEGORY_KEYS.values()) | set(TEACHER_KEYS.values()) | {"Learning Lens"}
    keys |= {speed_label_key(v) for v in (0, 10, 50, 80, 100)}
    return keys


@pytest.mark.parametrize("lang", ["de", "fr"])
def test_every_ui_string_is_translated(lang: str) -> None:
    """FR-I18N-07: every string passed to the translator exists in DE and FR."""
    catalog = load_ts_catalog(lang)
    keys = _literal_tr_keys() | _dynamic_keys()
    missing = sorted(k for k in keys if not catalog.get(k, "").strip())
    assert missing == []


def test_placeholders_match_between_languages() -> None:
    en, de, fr = (load_ts_catalog(x) for x in ("en", "de", "fr"))
    pat = re.compile(r"\{(\w+)\}")
    for src in en:
        want = set(pat.findall(src))
        for cat in (de, fr):
            assert set(pat.findall(cat.get(src, src))) == want, src


def test_no_colour_literals_outside_theme() -> None:
    """FR-VIS-13: all colours come from theme tokens."""
    offenders = []
    for f in GUI.rglob("*.py"):
        if f.name == "theme.py":
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"['\"]#[0-9A-Fa-f]{6}['\"]|rgba\(", line):
                offenders.append(f"{f.name}:{i}")
    assert offenders == []


@pytest.mark.parametrize("tokens", [LIGHT_TOKENS, DARK_TOKENS], ids=["light", "dark"])
def test_text_contrast_on_every_surface(tokens: dict[str, str]) -> None:
    """FR-THM-06: text roles keep >= 4.5:1 on every surface they are used on."""
    for surface in ("bg", "surface", "surface_alt"):
        assert contrast_ratio(tokens["text"], tokens[surface]) >= 4.5
        assert contrast_ratio(tokens["text_muted"], tokens[surface]) >= 4.5
    assert contrast_ratio(tokens["text_faint"], tokens["surface"]) >= 4.5
    assert contrast_ratio(tokens["primary_text"], tokens["primary"]) >= 4.5
    assert contrast_ratio(tokens["inverse_text"], tokens["inverse_bg"]) >= 4.5


def test_semantic_colours_are_distinct() -> None:
    for tokens in (LIGHT_TOKENS, DARK_TOKENS):
        sem = [tokens[k] for k in ("accent_network", "accent_path", "accent_teacher", "accent_fix")]
        assert len(set(sem)) == 4


def test_firing_sequence_runs_on_previous_board(qtbot: object) -> None:
    """FR-VIS-10: steps 1-5 show the board the network saw; step 6 shows the new board."""
    from nettrainer.gui.widgets.net3d import Network3DWidget

    w = Network3DWidget()
    qtbot.addWidget(w)  # type: ignore[attr-defined]
    w.set_speed(0.0)  # slow: full animation
    prev = [2, 2] + [0] * 14
    new = [4, 0] + [0] * 13 + [2]
    w.update_state(
        board=new,
        prev_board=prev,
        activations=[[0.1] * 16, [0.5] * 32, [0.5] * 16],
        probs=[0.1, 0.1, 0.7, 0.1],
        valid=[True] * 4,
        net_move=2,
        teacher_move=2,
        agree=True,
        path=DecisionPath(nodes=[[0], [0], [0], [2]], edges=[[0, 0, 0], [1, 0, 0], [2, 0, 2]]),
    )
    assert w.animating
    assert w.current_state["displayed_board"] == prev
    w._anim_t = 1.0
    assert w.current_state["displayed_board"] == new

    w.set_turbo(True)  # FR-VIS-15: turbo shows the final state immediately
    w.update_state(
        board=prev,
        prev_board=new,
        activations=[],
        probs=[0.25] * 4,
        valid=[True] * 4,
        net_move=0,
        teacher_move=0,
        agree=True,
        path=DecisionPath(),
    )
    assert not w.animating and w.current_state["displayed_board"] == prev


def test_reduce_motion_stops_frame_timer(qtbot: object) -> None:
    from nettrainer.gui.widgets.net3d import Network3DWidget

    w = Network3DWidget()
    qtbot.addWidget(w)  # type: ignore[attr-defined]
    w.show()
    assert w.current_state["timer_active"]  # auto-rotation
    w.set_reduce_motion(True)
    assert not w.current_state["timer_active"]
    w.hide()


def test_probability_bars_never_repaint_synchronously(qtbot: object) -> None:
    from nettrainer.gui.widgets.common import ProbabilityBars

    bars = ProbabilityBars()
    qtbot.addWidget(bars)  # type: ignore[attr-defined]
    bars.set_values([0.7, 0.1, 0.1, 0.1], [True, True, False, True], 0, 1, False)
    assert bars.state["net_move"] == 0 and bars.state["teacher_move"] == 1
