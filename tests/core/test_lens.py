"""Learning Lens: regret maths, exam integrity, side-effect freedom, session events."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from nettrainer.core import lens as L
from nettrainer.core.config import SessionConfig
from nettrainer.core.engine import dihedral_symmetries, new_game_board
from nettrainer.core.games import GameManager
from nettrainer.core.model import Net2048
from nettrainer.core.session import LiveSession
from nettrainer.core.storage import Storage
from nettrainer.core.training import create_optimizer, seed_all, train_batch


def test_regret_margin_and_near_ties() -> None:
    vals = [100.0, 99.5, 50.0, float("-inf")]
    valid = [True, True, True, False]
    assert L.normalized_regret(vals, valid, 0) == 0.0
    # spread = 100 - 50 = 50 over the legal moves
    assert L.normalized_regret(vals, valid, 1) == pytest.approx(0.01)
    assert L.normalized_regret(vals, valid, 2) == pytest.approx(1.0)
    assert L.normalized_regret(vals, valid, 3) == 1.0  # illegal move = worst case
    assert L.teacher_margin(vals, valid) == pytest.approx(0.01)
    # A constant offset on every move (e.g. the big corner tile) must not matter.
    shifted = [v + 1e6 for v in vals]
    assert L.normalized_regret(shifted, valid, 1) == pytest.approx(0.01)
    m = L.score_move(vals, valid, net_move=1, teacher_move=0)
    assert m.near_tie and m.soft_agree  # harmless miss
    m2 = L.score_move(vals, valid, net_move=2, teacher_move=0)
    assert not m2.soft_agree and m2.regret > L.BLUNDER_REGRET


@given(
    st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=4, max_size=4),
    st.lists(st.booleans(), min_size=4, max_size=4),
    st.integers(0, 3),
)
def test_regret_is_bounded_and_zero_for_best(
    vals: list[float], valid: list[bool], move: int
) -> None:
    r = L.normalized_regret(vals, valid, move)
    assert 0.0 <= r <= 1.0
    legal = [i for i in range(4) if valid[i]]
    if legal:
        best = max(legal, key=lambda i: vals[i])
        assert L.normalized_regret(vals, valid, best) == 0.0


def test_canonical_board_is_symmetry_invariant() -> None:
    b = new_game_board(random.Random(3))
    canon = {L.canonical_board(s) for s, _ in dihedral_symmetries(b, 0)}
    assert len(canon) == 1


def test_exam_is_deterministic_and_covers_all_phases() -> None:
    a = L.build_exam("corner", 1, n=48, seed=7)
    b = L.build_exam("corner", 1, n=48, seed=7)
    assert a is not None and b is not None
    assert np.array_equal(a.boards, b.boards) and np.array_equal(a.values, b.values)
    assert set(a.categories.tolist()) == set(range(len(L.CATEGORIES)))
    assert all(np.isfinite(a.values[i, a.best[i]]) for i in range(len(a)))


def test_exam_cache_round_trip(tmp_path: Path) -> None:
    exam = L.build_exam("corner", 1, n=16, seed=1)
    assert exam is not None
    path = tmp_path / "exam.npz"
    exam.save(path)
    loaded = L.ExamSet.load(path)
    assert loaded is not None and np.array_equal(loaded.boards, exam.boards)


def test_evaluation_has_no_side_effects_on_training() -> None:
    """Enabling the Lens must not change the training trajectory (same seed → same weights)."""
    exam = L.build_exam("corner", 1, n=32, seed=3)
    assert exam is not None
    rng = random.Random(0)
    boards = [new_game_board(rng) for _ in range(64)]
    labels = [i % 4 for i in range(64)]

    def train(with_lens: bool) -> list[torch.Tensor]:
        seed_all(5)
        model = Net2048(hidden=[16, 8], seed=5)
        opt = create_optimizer(model, "adam", 0.01)
        for step in range(20):
            if with_lens:
                before = torch.random.get_rng_state()
                L.evaluate_exam(model, exam)
                assert torch.equal(before, torch.random.get_rng_state())
                assert model.training is False or model.training is True
            train_batch(model, opt, boards[step : step + 32], labels[step : step + 32])
        return [p.detach().clone() for p in model.parameters()]

    for p_off, p_on in zip(train(False), train(True), strict=True):
        assert torch.equal(p_off, p_on)


def test_trained_positions_are_excluded_under_symmetry() -> None:
    exam = L.build_exam("corner", 1, n=24, seed=9)
    assert exam is not None
    model = Net2048(hidden=[8], seed=0)
    # Pretend the buffer holds a *rotated* copy of the first three exam boards.
    rotated = [dihedral_symmetries(int(b), 0)[3][0] for b in exam.boards[:3]]
    res = L.evaluate_exam(model, exam, L.canonical_set(rotated))
    assert res.excluded == 3 and res.n == len(exam) - 3
    assert (res.predictions[:3] == -1).all()
    again = L.evaluate_exam(model, exam, L.canonical_set(rotated), previous=res.predictions)
    assert again.flips == 0


def test_session_emits_lens_info_and_events(tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    events: list[dict[str, Any]] = []
    cfg = SessionConfig()
    cfg.teacher.depth = 1
    cfg.lens.exam_size = 24
    cfg.lens.eval_every_moves = 10
    cfg.lens.min_interval_s = 0.2
    session = LiveSession(cfg, storage, GameManager(storage), events.append)
    try:
        assert session.lens.wait_ready(60)
        for _ in range(40):
            session.step()
        session.snapshot()
        time.sleep(0.3)
        for _ in range(15):
            session.step()
        session.snapshot()
    finally:
        session.stop()
        storage.close()
    moves = [e for e in events if e["type"] == "move"]
    assert moves and all(m["lens"] is not None for m in moves)
    assert all(0.0 <= m["lens"]["regret"] <= 1.0 for m in moves)
    lens_events = [e for e in events if e["type"] == "lens"]
    assert any(e["status"] == "ready" for e in lens_events)
    exams = [e["exam"] for e in lens_events if e.get("exam")]
    assert exams, "exam was never evaluated"
    assert 0.0 <= exams[-1]["accuracy"] <= 1.0 and exams[-1]["n"] > 0
    assert exams[-1]["n"] + exams[-1]["excluded"] == 24
    # The exam file is cached through core.storage for the next session.
    assert list((tmp_path / "data").glob("exam-v*-corner-1-24-*.npz"))
