"""Regression tests for ML-pipeline correctness fixes (split leakage, masking, buffer)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from nettrainer.core.config import SessionConfig
from nettrainer.core.engine import LEFT, board_from_list
from nettrainer.core.experiments import legal_move_mask, split_by_game
from nettrainer.core.games import GameManager
from nettrainer.core.model import Net2048
from nettrainer.core.session import LiveSession
from nettrainer.core.storage import Storage
from nettrainer.core.training import ReplayBuffer, evaluate_tensors


def test_split_by_game_never_shares_a_game() -> None:
    games = np.repeat(np.arange(40), 25)  # 40 games x 25 positions
    tr, va = split_by_game(games, seed=7)
    assert set(games[tr]).isdisjoint(set(games[va]))
    assert len(tr) + len(va) == len(games)
    assert 0.7 <= len(tr) / len(games) <= 0.9
    tr2, va2 = split_by_game(games, seed=7)
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)


def test_split_by_game_single_game_still_has_validation() -> None:
    tr, va = split_by_game(np.zeros(10, dtype=np.int64), seed=1)
    assert len(va) >= 1 and len(tr) >= 1


def test_legal_mask_and_masked_accuracy() -> None:
    # Only LEFT/RIGHT impossible? Board "2 . . ." top-left: LEFT and UP are illegal.
    board = [2] + [0] * 15
    x = np.array([[0.0 if v == 0 else np.log2(v) / 15.0 for v in board]], dtype=np.float32)
    mask = legal_move_mask(x)
    assert mask.shape == (1, 4)
    assert not mask[0, 0] and not mask[0, LEFT]  # UP and LEFT are illegal
    assert mask[0, 1] and mask[0, 3]

    model = Net2048(hidden=[8], seed=0)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.linears[-1].bias.copy_(torch.tensor([5.0, 0.0, 4.0, 1.0]))  # argmax = UP (illegal)
    xt = torch.tensor(x)
    yt = torch.tensor([3])  # teacher: RIGHT
    raw_acc, _ = evaluate_tensors(model, xt, yt)
    legal_acc, _ = evaluate_tensors(model, xt, yt, legal_mask=torch.tensor(mask))
    assert raw_acc == 0.0
    assert legal_acc == 1.0  # best *legal* move is RIGHT


def test_buffer_waits_for_full_batch() -> None:
    buf = ReplayBuffer(capacity=100)
    buf.add(board_from_list([2, 4] + [0] * 14), LEFT)
    assert buf.sample(32) == ([], [])
    for i in range(40):
        buf.add(board_from_list([2 ** (1 + i % 11), 2] + [0] * 13 + [i % 3 * 2]), LEFT)
    boards, _labels = buf.sample(32)
    assert len(boards) == 32 and len(set(boards)) == 32  # without replacement


def test_buffer_eviction_keeps_duplicate_bookkeeping() -> None:
    b = board_from_list([2, 4] + [0] * 14)
    other = board_from_list([8, 4] + [0] * 14)
    buf = ReplayBuffer(capacity=2, deduplicate=False)
    buf.add(b, LEFT)
    buf.add(b, LEFT)
    buf.deduplicate = True
    buf.deduplicate = False
    buf.add(other, LEFT)  # evicts one copy of b; the other copy is still stored
    buf.deduplicate = True
    assert buf.add(b, LEFT) == 0  # still known -> rejected as duplicate


def test_ui_teacher_kind_key_changes_teacher_and_resets_agreement(tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    events: list[dict[str, Any]] = []
    cfg = SessionConfig()
    cfg.teacher.depth = 1
    session = LiveSession(cfg, storage, GameManager(storage), events.append)
    try:
        for _ in range(3):
            session.step()
        session.snapshot()
        session.update({"teacher_kind": "space"})
        snap = session.snapshot()
        assert snap["config"]["teacher"]["kind"] == "space"
        assert snap["stats"]["agreement"] == 0.0
    finally:
        session.stop()
        storage.close()
