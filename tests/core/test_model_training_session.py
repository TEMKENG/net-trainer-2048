"""Tests for Net2048, decision path, ReplayBuffer, optimizers, and LiveSession."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest
import torch

from nettrainer.core.config import SessionConfig
from nettrainer.core.engine import LEFT, board_from_list, new_game_board
from nettrainer.core.games import GameManager
from nettrainer.core.model import Net2048, compute_decision_path
from nettrainer.core.session import LiveSession
from nettrainer.core.storage import Storage
from nettrainer.core.training import ReplayBuffer, create_optimizer, train_batch


def test_net2048_shapes_reproducibility_and_save_load(tmp_path: Path) -> None:
    m1 = Net2048(hidden=[32, 16], seed=42)
    m2 = Net2048(hidden=[32, 16], seed=42)
    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(p1, p2)

    b = board_from_list([2, 4, 8, 16] + [0] * 12)
    pred = m1.predict(b)
    assert len(pred.probs) == 4
    assert pred.valid[pred.net_move] is True
    assert pred.path_nodes[-1] == [pred.net_move]

    ckpt = tmp_path / "m.pt"
    m1.save_checkpoint(ckpt, extra_config={"tag": "test"})
    loaded, extra = Net2048.load_checkpoint(ckpt)
    assert loaded.hidden == [32, 16]
    assert extra["tag"] == "test"
    for p1, p2 in zip(m1.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_hand_computed_decision_path() -> None:
    """Verify FR-VIS-11 on a tiny hand-crafted 3 -> 2 -> 4 network."""
    activations = [
        [1.0, 1.0, 1.0],
        [3.1, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    weights = [
        # W_0: 2x3 (in=0 weight 2.0, in=1 weight 1.0 >= 35%, in=2 weight 0.1 < 35%)
        [[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]],
        # W_1: 4x2 (hidden 0 -> output LEFT=2 weight 3.0)
        [[0.0, 0.0], [0.0, 0.0], [3.0, 0.0], [0.0, 0.0]],
    ]
    nodes, edges = compute_decision_path(activations, weights, LEFT)
    assert nodes == [[0, 1], [0], [LEFT]]
    assert edges == [[0, 0, 0], [0, 1, 0], [1, 0, LEFT]]


@pytest.mark.parametrize("opt_name", ["sgd", "momentum", "adam", "adamw"])
def test_loss_decreases_for_every_optimizer(opt_name: str) -> None:
    rng = random.Random(1)
    boards = [new_game_board(rng) for _ in range(32)]
    labels = [i % 4 for i in range(32)]

    model = Net2048(hidden=[32, 16], seed=42)
    lr = 0.05 if opt_name in ("sgd", "momentum") else 0.01
    opt = create_optimizer(model, opt_name, lr)

    first_loss = train_batch(model, opt, boards, labels)
    last_loss = first_loss
    for _ in range(40):
        last_loss = train_batch(model, opt, boards, labels)
    assert last_loss < first_loss


def test_replay_buffer_dedup_and_symmetries() -> None:
    buf = ReplayBuffer(capacity=10, deduplicate=True, augment_symmetries=False)
    b = board_from_list([2, 4] + [0] * 14)
    assert buf.add(b, LEFT) == 1
    assert buf.add(b, LEFT) == 0
    assert len(buf) == 1

    buf_sym = ReplayBuffer(capacity=16, deduplicate=False, augment_symmetries=True)
    assert buf_sym.add(b, LEFT) == 8
    assert len(buf_sym) == 8


def test_live_session_heuristic_and_human(tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    events: list[dict[str, Any]] = []
    cfg = SessionConfig()
    cfg.teacher.depth = 1
    session = LiveSession(cfg, storage, GameManager(storage), events.append)
    try:
        for _ in range(5):
            session.step()
        # Synchronize with session thread before checking emitted events
        session.snapshot()
        move_evts = [e for e in events if e["type"] == "move"]
        assert len(move_evts) >= 5
        assert move_evts[-1]["stats"]["best_tile"]["session"] >= 2

        session.update({"teacher_kind": "human"})
        snap = session.get_snapshot()
        valid_dir = next(i for i, v in enumerate(snap["valid"]) if v)
        session.step(valid_dir)
        snap2 = session.snapshot()
        assert snap2["stats"]["moves"] >= 1
    finally:
        session.stop()
        storage.close()
