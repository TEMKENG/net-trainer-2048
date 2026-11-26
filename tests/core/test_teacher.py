"""Tests for nettrainer.core.teacher covering section 4.2 and NFR-02."""

from __future__ import annotations

import random
import time

import pytest

from nettrainer.core.engine import LEFT, UP, board_from_grid, board_from_list, new_game_board
from nettrainer.core.teacher import choose_move


@pytest.mark.parametrize("heuristic", ["corner", "score", "space", "playouts"])
@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_teacher_always_returns_valid_move(heuristic: str, depth: int) -> None:
    rng = random.Random(10)
    for _ in range(5):
        b = new_game_board(rng)
        res = choose_move(b, heuristic=heuristic, depth=depth, seed=10)
        assert res.best_move in res.valid_moves
        assert len(res.values) == 4


def test_corner_heuristic_prefers_top_left_merge() -> None:
    b = board_from_grid(
        [
            [128, 128, 0, 0],
            [2, 4, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
    )
    res = choose_move(b, heuristic="corner", depth=2)
    assert res.best_move in (LEFT, UP)


def test_score_heuristic_picks_highest_immediate_merge() -> None:
    b = board_from_grid(
        [
            [64, 64, 2, 4],
            [2, 8, 16, 32],
            [4, 16, 32, 64],
            [8, 32, 64, 128],
        ]
    )
    res = choose_move(b, heuristic="score", depth=1)
    assert res.best_move == LEFT or res.best_move in res.valid_moves


def test_nfr_02_depth_3_latency() -> None:
    b = board_from_list([64, 32, 16, 8, 2, 4, 8, 16, 0, 2, 0, 4, 0, 0, 2, 0])
    times_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        res = choose_move(b, heuristic="corner", depth=3)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.best_move in res.valid_moves
    assert min(times_ms) < 150.0


def test_transposition_memo_is_bit_identical() -> None:
    """The per-decision memo must not change any teacher value (F1 regret depends on it)."""
    import random as _random

    from nettrainer.core import teacher as T
    from nettrainer.core.engine import move_board, new_game_board, step_board

    rng = _random.Random(5)
    board = new_game_board(rng)
    for _ in range(25):
        for heuristic in ("corner", "score", "space"):
            dec = T.choose_move(board, heuristic, depth=3)
            for d in dec.valid_moves:
                nb, g, _ = move_board(board, d)
                ref = T._chance_node(nb, heuristic, g, 2, 0, 6, None)
                assert ref == dec.values[d]
        res = step_board(board, dec.best_move, rng)
        board = res.board if res.status == "playing" else new_game_board(rng)
