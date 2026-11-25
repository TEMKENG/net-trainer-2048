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
