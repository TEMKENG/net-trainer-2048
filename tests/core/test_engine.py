"""Tests for nettrainer.core.engine covering section 4.1, properties, replay, and NFR-01."""

from __future__ import annotations

import random
import time

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nettrainer.core.engine import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    VALID_WIN_TARGETS,
    board_from_grid,
    board_from_list,
    board_to_grid,
    board_to_list,
    count_empty,
    dihedral_symmetries,
    move_batch,
    move_board,
    new_game_board,
    step_board,
    tile_sum,
)
from nettrainer.core.games import replay_game


@pytest.mark.parametrize(
    ("before", "after", "expected_gain", "expected_valid"),
    [
        ([2, 2, 0, 0], [4, 0, 0, 0], 4, True),
        ([2, 2, 2, 0], [4, 2, 0, 0], 4, True),
        ([2, 2, 2, 2], [4, 4, 0, 0], 8, True),
        ([4, 4, 8, 0], [8, 8, 0, 0], 8, True),
        ([2, 0, 2, 4], [4, 4, 0, 0], 4, True),
        ([0, 0, 0, 2], [2, 0, 0, 0], 0, True),
        ([2, 4, 8, 16], [2, 4, 8, 16], 0, False),
    ],
)
def test_section_4_1_3_line_examples_left(
    before: list[int],
    after: list[int],
    expected_gain: int,
    expected_valid: bool,
) -> None:
    b = board_from_list(before + [0] * 12)
    nb, gain, valid = move_board(b, LEFT)
    assert board_to_list(nb)[:4] == after
    assert gain == expected_gain
    assert valid is expected_valid


def test_section_4_1_3_right_example() -> None:
    b = board_from_list([2, 2, 2, 0] + [0] * 12)
    nb, gain, valid = move_board(b, RIGHT)
    assert board_to_list(nb)[:4] == [0, 0, 2, 4]
    assert gain == 4
    assert valid is True


def test_section_4_1_3_whole_board_up() -> None:
    before = [
        [2, 0, 2, 4],
        [2, 4, 0, 0],
        [0, 0, 2, 0],
        [4, 0, 2, 0],
    ]
    expected = [
        [4, 4, 4, 4],
        [4, 0, 2, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    nb, gain, valid = move_board(board_from_grid(before), UP)
    assert board_to_grid(nb) == expected
    assert gain == 8
    assert valid is True


@pytest.mark.parametrize("target", VALID_WIN_TARGETS)
def test_game_wins_at_target_without_spawning(target: int) -> None:
    half = target // 2
    b = board_from_list([half, half] + [0] * 14)
    rng = random.Random(123)
    res = step_board(b, LEFT, rng, win_target=target)
    assert res.valid is True
    assert res.status == "won"
    assert res.best_tile == target
    assert res.spawn_cell is None
    assert res.spawn_value is None
    assert count_empty(res.board) == 15


def test_invalid_move_changes_nothing() -> None:
    b = board_from_list([2, 4, 8, 16] + [0] * 12)
    rng = random.Random(7)
    res = step_board(b, LEFT, rng)
    assert res.valid is False
    assert res.board == b
    assert res.gain == 0
    assert res.spawn_cell is None


def test_batch_api_matches_single_board() -> None:
    rng = random.Random(99)
    boards = []
    for _ in range(500):
        cells = [0 if rng.random() < 0.3 else (1 << rng.randint(1, 10)) for _ in range(16)]
        boards.append(board_from_list(cells))
    arr = np.array(boards, dtype=np.uint64)

    for direction in (UP, DOWN, LEFT, RIGHT):
        nb_arr, gains_arr, valid_arr = move_batch(arr, direction)
        for i, b in enumerate(boards):
            nb, g, v = move_board(b, direction)
            assert int(nb_arr[i]) == nb
            assert int(gains_arr[i]) == g
            assert bool(valid_arr[i]) is v


@given(
    exps=st.lists(st.integers(min_value=0, max_value=14), min_size=16, max_size=16),
    direction=st.integers(min_value=0, max_value=3),
)
@settings(max_examples=200)
def test_properties_sum_conservation_and_empty_cell(exps: list[int], direction: int) -> None:
    cells = [0 if e == 0 else (1 << e) for e in exps]
    b = board_from_list(cells)
    nb, _gain, valid = move_board(b, direction)
    # Sum of tile values never changes on a move (FR-TCH-10, section 16)
    assert tile_sum(nb) == tile_sum(b)
    if valid:
        assert count_empty(nb) >= 1


def test_dihedral_symmetries_and_replay() -> None:
    rng = random.Random(42)
    board = new_game_board(rng)
    assert len(dihedral_symmetries(board, LEFT)) == 8

    # Play 20 valid moves and verify exact deterministic replay (FR-ENG-13)
    moves_log = []
    score = 0
    for n in range(1, 25):
        for d in (LEFT, UP, RIGHT, DOWN):
            res = step_board(board, d, rng)
            if res.valid:
                moves_log.append(
                    {
                        "n": n,
                        "direction": d,
                        "spawn_cell": res.spawn_cell,
                        "spawn_value": res.spawn_value,
                    }
                )
                board = res.board
                score += res.gain
                break
        if res.status != "playing":
            break

    rep_board, rep_score, _ = replay_game(42, moves_log)
    assert rep_board == board
    assert rep_score == score


def test_nfr_01_throughput() -> None:
    b = board_from_list([2, 2, 4, 8, 16, 32, 64, 128, 0, 2, 4, 0, 8, 8, 16, 0])
    t0 = time.perf_counter()
    iters = 50_000
    for _ in range(iters):
        move_board(b, LEFT)
    dt = time.perf_counter() - t0
    single_mps = iters / max(dt, 1e-9)
    assert single_mps > 100_000  # Conservative CI threshold; target 500k on reference laptop

    arr = np.full(100_000, b, dtype=np.uint64)
    t1 = time.perf_counter()
    move_batch(arr, LEFT)
    dt_b = time.perf_counter() - t1
    batch_mps = len(arr) / max(dt_b, 1e-9)
    assert batch_mps > 2_000_000
