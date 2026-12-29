"""Heuristic teachers and expectimax look-ahead search for 2048.

Implements section 4.2 of the requirements. Imports only ``core.engine`` and stdlib.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from nettrainer.core.engine import (
    count_empty,
    empty_cells,
    move_board,
    valid_directions,
)

# Snake weights from top-left corner, each cell 1/4 of the previous (FR-TCH-05).
_SNAKE_INDICES: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    7,
    6,
    5,
    4,
    8,
    9,
    10,
    11,
    15,
    14,
    13,
    12,
)
_CELL_WEIGHTS: list[float] = [0.0] * 16
for _rank, _cell in enumerate(_SNAKE_INDICES):
    _CELL_WEIGHTS[_cell] = 0.25**_rank


def _build_row_tables() -> tuple[tuple[tuple[float, ...], ...], tuple[int, ...], tuple[int, ...]]:
    """Build the 65536-entry per-row lookup tables with NumPy (was ~0.7 s in pure Python).

    Terms are added in the same order as the former ``sum(...)`` so every float is
    bit-identical to the previous pure-Python tables.
    """
    rows = np.arange(65536, dtype=np.int64)
    nibs = [(rows >> (c * 4)) & 0xF for c in range(4)]
    tile_vals = [np.where(n == 0, 0.0, np.left_shift(1, n).astype(np.float64)) for n in nibs]
    corner: list[tuple[float, ...]] = []
    for r in range(4):
        acc = np.zeros(65536, dtype=np.float64)
        for c in range(4):
            acc = acc + tile_vals[c] * _CELL_WEIGHTS[r * 4 + c]
        corner.append(tuple(acc.tolist()))
    smooth = np.abs(nibs[0] - nibs[1]) + np.abs(nibs[1] - nibs[2]) + np.abs(nibs[2] - nibs[3])
    max_exp = np.maximum(np.maximum(nibs[0], nibs[1]), np.maximum(nibs[2], nibs[3]))
    return tuple(corner), tuple(smooth.tolist()), tuple(max_exp.tolist())


_ROW_CORNER_TABLES, _ROW_SMOOTH_H, _ROW_MAX_EXP = _build_row_tables()


@dataclass(slots=True)
class TeacherDecision:
    """Result of evaluating a board with a heuristic teacher (FR-TCH-09)."""

    best_move: int
    values: tuple[float, float, float, float]
    valid_moves: list[int]


def eval_corner(board: int) -> float:
    """Evaluate a board with *Hold the corner* (FR-TCH-05).

    Sum of ``tile_value * snake_weight`` plus ``0.6 * empty_cells``.

    Example:
        >>> eval_corner(0) > 0
        True
    """
    r0 = board & 0xFFFF
    r1 = (board >> 16) & 0xFFFF
    r2 = (board >> 32) & 0xFFFF
    r3 = (board >> 48) & 0xFFFF
    weighted = (
        _ROW_CORNER_TABLES[0][r0]
        + _ROW_CORNER_TABLES[1][r1]
        + _ROW_CORNER_TABLES[2][r2]
        + _ROW_CORNER_TABLES[3][r3]
    )
    return weighted + 0.6 * count_empty(board)


def eval_score(board: int, gained: int) -> float:
    """Evaluate a line of play with *Collect points* (FR-TCH-06).

    Sum of scores gained along the line plus ``0.5 * empty_cells``.
    """
    return float(gained) + 0.5 * count_empty(board)


def eval_space(board: int) -> float:
    """Evaluate a board with *Make room* (FR-TCH-07).

    ``3 * empty_cells - 0.45 * neighbour_exponent_diff_sum + max_exponent``.
    """
    r0 = board & 0xFFFF
    r1 = (board >> 16) & 0xFFFF
    r2 = (board >> 32) & 0xFFFF
    r3 = (board >> 48) & 0xFFFF

    h_diff = _ROW_SMOOTH_H[r0] + _ROW_SMOOTH_H[r1] + _ROW_SMOOTH_H[r2] + _ROW_SMOOTH_H[r3]

    # Vertical neighbour exponent differences
    v_diff = 0
    for c in range(4):
        s = c * 4
        e0 = (r0 >> s) & 0xF
        e1 = (r1 >> s) & 0xF
        e2 = (r2 >> s) & 0xF
        e3 = (r3 >> s) & 0xF
        v_diff += abs(e0 - e1) + abs(e1 - e2) + abs(e2 - e3)

    max_exp = max(_ROW_MAX_EXP[r0], _ROW_MAX_EXP[r1], _ROW_MAX_EXP[r2], _ROW_MAX_EXP[r3])
    return 3.0 * count_empty(board) - 0.45 * (h_diff + v_diff) + float(max_exp)


def _evaluate_leaf(board: int, heuristic: str, gained: int) -> float:
    """Dispatch a leaf-node evaluation to the named heuristic (``corner``, ``score``, ``space``)."""
    if heuristic == "corner":
        return eval_corner(board)
    if heuristic == "score":
        return eval_score(board, gained)
    if heuristic == "space":
        return eval_space(board)
    raise ValueError(f"Unknown heuristic: {heuristic!r}")


def _greedy_rollout(board: int, heuristic: str, gained: int, remaining: int) -> float:
    """Play ``remaining`` moves greedily by immediate evaluation (FR-TCH-04)."""
    cur_board = board
    cur_gain = gained
    for _ in range(remaining):
        best_val = -1e18
        best_next = -1
        best_g = 0
        for d in range(4):
            nb, g, valid = move_board(cur_board, d)
            if not valid:
                continue
            val = _evaluate_leaf(nb, heuristic, cur_gain + g)
            if val > best_val:
                best_val = val
                best_next = nb
                best_g = g
        if best_next < 0:
            break
        cur_board = best_next
        cur_gain += best_g
        # Deterministic lightweight tile placement for greedy continuation:
        # place a 2 in the first empty cell if any exists.
        empties = empty_cells(cur_board)
        if empties:
            cur_board |= 1 << (empties[0] * 4)
    return _evaluate_leaf(cur_board, heuristic, cur_gain)


def _chance_node(
    board: int,
    heuristic: str,
    gained: int,
    full_moves_left: int,
    greedy_moves: int,
    max_empty_samples: int,
    memo: dict[tuple[int, int, int], float] | None = None,
) -> float:
    """Expectimax chance node averaging over spawned 2 (90%) and 4 (10%) tiles."""
    empties = empty_cells(board)
    if not empties:
        return _evaluate_leaf(board, heuristic, gained)

    if len(empties) > max_empty_samples:
        step = len(empties) / max_empty_samples
        sampled = [empties[int(i * step)] for i in range(max_empty_samples)]
    else:
        sampled = empties

    total = 0.0
    for cell in sampled:
        shift = cell * 4
        b2 = board | (1 << shift)
        b4 = board | (2 << shift)
        v2 = _max_node(
            b2, heuristic, gained, full_moves_left, greedy_moves, max_empty_samples, memo
        )
        v4 = _max_node(
            b4, heuristic, gained, full_moves_left, greedy_moves, max_empty_samples, memo
        )
        total += 0.9 * v2 + 0.1 * v4
    return total / len(sampled)


def _max_node(
    board: int,
    heuristic: str,
    gained: int,
    full_moves_left: int,
    greedy_moves: int,
    max_empty_samples: int,
    memo: dict[tuple[int, int, int], float] | None = None,
) -> float:
    """Expectimax max node picking the best follow-up move.

    ``memo`` is a per-decision transposition table. The node value is a pure function
    of ``(board, full_moves_left)`` (plus ``gained`` for the score heuristic, the only
    one that reads it), so cached values are bit-identical to recomputed ones.
    """
    key = (board, full_moves_left, gained if heuristic == "score" else 0)
    if memo is not None:
        cached = memo.get(key)
        if cached is not None:
            return cached
    best = -1e18
    any_valid = False
    for d in range(4):
        nb, g, valid = move_board(board, d)
        if not valid:
            continue
        any_valid = True
        ng = gained + g
        if full_moves_left <= 1:
            if greedy_moves > 0:
                val = _greedy_rollout(nb, heuristic, ng, greedy_moves)
            elif memo is not None:
                leaf_key = (nb, 0, ng if heuristic == "score" else -1)
                leaf = memo.get(leaf_key)
                if leaf is None:
                    leaf = memo[leaf_key] = _evaluate_leaf(nb, heuristic, ng)
                val = leaf
            else:
                val = _evaluate_leaf(nb, heuristic, ng)
        else:
            val = _chance_node(
                nb,
                heuristic,
                ng,
                full_moves_left - 1,
                greedy_moves,
                max_empty_samples,
                memo,
            )
        if val > best:
            best = val
    if not any_valid:
        best = _evaluate_leaf(board, heuristic, gained) - 1000.0
    if memo is not None:
        memo[key] = best
    return best


def _eval_playouts(board: int, first_gain: int, depth: int, rng: random.Random) -> float:
    """Evaluate a post-move board with 14 random playouts of ``depth`` moves (FR-TCH-08)."""
    num_playouts = 14
    total = 0.0
    for _ in range(num_playouts):
        b = board
        gained = first_gain
        empties = empty_cells(b)
        if empties:
            cell = empties[rng.randrange(len(empties))]
            b |= (1 if rng.random() < 0.9 else 2) << (cell * 4)
        for _step in range(depth - 1):
            vdirs = valid_directions(b)
            if not vdirs:
                break
            d = vdirs[rng.randrange(len(vdirs))]
            b, g, _ = move_board(b, d)
            gained += g
            empties = empty_cells(b)
            if empties:
                cell = empties[rng.randrange(len(empties))]
                b |= (1 if rng.random() < 0.9 else 2) << (cell * 4)
        total += gained + 2.0 * count_empty(b)
    return total / num_playouts


def choose_move(
    board: int,
    heuristic: str = "corner",
    depth: int = 3,
    seed: int | None = None,
) -> TeacherDecision:
    """Choose the best move for ``board`` using the given heuristic and look-ahead depth.

    Args:
        board: 64-bit packed board integer.
        heuristic: One of ``"corner"``, ``"score"``, ``"space"``, or ``"playouts"``.
        depth: Look-ahead moves from 1 to 10 (FR-TCH-02).
        seed: Optional seed for ``"playouts"`` reproducibility.

    Returns:
        ``TeacherDecision`` with ``best_move``, 4-element ``values``, and ``valid_moves``.

    Example:
        >>> from nettrainer.core.engine import board_from_list
        >>> b = board_from_list([2, 2, 0, 0] + [0] * 12)
        >>> dec = choose_move(b, "corner", depth=1)
        >>> dec.best_move in dec.valid_moves
        True
    """
    if not (1 <= depth <= 10):
        raise ValueError(f"Look-ahead depth must be between 1 and 10, got {depth}")
    if heuristic not in {"corner", "score", "space", "playouts"}:
        raise ValueError(f"Unknown heuristic: {heuristic!r}")

    vdirs = valid_directions(board)
    if not vdirs:
        return TeacherDecision(
            best_move=-1,
            values=(float("-inf"), float("-inf"), float("-inf"), float("-inf")),
            valid_moves=[],
        )

    values: list[float] = [float("-inf")] * 4

    if heuristic == "playouts":
        rng = random.Random(seed if seed is not None else (board ^ (depth * 0x9E3779B9)))
        for d in vdirs:
            nb, g, _ = move_board(board, d)
            values[d] = _eval_playouts(nb, g, depth, rng)
    else:
        # FR-TCH-04: first 3 moves searched in full, up to 6 empty cells (3 when depth >= 4).
        full_depth = min(depth, 3)
        greedy_moves = max(0, depth - 3)
        max_empty_samples = 3 if depth >= 4 else 6
        memo: dict[tuple[int, int, int], float] = {}
        for d in vdirs:
            nb, g, _ = move_board(board, d)
            if full_depth == 1:
                if greedy_moves > 0:
                    values[d] = _greedy_rollout(nb, heuristic, g, greedy_moves)
                else:
                    values[d] = _evaluate_leaf(nb, heuristic, g)
            else:
                values[d] = _chance_node(
                    nb,
                    heuristic,
                    g,
                    full_depth - 1,
                    greedy_moves,
                    max_empty_samples,
                    memo,
                )

    best_move = vdirs[0]
    best_val = values[best_move]
    for d in vdirs[1:]:
        if values[d] > best_val:
            best_val = values[d]
            best_move = d

    return TeacherDecision(
        best_move=best_move,
        values=(values[0], values[1], values[2], values[3]),
        valid_moves=vdirs,
    )


TeacherResult = TeacherDecision
best_move = choose_move
