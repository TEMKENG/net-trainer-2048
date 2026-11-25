"""Fast 2048 game engine using 64-bit boards and precomputed row lookup tables.

Implements section 4.1 of the requirements with single-board and NumPy batch APIs.
Depends only on NumPy and the Python standard library (D-02).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

UP: int = 0
DOWN: int = 1
LEFT: int = 2
RIGHT: int = 3

DIRECTION_NAMES: tuple[str, str, str, str] = ("up", "down", "left", "right")
NAME_TO_DIRECTION: dict[str, int] = {
    "up": UP,
    "down": DOWN,
    "left": LEFT,
    "right": RIGHT,
}
VALID_WIN_TARGETS: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768)
MAX_TILE_EXP: int = 15  # 2^15 = 32768 (FR-ENG-07)


def _slide_merge_line(line: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], int]:
    """Slide and merge one 4-cell line of exponents toward index 0."""
    tiles = [e for e in line if e != 0]
    merged: list[int] = []
    gain = 0
    i = 0
    n = len(tiles)
    while i < n:
        if i + 1 < n and tiles[i] == tiles[i + 1]:
            new_exp = min(tiles[i] + 1, MAX_TILE_EXP)
            merged.append(new_exp)
            gain += 1 << new_exp
            i += 2
        else:
            merged.append(tiles[i])
            i += 1
    while len(merged) < 4:
        merged.append(0)
    return (merged[0], merged[1], merged[2], merged[3]), gain


def _build_tables() -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Precompute all 65,536 possible 4-cell rows for O(1) moves and evaluations."""
    row_left = [0] * 65536
    row_right = [0] * 65536
    gain_left = [0] * 65536
    gain_right = [0] * 65536
    row_empty = [0] * 65536
    row_max_exp = [0] * 65536

    for row in range(65536):
        c0 = row & 0xF
        c1 = (row >> 4) & 0xF
        c2 = (row >> 8) & 0xF
        c3 = (row >> 12) & 0xF

        empty = (c0 == 0) + (c1 == 0) + (c2 == 0) + (c3 == 0)
        row_empty[row] = empty
        row_max_exp[row] = max(c0, c1, c2, c3)

        (l0, l1, l2, l3), gl = _slide_merge_line((c0, c1, c2, c3))
        row_left[row] = l0 | (l1 << 4) | (l2 << 8) | (l3 << 12)
        gain_left[row] = gl

        (r3, r2, r1, r0), gr = _slide_merge_line((c3, c2, c1, c0))
        row_right[row] = r0 | (r1 << 4) | (r2 << 8) | (r3 << 12)
        gain_right[row] = gr

    return (
        tuple(row_left),
        tuple(row_right),
        tuple(gain_left),
        tuple(gain_right),
        tuple(row_empty),
        tuple(row_max_exp),
        np.array(row_left, dtype=np.uint16),
        np.array(row_right, dtype=np.uint16),
        np.array(gain_left, dtype=np.uint32),
        np.array(gain_right, dtype=np.uint32),
    )


(
    ROW_LEFT,
    ROW_RIGHT,
    GAIN_LEFT,
    GAIN_RIGHT,
    ROW_EMPTY,
    ROW_MAX_EXP,
    ROW_LEFT_NP,
    ROW_RIGHT_NP,
    GAIN_LEFT_NP,
    GAIN_RIGHT_NP,
) = _build_tables()


def transpose_board(board: int) -> int:
    """Transpose a 64-bit 4x4 nibble board (swap rows and columns).

    Example:
        >>> b = board_from_list([2, 4, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        >>> board_to_list(transpose_board(b))[:6]
        [2, 8, 0, 0, 4, 0]
    """
    a1 = board & 0xF0F00F0FF0F00F0F
    a2 = board & 0x0000F0F00000F0F0
    a3 = board & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)


def _transpose_batch(boards: np.ndarray) -> np.ndarray:
    """Vectorized 4x4 nibble transpose for a uint64 NumPy array of boards."""
    a1 = boards & np.uint64(0xF0F00F0FF0F00F0F)
    a2 = boards & np.uint64(0x0000F0F00000F0F0)
    a3 = boards & np.uint64(0x0F0F00000F0F0000)
    a = a1 | (a2 << np.uint64(12)) | (a3 >> np.uint64(12))
    b1 = a & np.uint64(0xFF00FF0000FF00FF)
    b2 = a & np.uint64(0x00FF00FF00000000)
    b3 = a & np.uint64(0x00000000FF00FF00)
    res: np.ndarray = b1 | (b2 >> np.uint64(24)) | (b3 << np.uint64(24))
    return res


def value_to_exp(value: int) -> int:
    """Convert a tile value (0, 2, 4, ..., 32768) to its 4-bit exponent (0..15).

    Example:
        >>> value_to_exp(2048)
        11
    """
    if value == 0:
        return 0
    if value < 2 or (value & (value - 1)) != 0:
        raise ValueError(f"Tile value must be 0 or a power of two >= 2, got {value}")
    exp = value.bit_length() - 1
    if exp > MAX_TILE_EXP:
        raise ValueError(f"Tile value cannot exceed 32768, got {value}")
    return exp


def exp_to_value(exp: int) -> int:
    """Convert a 4-bit exponent (0..15) to its tile value (0, 2, 4, ..., 32768).

    Example:
        >>> exp_to_value(11)
        2048
    """
    return 0 if exp == 0 else (1 << exp)


def board_from_list(cells: Sequence[int]) -> int:
    """Pack a flat 16-element list of tile values into a 64-bit board integer.

    Example:
        >>> b = board_from_list([2, 0, 0, 0] + [0] * 12)
        >>> board_to_list(b)[0]
        2
    """
    if len(cells) != 16:
        raise ValueError(f"Expected 16 cells, got {len(cells)}")
    board = 0
    for idx, val in enumerate(cells):
        exp = value_to_exp(int(val))
        if exp:
            board |= exp << (idx * 4)
    return board


def board_from_grid(grid: Sequence[Sequence[int]]) -> int:
    """Pack a 4x4 grid of tile values into a 64-bit board integer.

    Example:
        >>> b = board_from_grid([[2, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        >>> board_to_list(b)[:2]
        [2, 4]
    """
    flat: list[int] = []
    for row in grid:
        flat.extend(row)
    return board_from_list(flat)


def board_to_list(board: int) -> list[int]:
    """Unpack a 64-bit board integer into a flat 16-element list of tile values.

    Example:
        >>> len(board_to_list(0))
        16
    """
    out = [0] * 16
    b = board
    for idx in range(16):
        exp = b & 0xF
        if exp:
            out[idx] = 1 << exp
        b >>= 4
    return out


def board_to_exponents(board: int) -> list[int]:
    """Unpack a 64-bit board integer into a flat 16-element list of exponents (0..15)."""
    out = [0] * 16
    b = board
    for idx in range(16):
        out[idx] = b & 0xF
        b >>= 4
    return out


def board_to_grid(board: int) -> list[list[int]]:
    """Unpack a 64-bit board integer into a 4x4 list of tile values.

    Example:
        >>> len(board_to_grid(0))
        4
    """
    flat = board_to_list(board)
    return [flat[r * 4 : (r + 1) * 4] for r in range(4)]


def board_to_text(board: int) -> str:
    """Format a board as 4 aligned lines using '.' for empty cells (9.9.3).

    Example:
        >>> '.' in board_to_text(0)
        True
    """
    grid = board_to_grid(board)
    lines: list[str] = []
    for row in grid:
        cells = [f"{v:4d}" if v else "   ." for v in row]
        lines.append(" ".join(cells))
    return "\n".join(lines)


def move_board(board: int, direction: int) -> tuple[int, int, bool]:
    """Apply a move on a single 64-bit board without spawning a new tile.

    Returns ``(new_board, gain, valid)``. If invalid, ``new_board == board`` and ``gain == 0``.

    Example:
        >>> b = board_from_list([2, 2, 0, 0] + [0] * 12)
        >>> nb, gain, valid = move_board(b, LEFT)
        >>> (board_to_list(nb)[:4], gain, valid)
        ([4, 0, 0, 0], 4, True)
    """
    if direction == LEFT:
        r0 = board & 0xFFFF
        r1 = (board >> 16) & 0xFFFF
        r2 = (board >> 32) & 0xFFFF
        r3 = (board >> 48) & 0xFFFF
        new_board = (
            ROW_LEFT[r0] | (ROW_LEFT[r1] << 16) | (ROW_LEFT[r2] << 32) | (ROW_LEFT[r3] << 48)
        )
        if new_board == board:
            return board, 0, False
        gain = GAIN_LEFT[r0] + GAIN_LEFT[r1] + GAIN_LEFT[r2] + GAIN_LEFT[r3]
        return new_board, gain, True

    if direction == RIGHT:
        r0 = board & 0xFFFF
        r1 = (board >> 16) & 0xFFFF
        r2 = (board >> 32) & 0xFFFF
        r3 = (board >> 48) & 0xFFFF
        new_board = (
            ROW_RIGHT[r0] | (ROW_RIGHT[r1] << 16) | (ROW_RIGHT[r2] << 32) | (ROW_RIGHT[r3] << 48)
        )
        if new_board == board:
            return board, 0, False
        gain = GAIN_RIGHT[r0] + GAIN_RIGHT[r1] + GAIN_RIGHT[r2] + GAIN_RIGHT[r3]
        return new_board, gain, True

    if direction == UP:
        t = transpose_board(board)
        r0 = t & 0xFFFF
        r1 = (t >> 16) & 0xFFFF
        r2 = (t >> 32) & 0xFFFF
        r3 = (t >> 48) & 0xFFFF
        nt = ROW_LEFT[r0] | (ROW_LEFT[r1] << 16) | (ROW_LEFT[r2] << 32) | (ROW_LEFT[r3] << 48)
        if nt == t:
            return board, 0, False
        gain = GAIN_LEFT[r0] + GAIN_LEFT[r1] + GAIN_LEFT[r2] + GAIN_LEFT[r3]
        return transpose_board(nt), gain, True

    if direction == DOWN:
        t = transpose_board(board)
        r0 = t & 0xFFFF
        r1 = (t >> 16) & 0xFFFF
        r2 = (t >> 32) & 0xFFFF
        r3 = (t >> 48) & 0xFFFF
        nt = ROW_RIGHT[r0] | (ROW_RIGHT[r1] << 16) | (ROW_RIGHT[r2] << 32) | (ROW_RIGHT[r3] << 48)
        if nt == t:
            return board, 0, False
        gain = GAIN_RIGHT[r0] + GAIN_RIGHT[r1] + GAIN_RIGHT[r2] + GAIN_RIGHT[r3]
        return transpose_board(nt), gain, True

    raise ValueError(f"Invalid direction: {direction}")


def move_batch(boards: np.ndarray, direction: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a move to a 1D uint64 NumPy array of packed boards.

    Returns ``(new_boards, gains, valid_mask)``.

    Example:
        >>> arr = np.array([board_from_list([2, 2, 0, 0] + [0] * 12)], dtype=np.uint64)
        >>> nb, gains, valid = move_batch(arr, LEFT)
        >>> (int(gains[0]), bool(valid[0]))
        (4, True)
    """
    arr = np.asarray(boards, dtype=np.uint64)
    if direction == LEFT or direction == RIGHT:
        row_tbl = ROW_LEFT_NP if direction == LEFT else ROW_RIGHT_NP
        gain_tbl = GAIN_LEFT_NP if direction == LEFT else GAIN_RIGHT_NP
        r0 = (arr & np.uint64(0xFFFF)).astype(np.uint16)
        r1 = ((arr >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16)
        r2 = ((arr >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint16)
        r3 = ((arr >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.uint16)
        new_boards = (
            row_tbl[r0].astype(np.uint64)
            | (row_tbl[r1].astype(np.uint64) << np.uint64(16))
            | (row_tbl[r2].astype(np.uint64) << np.uint64(32))
            | (row_tbl[r3].astype(np.uint64) << np.uint64(48))
        )
        valid = new_boards != arr
        gains = gain_tbl[r0] + gain_tbl[r1] + gain_tbl[r2] + gain_tbl[r3]
        return new_boards, gains, valid

    if direction == UP or direction == DOWN:
        row_tbl = ROW_LEFT_NP if direction == UP else ROW_RIGHT_NP
        gain_tbl = GAIN_LEFT_NP if direction == UP else GAIN_RIGHT_NP
        t = _transpose_batch(arr)
        r0 = (t & np.uint64(0xFFFF)).astype(np.uint16)
        r1 = ((t >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16)
        r2 = ((t >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint16)
        r3 = ((t >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.uint16)
        nt = (
            row_tbl[r0].astype(np.uint64)
            | (row_tbl[r1].astype(np.uint64) << np.uint64(16))
            | (row_tbl[r2].astype(np.uint64) << np.uint64(32))
            | (row_tbl[r3].astype(np.uint64) << np.uint64(48))
        )
        valid = nt != t
        gains = gain_tbl[r0] + gain_tbl[r1] + gain_tbl[r2] + gain_tbl[r3]
        return _transpose_batch(nt), gains, valid

    raise ValueError(f"Invalid direction: {direction}")


def count_empty(board: int) -> int:
    """Count empty cells on a 64-bit board in O(1)."""
    return (
        ROW_EMPTY[board & 0xFFFF]
        + ROW_EMPTY[(board >> 16) & 0xFFFF]
        + ROW_EMPTY[(board >> 32) & 0xFFFF]
        + ROW_EMPTY[(board >> 48) & 0xFFFF]
    )


def empty_cells(board: int) -> list[int]:
    """Return the flat cell indices (0..15) of all empty cells in ascending order."""
    out: list[int] = []
    b = board
    for idx in range(16):
        if (b & 0xF) == 0:
            out.append(idx)
        b >>= 4
    return out


def best_tile(board: int) -> int:
    """Return the largest tile value on the board (0 if empty)."""
    m = max(
        ROW_MAX_EXP[board & 0xFFFF],
        ROW_MAX_EXP[(board >> 16) & 0xFFFF],
        ROW_MAX_EXP[(board >> 32) & 0xFFFF],
        ROW_MAX_EXP[(board >> 48) & 0xFFFF],
    )
    return 0 if m == 0 else (1 << m)


def tile_sum(board: int) -> int:
    """Return the sum of all tile values on the board."""
    total = 0
    b = board
    for _ in range(16):
        exp = b & 0xF
        if exp:
            total += 1 << exp
        b >>= 4
    return total


def valid_moves_mask(board: int) -> tuple[bool, bool, bool, bool]:
    """Return ``(up, down, left, right)`` booleans indicating valid moves."""
    r0 = board & 0xFFFF
    r1 = (board >> 16) & 0xFFFF
    r2 = (board >> 32) & 0xFFFF
    r3 = (board >> 48) & 0xFFFF
    can_left = ROW_LEFT[r0] != r0 or ROW_LEFT[r1] != r1 or ROW_LEFT[r2] != r2 or ROW_LEFT[r3] != r3
    can_right = (
        ROW_RIGHT[r0] != r0 or ROW_RIGHT[r1] != r1 or ROW_RIGHT[r2] != r2 or ROW_RIGHT[r3] != r3
    )
    t = transpose_board(board)
    c0 = t & 0xFFFF
    c1 = (t >> 16) & 0xFFFF
    c2 = (t >> 32) & 0xFFFF
    c3 = (t >> 48) & 0xFFFF
    can_up = ROW_LEFT[c0] != c0 or ROW_LEFT[c1] != c1 or ROW_LEFT[c2] != c2 or ROW_LEFT[c3] != c3
    can_down = (
        ROW_RIGHT[c0] != c0 or ROW_RIGHT[c1] != c1 or ROW_RIGHT[c2] != c2 or ROW_RIGHT[c3] != c3
    )
    return (can_up, can_down, can_left, can_right)


def valid_directions(board: int) -> list[int]:
    """Return a list of valid direction indices (0..3)."""
    mask = valid_moves_mask(board)
    return [d for d in range(4) if mask[d]]


def has_valid_move(board: int) -> bool:
    """Return True if at least one direction is valid."""
    if count_empty(board) > 0:
        return True
    mask = valid_moves_mask(board)
    return mask[0] or mask[1] or mask[2] or mask[3]


def spawn_tile(board: int, rng: random.Random) -> tuple[int, int, int]:
    """Spawn a new tile on a uniform empty cell (2 with p=0.9, 4 with p=0.1).

    Draws the cell first and the value second (4.1.5, FR-ENG-09).
    Returns ``(new_board, cell_index, tile_value)``.
    """
    empties = empty_cells(board)
    if not empties:
        raise ValueError("Cannot spawn tile on a full board")
    cell = empties[rng.randrange(len(empties))]
    exp = 1 if rng.random() < 0.9 else 2
    new_board = board | (exp << (cell * 4))
    return new_board, cell, (1 << exp)


def new_game_board(rng: random.Random) -> int:
    """Create a starting board with two spawned tiles (4.1.2)."""
    board = 0
    board, _, _ = spawn_tile(board, rng)
    board, _, _ = spawn_tile(board, rng)
    return board


@dataclass(slots=True)
class StepResult:
    """Outcome of attempting one move on a board."""

    board: int
    gain: int
    valid: bool
    spawn_cell: int | None
    spawn_value: int | None
    status: str  # "playing" | "won" | "lost"
    best_tile: int


def step_board(
    board: int,
    direction: int,
    rng: random.Random,
    win_target: int = 32768,
) -> StepResult:
    """Execute one complete turn according to section 4.1.6.

    1. Apply move. If invalid, return unchanged board and status ``"playing"``.
    2. If ``best_tile >= win_target``, return ``status="won"`` with no spawned tile.
    3. Spawn a new tile.
    4. If no valid move remains, return ``status="lost"``; else ``"playing"``.
    """
    moved_board, gain, valid = move_board(board, direction)
    if not valid:
        return StepResult(
            board=board,
            gain=0,
            valid=False,
            spawn_cell=None,
            spawn_value=None,
            status="playing",
            best_tile=best_tile(board),
        )

    bt = best_tile(moved_board)
    if bt >= win_target:
        return StepResult(
            board=moved_board,
            gain=gain,
            valid=True,
            spawn_cell=None,
            spawn_value=None,
            status="won",
            best_tile=bt,
        )

    after_spawn, cell, value = spawn_tile(moved_board, rng)
    bt_after = max(bt, value)
    status = "playing" if has_valid_move(after_spawn) else "lost"
    return StepResult(
        board=after_spawn,
        gain=gain,
        valid=True,
        spawn_cell=cell,
        spawn_value=value,
        status=status,
        best_tile=bt_after,
    )


def _rotate_90_cw(board: int) -> int:
    """Rotate a 64-bit board 90 degrees clockwise."""
    out = 0
    for r in range(4):
        for c in range(4):
            exp = (board >> ((r * 4 + c) * 4)) & 0xF
            if exp:
                nr, nc = c, 3 - r
                out |= exp << ((nr * 4 + nc) * 4)
    return out


def _flip_horizontal(board: int) -> int:
    """Flip a 64-bit board left-to-right."""
    out = 0
    for r in range(4):
        for c in range(4):
            exp = (board >> ((r * 4 + c) * 4)) & 0xF
            if exp:
                nc = 3 - c
                out |= exp << ((r * 4 + nc) * 4)
    return out


_ROTATE_DIR_CW = (RIGHT, LEFT, UP, DOWN)
_FLIP_DIR_H = (UP, DOWN, RIGHT, LEFT)


def dihedral_symmetries(board: int, direction: int) -> list[tuple[int, int]]:
    """Return all 8 rotations and reflections of ``(board, direction)`` (FR-LIV-07).

    Example:
        >>> len(dihedral_symmetries(0, LEFT))
        8
    """
    results: list[tuple[int, int]] = []
    b, d = board, direction
    for _ in range(4):
        results.append((b, d))
        results.append((_flip_horizontal(b), _FLIP_DIR_H[d]))
        b = _rotate_90_cw(b)
        d = _ROTATE_DIR_CW[d]
    return results
