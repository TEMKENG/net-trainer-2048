"""Teacher speed with the per-decision transposition memo, and value identity check.

Compares ``choose_move`` (memoised) against the plain recursive search (``memo=None``)
on positions from seeded games. Run: ``uv run python benchmarks/bench_teacher.py``
"""

from __future__ import annotations

import random
import statistics
import time

from nettrainer.core import teacher as T
from nettrainer.core.engine import move_board, new_game_board, step_board


def positions(n: int = 80, seed: int = 3) -> list[int]:
    rng = random.Random(seed)
    out: list[int] = []
    board = new_game_board(rng)
    while len(out) < n:
        dec = T.choose_move(board, "corner", 2)
        if dec.best_move < 0:
            board = new_game_board(rng)
            continue
        out.append(board)
        res = step_board(board, dec.best_move, rng)
        board = res.board if res.status == "playing" else new_game_board(rng)
    return out


def plain_values(board: int, heuristic: str) -> list[float]:
    """Depth-3 values without memo (the pre-optimisation search)."""
    vals = [float("-inf")] * 4
    for d in range(4):
        nb, g, ok = move_board(board, d)
        if ok:
            vals[d] = T._chance_node(nb, heuristic, g, 2, 0, 6, None)
    return vals


def main() -> None:
    boards = positions()
    for heuristic in ("corner", "score", "space"):
        t_plain, t_memo, same = [], [], 0
        for b in boards:
            t0 = time.perf_counter()
            ref = plain_values(b, heuristic)
            t_plain.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            dec = T.choose_move(b, heuristic, 3)
            t_memo.append(time.perf_counter() - t0)
            same += all(ref[d] == dec.values[d] for d in dec.valid_moves)
        print(
            f"{heuristic:6s} d3: plain {statistics.mean(t_plain) * 1e3:6.1f} ms | "
            f"memo {statistics.mean(t_memo) * 1e3:6.1f} ms | identical {same}/{len(boards)}"
        )


if __name__ == "__main__":
    main()
