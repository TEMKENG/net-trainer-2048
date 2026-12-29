"""Exam generation, caching, and lazy-PyTorch evaluation for Learning Lens."""

from __future__ import annotations

import math
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from nettrainer.core.engine import new_game_board, step_board, valid_moves_mask
from nettrainer.core.lens.regret import (
    BLUNDER_REGRET,
    CATEGORIES,
    NEAR_TIE_MARGIN,
    board_category,
    canonical_board,
    normalized_regret,
)
from nettrainer.core.teacher import choose_move

if TYPE_CHECKING:
    from nettrainer.core.model import Net2048

EXAM_VERSION = 2  # bump when exam *positions or labels* change
MAX_GENERATION_STEPS = 60_000


@dataclass
class ExamSet:
    """Fixed labelled positions; ``values`` are the reference teacher's move values."""

    teacher: str
    depth: int
    seed: int
    boards: np.ndarray  # uint64 (N,)
    values: np.ndarray  # float64 (N, 4), -inf for illegal moves
    best: np.ndarray  # int64 (N,)
    categories: np.ndarray  # int64 (N,) index into CATEGORIES
    canonical: np.ndarray  # uint64 (N,)

    def __len__(self) -> int:
        """Number of labelled positions in this exam set."""
        return len(self.boards)

    def save(self, path: Path) -> None:
        """Persist the exam arrays and version metadata as a compressed ``.npz`` file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            boards=self.boards,
            values=self.values,
            best=self.best,
            categories=self.categories,
            canonical=self.canonical,
            meta=np.array([EXAM_VERSION, self.depth, self.seed], dtype=np.int64),
            teacher=np.array(self.teacher),
        )

    @classmethod
    def load(cls, path: Path) -> ExamSet | None:
        """Load a cached exam if its format matches ``EXAM_VERSION``, else return None."""
        try:
            z = np.load(path)
            version, depth, seed = (int(v) for v in z["meta"])
            if version != EXAM_VERSION:
                return None
            return cls(
                teacher=str(z["teacher"]),
                depth=depth,
                seed=seed,
                boards=z["boards"].astype(np.uint64),
                values=z["values"].astype(np.float64),
                best=z["best"].astype(np.int64),
                categories=z["categories"].astype(np.int64),
                canonical=z["canonical"].astype(np.uint64),
            )
        except (OSError, KeyError, ValueError):
            return None


def generate_exam_positions(n: int, seed: int, win_target: int = 32768) -> list[int]:
    """Collect ``n`` diverse positions from separate seeded games (stratified by phase)."""
    rng = random.Random(seed * 7919 + 17)
    per_cat: dict[str, list[int]] = {c: [] for c in CATEGORIES}
    quota = max(1, n // len(CATEGORIES))
    seen: set[int] = set()
    board = new_game_board(rng)
    steps = 0
    while sum(min(len(v), quota) for v in per_cat.values()) < quota * len(CATEGORIES):
        steps += 1
        if steps > MAX_GENERATION_STEPS:
            break
        canon = canonical_board(board)
        cat = board_category(board)
        if canon not in seen and len(per_cat[cat]) < quota * 2 and rng.random() < 0.35:
            seen.add(canon)
            per_cat[cat].append(board)
        dec = choose_move(board, "corner", 1)
        if dec.best_move < 0:
            board = new_game_board(rng)
            continue
        move = dec.best_move if rng.random() > 0.1 else rng.choice(dec.valid_moves)
        res = step_board(board, move, rng, win_target=win_target)
        board = res.board if res.status == "playing" else new_game_board(rng)
    out: list[int] = []
    for cat in CATEGORIES:
        out.extend(per_cat[cat][:quota])
    spare = [b for cat in CATEGORIES for b in per_cat[cat][quota:]]
    out.extend(spare[: max(0, n - len(out))])
    return out[:n]


def build_exam(
    teacher: str,
    depth: int,
    n: int = 160,
    seed: int = 2048,
    cancel: threading.Event | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> ExamSet | None:
    """Label exam positions with the reference teacher (runs in a background thread)."""
    boards = generate_exam_positions(n, seed)
    values = np.full((len(boards), 4), -np.inf, dtype=np.float64)
    best = np.zeros(len(boards), dtype=np.int64)
    for i, b in enumerate(boards):
        if cancel is not None and cancel.is_set():
            return None
        dec = choose_move(b, teacher, depth, seed=seed + i)
        for d in dec.valid_moves:
            values[i, d] = dec.values[d]
        best[i] = max(dec.best_move, 0)
        if progress is not None and (i % 16 == 0 or i == len(boards) - 1):
            progress(i + 1, len(boards))
    return ExamSet(
        teacher=teacher,
        depth=depth,
        seed=seed,
        boards=np.array(boards, dtype=np.uint64),
        values=values,
        best=best,
        categories=np.array([CATEGORIES.index(board_category(b)) for b in boards], dtype=np.int64),
        canonical=np.array([canonical_board(b) for b in boards], dtype=np.uint64),
    )


@dataclass
class ExamResult:
    """Outcome of one exam evaluation."""

    n: int
    excluded: int
    accuracy: float
    soft_accuracy: float
    regret_mean: float
    blunder_rate: float
    flips: int
    by_category: dict[str, tuple[int, float, float]]  # name -> (n, accuracy, regret)
    predictions: np.ndarray  # int64 (N,), -1 for excluded positions


def evaluate_exam(
    model: Net2048,
    exam: ExamSet,
    exclude_canonical: set[int] | None = None,
    previous: np.ndarray | None = None,
) -> ExamResult:
    """Score ``model`` on the exam with legal-move masking. No side effects."""
    import torch

    from nettrainer.core.model import CPU_DEVICE, encode_boards

    was_training = model.training
    model.eval()
    try:
        boards = [int(b) for b in exam.boards]
        with torch.no_grad():
            logits = model(encode_boards(boards)).to(CPU_DEVICE)
    finally:
        model.train(was_training)
    legal = torch.tensor([valid_moves_mask(b) for b in boards], dtype=torch.bool)
    preds = torch.argmax(logits.masked_fill(~legal, float("-inf")), dim=-1).numpy().astype(np.int64)

    keep = np.ones(len(boards), dtype=bool)
    if exclude_canonical:
        keep = np.array([int(c) not in exclude_canonical for c in exam.canonical], dtype=bool)
    preds_out = np.where(keep, preds, -1)
    idx = np.flatnonzero(keep)
    regrets = np.array(
        [
            normalized_regret(
                exam.values[i].tolist(), [math.isfinite(v) for v in exam.values[i]], int(preds[i])
            )
            for i in idx
        ],
        dtype=np.float64,
    )
    correct = (preds[idx] == exam.best[idx]).astype(np.float64)
    soft = np.maximum(correct, (regrets <= NEAR_TIE_MARGIN).astype(np.float64))
    by_cat: dict[str, tuple[int, float, float]] = {}
    for ci, name in enumerate(CATEGORIES):
        sel = exam.categories[idx] == ci
        if sel.any():
            by_cat[name] = (int(sel.sum()), float(correct[sel].mean()), float(regrets[sel].mean()))
    flips = 0
    if previous is not None and len(previous) == len(preds_out):
        both = (previous >= 0) & (preds_out >= 0)
        flips = int((previous[both] != preds_out[both]).sum())
    n = len(idx)
    return ExamResult(
        n=n,
        excluded=len(boards) - n,
        accuracy=float(correct.mean()) if n else 0.0,
        soft_accuracy=float(soft.mean()) if n else 0.0,
        regret_mean=float(regrets.mean()) if n else 0.0,
        blunder_rate=float((regrets > BLUNDER_REGRET).mean()) if n else 0.0,
        flips=flips,
        by_category=by_cat,
        predictions=preds_out,
    )
