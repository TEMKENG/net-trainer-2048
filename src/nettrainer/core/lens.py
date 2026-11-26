"""Learning Lens: regret-aware evaluation of what the network has really learned.

Why: "agreement" with the teacher is a noisy yardstick. With the default teacher
(corner, look-ahead 3) about half of all positions are *near-ties*: two moves score
within 1 % of each other, so a "miss" there is harmless, while a miss in a sharp
position can lose the game. Agreement also mixes memorisation of the replay buffer
with real generalisation.

The Lens adds, without changing training in any way (pure imitation learning):

* **Per-move regret** – how much worse the network's move is by the teacher's own
  move values: ``(v_best − v_net) / |v_best|`` (0 = as good as the teacher).
* **Near-tie aware agreement** – a move counts as "good" if it matches the teacher
  or is within 1 % of the teacher's best value.
* **Exam** – a fixed, seeded set of positions from *separate* games, labelled once
  by the reference teacher (all four move values cached). It is never trained on;
  positions that appear in the replay buffer (under any of the 8 board symmetries)
  are excluded from the score. Results are broken down by game phase so you see
  which skills emerge first, and "flips" count positions whose answer changed since
  the last exam (forgetting after a teacher switch shows up as a spike).

Computation runs in the worker/service (session thread for evaluation, a background
thread for building the exam); the GUI only renders ``LensEvent`` payloads.
"""

from __future__ import annotations

import math
import random
import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from nettrainer.core.config import LensConfig
from nettrainer.core.engine import (
    best_tile,
    count_empty,
    dihedral_symmetries,
    new_game_board,
    step_board,
    valid_moves_mask,
)
from nettrainer.core.messages import LensCategory, LensEvent, LensExam, LensLive, MoveLensInfo
from nettrainer.core.model import CPU_DEVICE, Net2048, encode_boards
from nettrainer.core.storage import Storage
from nettrainer.core.teacher import choose_move

# Regret and margins are measured as a share of the *spread* between the best and the
# worst legal move. Raw teacher values carry large board-dependent offsets (the corner
# heuristic adds the big tile's weight to every move), so ratios to |best| would make
# almost every gap look tiny. The spread is scale-free and comparable across teachers.
NEAR_TIE_MARGIN = 0.05  # best two moves within 5 % of the spread count as equivalent
BLUNDER_REGRET = 0.5  # closer to the worst legal move than to the best one
EXAM_VERSION = 2  # bump when exam *positions or labels* change
MAX_GENERATION_STEPS = 60_000
CATEGORIES: tuple[str, ...] = ("opening", "midgame", "endgame", "crowded")


# ── Pure scoring helpers ──────────────────────────────────────────────────────


def _valid_values(values: Sequence[float], valid: Sequence[bool]) -> list[float]:
    return [float(v) for v, ok in zip(values, valid, strict=False) if ok and math.isfinite(v)]


def normalized_regret(values: Sequence[float], valid: Sequence[bool], move: int) -> float:
    """Value lost by ``move`` as a share of the best–worst spread of legal moves.

    Returns a value in ``[0, 1]``: 0 for the teacher's best move, 1 for the worst legal
    move (or an illegal move).

    Example:
        >>> normalized_regret([10.0, 9.0, 5.0, 0.0], [True] * 4, 1)
        0.1
        >>> normalized_regret([10.0, 9.0, 5.0, 0.0], [True] * 4, 0)
        0.0
    """
    vals = _valid_values(values, valid)
    if not vals or not (0 <= move < len(values)) or not valid[move]:
        return 1.0 if vals else 0.0
    v_move = float(values[move])
    if not math.isfinite(v_move):
        return 1.0
    v_best, v_worst = max(vals), min(vals)
    spread = v_best - v_worst
    if spread <= 1e-12:
        return 0.0
    return round(max(0.0, min(1.0, (v_best - v_move) / spread)), 6)


def teacher_margin(values: Sequence[float], valid: Sequence[bool]) -> float:
    """Gap between best and second-best legal move as a share of the spread.

    ``1.0`` when only one legal move exists; ``0.0`` when the two best are equal.

    Example:
        >>> teacher_margin([10.0, 9.95, 1.0, 0.0], [True] * 4)
        0.005
    """
    vals = sorted(_valid_values(values, valid), reverse=True)
    if len(vals) < 2:
        return 1.0
    spread = vals[0] - vals[-1]
    if spread <= 1e-12:
        return 0.0
    return round(max(0.0, (vals[0] - vals[1]) / spread), 6)


def board_category(board: int) -> str:
    """Game-phase category used for per-skill breakdowns.

    ``crowded`` (≤ 3 empty cells) takes precedence; otherwise by largest tile:
    ``opening`` (≤ 64), ``midgame`` (128–256), ``endgame`` (≥ 512).
    """
    if count_empty(board) <= 3:
        return "crowded"
    top = best_tile(board)
    if top <= 64:
        return "opening"
    if top <= 256:
        return "midgame"
    return "endgame"


def canonical_board(board: int) -> int:
    """Smallest board among the 8 dihedral symmetries (symmetry-invariant identity)."""
    return min(b for b, _ in dihedral_symmetries(board, 0))


# ── Live per-move tracking ───────────────────────────────────────────────────


@dataclass(slots=True)
class MoveLens:
    """Lens metrics of one live move."""

    regret: float
    margin: float
    near_tie: bool
    soft_agree: bool


def score_move(
    values: Sequence[float], valid: Sequence[bool], net_move: int, teacher_move: int
) -> MoveLens:
    """Compute regret, margin and near-tie-aware agreement for one decision."""
    regret = normalized_regret(values, valid, net_move)
    margin = teacher_margin(values, valid)
    return MoveLens(
        regret=regret,
        margin=margin,
        near_tie=margin < NEAR_TIE_MARGIN,
        soft_agree=(net_move == teacher_move) or regret <= NEAR_TIE_MARGIN,
    )


@dataclass
class LensTracker:
    """Rolling window over the last ``window`` heuristic-teacher moves (O(1) per move)."""

    window: int = 100
    _regret: deque[float] = field(default_factory=deque)
    _soft: deque[int] = field(default_factory=deque)
    _hard: deque[int] = field(default_factory=deque)
    _tie: deque[int] = field(default_factory=deque)
    _tie_hard: deque[int] = field(default_factory=deque)  # hard agreement on near-ties
    _sharp_hard: deque[int] = field(default_factory=deque)  # hard agreement on sharp boards

    def observe(self, lens: MoveLens, agree: bool) -> None:
        for dq, val in (
            (self._regret, lens.regret),
            (self._soft, int(lens.soft_agree)),
            (self._hard, int(agree)),
            (self._tie, int(lens.near_tie)),
        ):
            dq.append(val)  # type: ignore[arg-type]
            if len(dq) > self.window:
                dq.popleft()
        target = self._tie_hard if lens.near_tie else self._sharp_hard
        target.append(int(agree))
        if len(target) > self.window:
            target.popleft()

    def reset(self) -> None:
        for dq in (
            self._regret,
            self._soft,
            self._hard,
            self._tie,
            self._tie_hard,
            self._sharp_hard,
        ):
            dq.clear()

    def __len__(self) -> int:
        return len(self._regret)

    def summary(self) -> dict[str, float | int | None]:
        def mean(dq: deque[float] | deque[int]) -> float | None:
            return (sum(dq) / len(dq)) if dq else None

        regrets = list(self._regret)
        return {
            "n": len(regrets),
            "regret_mean": mean(self._regret),
            "blunder_rate": (sum(r > BLUNDER_REGRET for r in regrets) / len(regrets))
            if regrets
            else None,
            "soft_agreement": mean(self._soft),
            "hard_agreement": mean(self._hard),
            "near_tie_share": mean(self._tie),
            "agreement_on_near_ties": mean(self._tie_hard),
            "agreement_on_sharp": mean(self._sharp_hard),
        }


# ── Exam set ─────────────────────────────────────────────────────────────────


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
        return len(self.boards)

    def save(self, path: Path) -> None:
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
    """Collect ``n`` diverse positions from separate seeded games (stratified by phase).

    Games are played by a cheap mixed policy (depth-1 corner teacher with 25 % random
    moves) so positions cover openings, mid-games, end-games and crowded boards. The
    positions never come from the live training games.
    """
    rng = random.Random(seed * 7919 + 17)
    per_cat = {c: [] for c in CATEGORIES}  # type: dict[str, list[int]]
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
    # A category the cheap policy rarely reaches is topped up from the others.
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


@torch.no_grad()
def evaluate_exam(
    model: Net2048,
    exam: ExamSet,
    exclude_canonical: set[int] | None = None,
    previous: np.ndarray | None = None,
) -> ExamResult:
    """Score ``model`` on the exam with legal-move masking. No side effects.

    The model's train/eval mode is restored, no gradients are recorded and no random
    number generator is touched, so enabling the Lens never changes training.
    """
    was_training = model.training
    model.eval()
    try:
        boards = [int(b) for b in exam.boards]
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


def canonical_set(boards: Sequence[int]) -> set[int]:
    """Canonical (symmetry-invariant) identities of ``boards``."""
    return {canonical_board(b) for b in boards}


# ── Controller used by the live session ───────────────────────────────────────

_HEURISTICS = frozenset({"corner", "score", "space", "playouts"})


class LensController:
    """Owns the exam, the rolling tracker and the pacing of ``LensEvent`` emissions.

    Thread model: :meth:`observe_move` and :meth:`maybe_evaluate` run on the session
    thread (which owns the model). Building or loading an exam runs in a daemon thread
    and only hands the finished :class:`ExamSet` over under a lock.
    """

    def __init__(
        self,
        config: LensConfig,
        storage: Storage,
        emit: Callable[[LensEvent], None],
    ) -> None:
        self.config = config
        self.storage = storage
        self._emit = emit
        self.tracker = LensTracker(window=100)
        self._lock = threading.Lock()
        self._exam: ExamSet | None = None
        self._status: str = "off"
        self._ref: tuple[str, int] = ("", 0)
        self._build_done = 0
        self._build_total = 0
        self._cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._last_exam: LensExam | None = None
        self._prev_preds: np.ndarray | None = None
        self._moves_at_eval = -(10**9)
        self._time_at_eval = -1e9
        self._time_at_emit = -1e9
        self._canon_memo: dict[int, int] = {}
        self.evaluations = 0

    # -- reference teacher / exam lifecycle --

    def reference_for(self, teacher_kind: str, depth: int) -> tuple[str, int]:
        if teacher_kind in _HEURISTICS:
            return teacher_kind, depth
        return self.config.fallback_teacher, self.config.fallback_depth

    def set_reference(self, teacher_kind: str, depth: int) -> None:
        """(Re)select the reference teacher; loads or builds its exam in the background."""
        if not self.config.enabled:
            self._status = "off"
            return
        ref = self.reference_for(teacher_kind, depth)
        if ref == self._ref and self._status in ("building", "ready"):
            return
        self._ref = ref
        self.reset_exam_history()
        if self._cancel is not None:
            self._cancel.set()
        cancel = threading.Event()
        self._cancel = cancel
        with self._lock:
            self._exam = None
        self._status = "building"
        self._build_done, self._build_total = 0, self.config.exam_size
        self._thread = threading.Thread(
            target=self._load_or_build, args=(ref, cancel), name="lens-exam", daemon=True
        )
        self._thread.start()

    def _load_or_build(self, ref: tuple[str, int], cancel: threading.Event) -> None:
        teacher, depth = ref
        cfg = self.config
        path = None
        if not self.storage.in_memory:
            path = self.storage.exam_path(
                teacher, depth, cfg.exam_size, cfg.exam_seed, EXAM_VERSION
            )
        exam = ExamSet.load(path) if (path is not None and path.exists()) else None
        if exam is None:

            def progress(done: int, total: int) -> None:
                self._build_done, self._build_total = done, total
                self._emit(self._event())

            exam = build_exam(teacher, depth, cfg.exam_size, cfg.exam_seed, cancel, progress)
            if exam is not None and path is not None and self.storage.writable:
                try:
                    exam.save(path)
                except OSError:
                    pass
        if cancel.is_set():
            return
        with self._lock:
            self._exam = exam
        self._status = "ready" if exam is not None and len(exam) else "unavailable"
        self._moves_at_eval = -(10**9)  # evaluate at the next opportunity
        self._time_at_eval = -1e9
        self._emit(self._event())

    def wait_ready(self, timeout: float = 120.0) -> bool:
        """Block until the exam is available (tests and CLI only)."""
        if self._thread is not None:
            self._thread.join(timeout)
        return self._status == "ready"

    def close(self) -> None:
        if self._cancel is not None:
            self._cancel.set()

    # -- per-move and periodic work (session thread) --

    def observe_move(
        self,
        values: Sequence[float] | None,
        valid: Sequence[bool],
        net_move: int,
        teacher_move: int,
        agree: bool,
    ) -> MoveLensInfo | None:
        if not self.config.enabled or values is None:
            return None
        lens = score_move(values, valid, net_move, teacher_move)
        self.tracker.observe(lens, agree)
        return MoveLensInfo(
            regret=lens.regret,
            margin=lens.margin,
            near_tie=lens.near_tie,
            soft_agree=lens.soft_agree,
        )

    def reset_live(self) -> None:
        self.tracker.reset()

    def reset_exam_history(self) -> None:
        self._prev_preds = None
        self._last_exam = None
        self._moves_at_eval = -(10**9)

    def _canonical_many(self, boards: Sequence[int]) -> set[int]:
        memo = self._canon_memo
        if len(memo) > 60_000:
            memo.clear()
        out: set[int] = set()
        for b in boards:
            c = memo.get(b)
            if c is None:
                c = memo[b] = canonical_board(b)
            out.add(c)
        return out

    def maybe_evaluate(
        self,
        model: Net2048,
        buffer_boards: Sequence[int],
        total_moves: int,
        now: float,
        force: bool = False,
    ) -> bool:
        """Evaluate the exam when due and emit a ``LensEvent`` (at most about 1/s)."""
        if not self.config.enabled:
            return False
        with self._lock:
            exam = self._exam
        due = exam is not None and (
            force
            or (
                total_moves - self._moves_at_eval >= self.config.eval_every_moves
                and now - self._time_at_eval >= self.config.min_interval_s
            )
        )
        if due and exam is not None:
            res = evaluate_exam(
                model, exam, self._canonical_many(buffer_boards), previous=self._prev_preds
            )
            self._prev_preds = res.predictions
            self._moves_at_eval, self._time_at_eval = total_moves, now
            self.evaluations += 1
            self._last_exam = LensExam(
                moves=total_moves,
                n=res.n,
                excluded=res.excluded,
                accuracy=res.accuracy,
                soft_accuracy=res.soft_accuracy,
                regret_mean=res.regret_mean,
                blunder_rate=res.blunder_rate,
                flips=res.flips,
                categories=[
                    LensCategory(name=name, n=n, accuracy=acc, regret=reg)
                    for name, (n, acc, reg) in res.by_category.items()
                ],
            )
        if due or now - self._time_at_emit >= 1.0:
            self._time_at_emit = now
            self._emit(self._event())
        return due

    def _event(self) -> LensEvent:
        summary = self.tracker.summary()
        teacher, depth = self._ref
        with self._lock:
            size = len(self._exam) if self._exam is not None else self._build_total
        return LensEvent(
            status=self._status,  # type: ignore[arg-type]
            reference_teacher=teacher,
            reference_depth=depth,
            exam_size=size,
            build_done=self._build_done,
            build_total=self._build_total,
            live=LensLive(**summary),  # type: ignore[arg-type]
            exam=self._last_exam,
        )

    def snapshot_event(self) -> LensEvent:
        return self._event()
