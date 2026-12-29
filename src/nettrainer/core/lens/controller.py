"""Background exam lifecycle and paced ``LensEvent`` emission controller."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from nettrainer.core.config import LensConfig
from nettrainer.core.lens.exam import EXAM_VERSION, ExamSet, build_exam, evaluate_exam
from nettrainer.core.lens.regret import LensTracker, canonical_board, score_move
from nettrainer.core.messages import LensCategory, LensEvent, LensExam, LensLive, MoveLensInfo
from nettrainer.core.storage import Storage

if TYPE_CHECKING:
    from nettrainer.core.model import Net2048

_HEURISTICS = frozenset({"corner", "score", "space", "playouts"})


class LensController:
    """Owns the exam, the rolling tracker and the pacing of ``LensEvent`` emissions."""

    def __init__(
        self,
        config: LensConfig,
        storage: Storage,
        emit: Callable[[LensEvent], None],
    ) -> None:
        """Initialize the Lens controller with an empty tracker and no loaded exam."""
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

    def reference_for(self, teacher_kind: str, depth: int) -> tuple[str, int]:
        """Resolve the heuristic ``(teacher, depth)`` used to score a given live teacher."""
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
        """Load a cached exam or generate and save a new one unless ``cancel`` is set."""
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
        self._moves_at_eval = -(10**9)
        self._time_at_eval = -1e9
        self._emit(self._event())

    def wait_ready(self, timeout: float = 120.0) -> bool:
        """Block until the exam is available (tests and CLI only)."""
        if self._thread is not None:
            self._thread.join(timeout)
        return self._status == "ready"

    def close(self) -> None:
        """Cancel any in-flight background exam build."""
        if self._cancel is not None:
            self._cancel.set()

    def observe_move(
        self,
        values: Sequence[float] | None,
        valid: Sequence[bool],
        net_move: int,
        teacher_move: int,
        agree: bool,
    ) -> MoveLensInfo | None:
        """Score one heuristic-teacher move and update the rolling tracker."""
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
        """Clear the rolling live-move Lens statistics."""
        self.tracker.reset()

    def reset_exam_history(self) -> None:
        """Clear prior exam predictions and results so the next evaluation runs fresh."""
        self._prev_preds = None
        self._last_exam = None
        self._moves_at_eval = -(10**9)

    def _canonical_many(self, boards: Sequence[int]) -> set[int]:
        """Convert boards to symmetry-invariant canonical ints using a bounded memo cache."""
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
        """Build a ``LensEvent`` snapshot from current status, tracker, and last exam."""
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
        """Return the current ``LensEvent`` state for newly connected clients."""
        return self._event()
