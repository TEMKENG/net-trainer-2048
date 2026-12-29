"""Learning Lens: regret-aware evaluation of what the network has really learned.

Split into ``regret.py`` (pure scoring math), ``exam.py`` (exam generation/caching
and lazy-PyTorch evaluation), and ``controller.py`` (lifecycle & pacing).
"""

from __future__ import annotations

from nettrainer.core.lens.controller import LensController
from nettrainer.core.lens.exam import (
    EXAM_VERSION,
    MAX_GENERATION_STEPS,
    ExamResult,
    ExamSet,
    build_exam,
    evaluate_exam,
    generate_exam_positions,
)
from nettrainer.core.lens.regret import (
    BLUNDER_REGRET,
    CATEGORIES,
    NEAR_TIE_MARGIN,
    LensTracker,
    MoveLens,
    board_category,
    canonical_board,
    canonical_set,
    normalized_regret,
    score_move,
    teacher_margin,
)

__all__ = [
    "BLUNDER_REGRET",
    "CATEGORIES",
    "EXAM_VERSION",
    "MAX_GENERATION_STEPS",
    "NEAR_TIE_MARGIN",
    "ExamResult",
    "ExamSet",
    "LensController",
    "LensTracker",
    "MoveLens",
    "board_category",
    "build_exam",
    "canonical_board",
    "canonical_set",
    "evaluate_exam",
    "generate_exam_positions",
    "normalized_regret",
    "score_move",
    "teacher_margin",
]
