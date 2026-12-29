"""Pure regret, margin, and rolling tracker helpers for Learning Lens."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from nettrainer.core.engine import best_tile, count_empty, dihedral_symmetries

NEAR_TIE_MARGIN = 0.05  # best two moves within 5 % of the spread count as equivalent
BLUNDER_REGRET = 0.5  # closer to the worst legal move than to the best one
CATEGORIES: tuple[str, ...] = ("opening", "midgame", "endgame", "crowded")


def _valid_values(values: Sequence[float], valid: Sequence[bool]) -> list[float]:
    """Filter ``values`` to finite entries marked legal by ``valid``."""
    return [float(v) for v, ok in zip(values, valid, strict=False) if ok and math.isfinite(v)]


def normalized_regret(values: Sequence[float], valid: Sequence[bool], move: int) -> float:
    """Value lost by ``move`` as a share of the best–worst spread of legal moves."""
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
    """Gap between best and second-best legal move as a share of the spread."""
    vals = sorted(_valid_values(values, valid), reverse=True)
    if len(vals) < 2:
        return 1.0
    spread = vals[0] - vals[-1]
    if spread <= 1e-12:
        return 0.0
    return round(max(0.0, (vals[0] - vals[1]) / spread), 6)


def board_category(board: int) -> str:
    """Game-phase category used for per-skill breakdowns."""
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


def canonical_set(boards: Sequence[int]) -> set[int]:
    """Canonical (symmetry-invariant) identities of ``boards``."""
    return {canonical_board(b) for b in boards}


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
    _tie_hard: deque[int] = field(default_factory=deque)
    _sharp_hard: deque[int] = field(default_factory=deque)

    def observe(self, lens: MoveLens, agree: bool) -> None:
        """Record one move's Lens metrics and hard agreement into the rolling windows."""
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
        """Clear all rolling tracking windows."""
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
        """Number of moves currently held in the rolling regret window."""
        return len(self._regret)

    def summary(self) -> dict[str, float | int | None]:
        """Compute rolling regret, blunder, soft/hard agreement, and near-tie stats."""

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
