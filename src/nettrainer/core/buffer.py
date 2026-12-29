"""Pure-Python replay buffer with deduplication and 8x symmetry augmentation.

Lives outside ``core.training`` so ``LiveSession`` can collect training samples
immediately during startup without importing PyTorch.
"""

from __future__ import annotations

import random
from collections import deque

from nettrainer.core.engine import dihedral_symmetries


class ReplayBuffer:
    """Fixed-capacity replay buffer with optional deduplication and 8x symmetry augmentation.

    Implements FR-LIV-05, FR-LIV-06, and FR-LIV-07.
    """

    def __init__(
        self,
        capacity: int = 3000,
        *,
        deduplicate: bool = True,
        augment_symmetries: bool = False,
        seed: int = 42,
    ) -> None:
        """Initialize the replay buffer with at least capacity 1 and multiplicity tracking."""
        self._capacity = max(1, capacity)
        self.deduplicate = deduplicate
        self.augment_symmetries = augment_symmetries
        self._rng = random.Random(seed)
        self._samples: deque[tuple[int, int]] = deque()
        self._seen: set[int] = set()
        # Multiplicity per board: with deduplication off a board can be stored twice,
        # and evicting one copy must not forget the other.
        self._seen_counts: dict[int, int] = {}

    @property
    def capacity(self) -> int:
        """Maximum number of ``(board, move)`` samples retained in the buffer."""
        return self._capacity

    def set_capacity(self, new_capacity: int) -> None:
        """Resize buffer capacity at runtime, evicting oldest entries if needed."""
        self._capacity = max(1, int(new_capacity))
        while len(self._samples) > self._capacity:
            self._evict_oldest()

    def _evict_oldest(self) -> None:
        """Pop the oldest sample and decrement its board multiplicity count."""
        old_board, _ = self._samples.popleft()
        remaining = self._seen_counts.get(old_board, 0) - 1
        if remaining <= 0:
            self._seen_counts.pop(old_board, None)
            self._seen.discard(old_board)
        else:
            self._seen_counts[old_board] = remaining

    def clear(self) -> None:
        """Empty all buffered samples (FR-LIV-08)."""
        self._samples.clear()
        self._seen.clear()
        self._seen_counts.clear()

    def __len__(self) -> int:
        """Number of samples currently stored in the buffer."""
        return len(self._samples)

    def boards(self) -> list[int]:
        """Boards currently held (used to exclude trained positions from evaluations)."""
        return [b for b, _ in self._samples]

    def _add_single(self, board: int, move: int) -> bool:
        """Insert one sample if allowed by deduplication, evicting the oldest when full."""
        if self.deduplicate and board in self._seen:
            return False
        if len(self._samples) >= self._capacity:
            self._evict_oldest()
        self._samples.append((board, move))
        self._seen.add(board)
        self._seen_counts[board] = self._seen_counts.get(board, 0) + 1
        return True

    def add(self, board: int, move: int) -> int:
        """Add a ``(board, correct_move)`` sample. Returns the number of entries added."""
        if self.augment_symmetries:
            added = 0
            for sym_board, sym_move in dihedral_symmetries(board, move):
                if self._add_single(sym_board, sym_move):
                    added += 1
            return added
        return 1 if self._add_single(board, move) else 0

    def sample(self, batch_size: int) -> tuple[list[int], list[int]]:
        """Draw a random batch without replacement when ``len >= batch_size`` (FR-LIV-05)."""
        n = len(self._samples)
        if n == 0 or n < batch_size:
            # FR-LIV-05: train only once the buffer holds a full batch. Previously the
            # first moves trained e.g. 4 steps x 32 copies of one single sample.
            return [], []
        # Sample indices instead of copying the whole deque (same RNG draws).
        samples = self._samples
        chosen = [samples[i] for i in self._rng.sample(range(n), batch_size)]
        boards = [b for b, _ in chosen]
        labels = [m for _, m in chosen]
        return boards, labels
