"""Replay buffer, optimizers, seeding, and training steps (4.4, 4.12).

Imports only PyTorch, NumPy, stdlib, and ``core.model`` (plus ``core.engine`` for symmetries).
"""

from __future__ import annotations

import math
import random
from collections import deque

import torch
import torch.nn as nn

from nettrainer.core.engine import dihedral_symmetries
from nettrainer.core.model import CPU_DEVICE, Net2048, encode_boards

# The networks here are tiny (<= 4 x 128 units, batches of <= 512). Measured on a
# 16-core machine, one or two intra-op threads train *faster* than 15 (2.0 ms vs 2.5 ms
# per step), while extra OpenMP threads spin on every core and starve the UI process.
# The configured thread count therefore stays an upper bound (FR-CPU-03: "at most").
INTRA_OP_THREAD_CAP = 2


def effective_cpu_threads(threads: int) -> int:
    """Return the intra-op thread count actually used for ``threads`` configured.

    Example:
        >>> effective_cpu_threads(15), effective_cpu_threads(1)
        (2, 1)
    """
    return max(1, min(int(threads), INTRA_OP_THREAD_CAP))


def set_cpu_threads(threads: int) -> None:
    """Configure PyTorch to use at most ``threads`` CPU threads (FR-CPU-03)."""
    torch.set_num_threads(effective_cpu_threads(threads))


def seed_all(seed: int) -> None:
    """Seed Python and PyTorch CPU RNGs for reproducible runs (D-09, NFR-03)."""
    random.seed(seed)
    torch.manual_seed(seed)


def create_optimizer(
    model: Net2048,
    kind: str = "adam",
    lr: float = 0.003,
) -> torch.optim.Optimizer:
    """Create one of the four supported optimizers (FR-LIV-03).

    Supported kinds: ``"sgd"``, ``"momentum"`` (0.9), ``"adam"``, ``"adamw"`` (wd=0.01).

    Example:
        >>> opt = create_optimizer(Net2048([16]), "adam", 0.003)
        >>> isinstance(opt, torch.optim.Adam)
        True
    """
    params = model.parameters()
    if kind == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if kind == "momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if kind == "adam":
        return torch.optim.Adam(params, lr=lr)
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    raise ValueError(f"Unknown optimizer kind: {kind!r}")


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
        return self._capacity

    def set_capacity(self, new_capacity: int) -> None:
        """Resize buffer capacity at runtime, evicting oldest entries if needed."""
        self._capacity = max(1, int(new_capacity))
        while len(self._samples) > self._capacity:
            self._evict_oldest()

    def _evict_oldest(self) -> None:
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
        return len(self._samples)

    def boards(self) -> list[int]:
        """Boards currently held (used to exclude trained positions from evaluations)."""
        return [b for b, _ in self._samples]

    def _add_single(self, board: int, move: int) -> bool:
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


_CROSS_ENTROPY = nn.CrossEntropyLoss()


def train_batch(
    model: Net2048,
    optimizer: torch.optim.Optimizer,
    boards: list[int],
    labels: list[int],
) -> float:
    """Run one cross-entropy training step on a batch of ``(board, label)`` pairs.

    Returns the scalar loss (may be NaN/Inf if training diverged).
    """
    if not boards:
        return 0.0
    model.train()
    x = encode_boards(boards)
    y = torch.tensor(labels, dtype=torch.long, device=CPU_DEVICE)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = _CROSS_ENTROPY(logits, y)
    loss_val = float(loss.item())
    if not math.isfinite(loss_val):
        return loss_val
    loss.backward()
    optimizer.step()
    return loss_val


def train_batch_tensors(
    model: Net2048,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    """Run one cross-entropy training step on pre-encoded tensors (used in sweeps)."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = _CROSS_ENTROPY(logits, y)
    loss_val = float(loss.item())
    if not math.isfinite(loss_val):
        return loss_val
    loss.backward()
    optimizer.step()
    return loss_val


@torch.no_grad()
def evaluate_tensors(
    model: Net2048,
    x: torch.Tensor,
    y: torch.Tensor,
    legal_mask: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Compute validation ``(agreement, loss)`` on pre-encoded tensors.

    With ``legal_mask`` (``N x 4`` bool) the prediction is the most probable *legal*
    move, which is how live agreement is measured (FR-LIV-01).
    """
    model.eval()
    logits = model(x)
    loss = float(_CROSS_ENTROPY(logits, y).item())
    if legal_mask is not None:
        logits = logits.masked_fill(~legal_mask, float("-inf"))
    preds = torch.argmax(logits, dim=-1)
    acc = float((preds == y).float().mean().item())
    return acc, loss
