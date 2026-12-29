"""Replay buffer, optimizers, seeding, and training steps (4.4, 4.12).

Imports only PyTorch, NumPy, stdlib, and ``core.model`` (plus ``core.engine`` for symmetries).
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn as nn

from nettrainer.core.buffer import ReplayBuffer
from nettrainer.core.model import CPU_DEVICE, Net2048, encode_boards

__all__ = [
    "INTRA_OP_THREAD_CAP",
    "ReplayBuffer",
    "create_optimizer",
    "effective_cpu_threads",
    "evaluate_tensors",
    "seed_all",
    "set_cpu_threads",
    "train_batch",
    "train_batch_tensors",
]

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
