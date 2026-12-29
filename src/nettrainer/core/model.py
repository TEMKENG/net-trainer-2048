"""PyTorch neural network, board encoding, and decision-path tracing (4.3, 4.9).

Always runs on CPU (D-08, FR-CPU-01). Imports only PyTorch and ``core.engine``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from nettrainer.core.engine import board_to_exponents, valid_moves_mask
from nettrainer.core.fast_model import PredictionResult, compute_decision_path

__all__ = [
    "CPU_DEVICE",
    "Net2048",
    "PredictionResult",
    "compute_decision_path",
    "encode_board",
    "encode_boards",
]

CPU_DEVICE = torch.device("cpu")


def encode_board(board: int) -> torch.Tensor:
    """Encode a 64-bit board into a 16-element float32 tensor in [0, 1] (FR-NET-01).

    Each cell is its exponent divided by 15.0 (empty cell = 0.0).

    Example:
        >>> t = encode_board(0)
        >>> tuple(t.shape)
        (16,)
    """
    exps = board_to_exponents(board)
    return torch.tensor([e / 15.0 for e in exps], dtype=torch.float32, device=CPU_DEVICE)


def encode_boards(boards: list[int]) -> torch.Tensor:
    """Encode a list of 64-bit boards into a ``(N, 16)`` float32 CPU tensor."""
    rows = [[e / 15.0 for e in board_to_exponents(b)] for b in boards]
    return torch.tensor(rows, dtype=torch.float32, device=CPU_DEVICE)


class Net2048(nn.Module):
    """Fully connected MLP for 2048 move imitation (FR-NET-01 to FR-NET-06).

    Input: 16 features. Hidden: 1 to 4 ReLU layers (2 to 128 neurons each). Output: 4 logits.
    """

    def __init__(self, hidden: list[int] | None = None, seed: int = 42) -> None:
        """Build a CPU MLP (16 -> hidden -> 4) with seeded He initialization."""
        super().__init__()
        self.hidden = list(hidden) if hidden is not None else [32, 16]
        if not (1 <= len(self.hidden) <= 4):
            raise ValueError("hidden must have 1 to 4 layers")
        for w in self.hidden:
            if not (2 <= w <= 128):
                raise ValueError("each hidden layer must have 2 to 128 neurons")
        self.seed = seed

        dims = [16, *self.hidden, 4]
        self.linears = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1], device=CPU_DEVICE) for i in range(len(dims) - 1)]
        )
        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        """Apply seeded He initialization to all linear layers (FR-NET-05)."""
        gen = torch.Generator(device=CPU_DEVICE)
        gen.manual_seed(seed)
        for layer in self.linears:
            assert isinstance(layer, nn.Linear)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu", generator=gen)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw 4-move logits from encoded board tensor ``x``."""
        h = x
        for i, layer in enumerate(self.linears):
            h = layer(h)
            if i < len(self.linears) - 1:
                h = torch.relu(h)
        return h

    def forward_with_activations(self, x: torch.Tensor) -> tuple[torch.Tensor, list[list[float]]]:
        """Run a single-board forward pass and return logits plus per-layer activations.

        Returned ``activations`` has length ``len(hidden) + 2``:
        ``[input_16, hidden_1, ..., hidden_k, softmax_probs_4]``.
        """
        acts: list[list[float]] = [x.detach().cpu().tolist()]
        h = x
        for i, layer in enumerate(self.linears):
            h = layer(h)
            if i < len(self.linears) - 1:
                h = torch.relu(h)
                acts.append(h.detach().cpu().tolist())
            else:
                probs = torch.softmax(h, dim=-1)
                acts.append(probs.detach().cpu().tolist())
        return h, acts

    def layer_weights(self) -> list[list[list[float]]]:
        """Return weight matrices ``[W_0, W_1, ...]`` as nested Python lists."""
        return [
            layer.weight.detach().cpu().tolist()
            for layer in self.linears
            if isinstance(layer, nn.Linear)
        ]

    @torch.no_grad()
    def predict(self, board: int) -> PredictionResult:
        """Predict move probabilities, pick the best valid move, and trace the decision path."""
        self.eval()
        x = encode_board(board)
        _logits, acts = self.forward_with_activations(x)
        probs_list = acts[-1]
        valid_tuple = valid_moves_mask(board)
        valid_list = list(valid_tuple)

        # FR-NET-04: chosen move is the most probable *valid* move
        best_dir = 0
        best_prob = -1.0
        for d in range(4):
            if valid_list[d] and probs_list[d] > best_prob:
                best_prob = probs_list[d]
                best_dir = d

        nodes, edges = compute_decision_path(acts, self.layer_weights(), best_dir)
        return PredictionResult(
            probs=probs_list,
            net_move=best_dir,
            valid=valid_list,
            activations=acts,
            path_nodes=nodes,
            path_edges=edges,
        )

    def trace_path_for(
        self, activations: list[list[float]], target_output: int
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Trace the decision path ending at a specific output move (FR-VIS-17)."""
        return compute_decision_path(activations, self.layer_weights(), target_output)

    def save_checkpoint(self, path: Path | str, extra_config: dict[str, Any] | None = None) -> None:
        """Save model weights and configuration to a ``.pt`` file (FR-NET-06)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hidden": self.hidden,
            "seed": self.seed,
            "state_dict": self.state_dict(),
            "config": extra_config or {},
        }
        torch.save(payload, target)

    @classmethod
    def load_checkpoint(cls, path: Path | str) -> tuple[Net2048, dict[str, Any]]:
        """Load a saved model and its configuration from a ``.pt`` file (FR-NET-06)."""
        payload = torch.load(Path(path), map_location=CPU_DEVICE, weights_only=False)
        model = cls(hidden=payload["hidden"], seed=int(payload.get("seed", 42)))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, dict(payload.get("config", {}))
