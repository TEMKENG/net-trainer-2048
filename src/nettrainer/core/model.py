"""PyTorch neural network, board encoding, and decision-path tracing (4.3, 4.9).

Always runs on CPU (D-08, FR-CPU-01). Imports only PyTorch and ``core.engine``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from nettrainer.core.engine import board_to_exponents, valid_moves_mask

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


@dataclass
class PredictionResult:
    """Full forward-pass output including activations and decision path."""

    probs: list[float]
    net_move: int
    valid: list[bool]
    activations: list[list[float]]
    path_nodes: list[list[int]]
    path_edges: list[list[int]]


class Net2048(nn.Module):
    """Fully connected MLP for 2048 move imitation (FR-NET-01 to FR-NET-06).

    Input: 16 features. Hidden: 1 to 4 ReLU layers (2 to 128 neurons each). Output: 4 logits.
    """

    def __init__(self, hidden: list[int] | None = None, seed: int = 42) -> None:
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


def compute_decision_path(
    activations: list[list[float]],
    weights: list[list[list[float]]],
    target_output: int,
    second_threshold: float = 0.35,
) -> tuple[list[list[int]], list[list[int]]]:
    """Compute the decision path from ``target_output`` down to the input layer (FR-VIS-11).

    For each neuron on the path, follow the incoming connection with the largest positive
    ``weight * activation``. Also follow the second largest if it reaches at least 35% of
    the largest. Repeat down to layer 0 (input layer).

    Args:
        activations: List of layer activations ``[a_0, a_1, ..., a_L]``.
        weights: List of weight matrices ``[W_0, ..., W_{L-1}]`` where
            ``W_l[out_idx][in_idx]`` connects layer ``l`` to layer ``l+1``.
        target_output: Output neuron index (0..3).
        second_threshold: Minimum ratio for following the second strongest input (default 0.35).

    Returns:
        ``(nodes_per_layer, edges)`` where ``edges`` contains ``[from_layer, from_node, to_node]``.
    """
    num_layers = len(activations)
    if num_layers < 2 or len(weights) != num_layers - 1:
        return [[] for _ in range(num_layers)], []

    node_sets: list[set[int]] = [set() for _ in range(num_layers)]
    node_sets[-1].add(target_output)
    edge_set: set[tuple[int, int, int]] = set()

    for layer_idx in range(num_layers - 1, 0, -1):
        prev_acts = activations[layer_idx - 1]
        w_mat = weights[layer_idx - 1]
        for dst in sorted(node_sets[layer_idx]):
            w_row = w_mat[dst]
            scored: list[tuple[float, int]] = []
            for src, (w_val, a_val) in enumerate(zip(w_row, prev_acts, strict=True)):
                contrib = w_val * a_val
                if contrib > 0.0:
                    scored.append((contrib, src))
            if not scored:
                continue
            scored.sort(key=lambda item: item[0], reverse=True)
            top_val, top_src = scored[0]
            node_sets[layer_idx - 1].add(top_src)
            edge_set.add((layer_idx - 1, top_src, dst))

            if len(scored) >= 2:
                sec_val, sec_src = scored[1]
                if sec_val >= second_threshold * top_val:
                    node_sets[layer_idx - 1].add(sec_src)
                    edge_set.add((layer_idx - 1, sec_src, dst))

    nodes = [sorted(s) for s in node_sets]
    edges = [[fl, fn, tn] for (fl, fn, tn) in sorted(edge_set)]
    return nodes, edges
