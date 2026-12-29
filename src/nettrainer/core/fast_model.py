"""Lightweight NumPy-only boot model and decision-path tracing.

Used by ``LiveSession(defer_torch=True)`` so the desktop worker can emit
``ReadyEvent`` and accept human/heuristic moves immediately while PyTorch
imports and warms up in a background thread. Imports only NumPy and ``core.engine``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nettrainer.core.engine import board_to_exponents, valid_moves_mask


@dataclass
class PredictionResult:
    """Full forward-pass output including activations and decision path."""

    probs: list[float]
    net_move: int
    valid: list[bool]
    activations: list[list[float]]
    path_nodes: list[list[int]]
    path_edges: list[list[int]]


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


class FastBootModel:
    """Pure-NumPy MLP (16 -> hidden -> 4) matching ``Net2048``'s prediction API."""

    def __init__(self, hidden: list[int] | None = None, seed: int = 42) -> None:
        """Initialize a He-normal MLP with NumPy so startup never waits for PyTorch."""
        self.hidden = list(hidden) if hidden is not None else [32, 16]
        if not (1 <= len(self.hidden) <= 4):
            raise ValueError("hidden must have 1 to 4 layers")
        for w in self.hidden:
            if not (2 <= w <= 128):
                raise ValueError("each hidden layer must have 2 to 128 neurons")
        self.seed = seed

        rng = np.random.default_rng(seed)
        dims = [16, *self.hidden, 4]
        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []
        for i in range(len(dims) - 1):
            fan_in = dims[i]
            std = float(np.sqrt(2.0 / fan_in))
            self._weights.append(
                rng.normal(0.0, std, size=(dims[i + 1], fan_in)).astype(np.float32)
            )
            self._biases.append(np.zeros(dims[i + 1], dtype=np.float32))

    def layer_weights(self) -> list[list[list[float]]]:
        """Return weight matrices ``[W_0, W_1, ...]`` as nested Python lists."""
        return [w.tolist() for w in self._weights]

    def export_weights(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return copies of NumPy weight and bias arrays for handing off to PyTorch."""
        return [w.copy() for w in self._weights], [b.copy() for b in self._biases]

    def predict(self, board: int) -> PredictionResult:
        """Predict move probabilities, pick the best valid move, and trace the decision path."""
        x = np.array([e / 15.0 for e in board_to_exponents(board)], dtype=np.float32)
        acts: list[list[float]] = [x.tolist()]
        h = x
        last_idx = len(self._weights) - 1
        for i, (w, b) in enumerate(zip(self._weights, self._biases, strict=True)):
            h = w @ h + b
            if i < last_idx:
                h = np.maximum(h, 0.0)
                acts.append(h.tolist())
            else:
                shifted = h - np.max(h)
                exps = np.exp(shifted)
                probs = exps / np.sum(exps)
                acts.append(probs.tolist())

        probs_list = acts[-1]
        valid_list = list(valid_moves_mask(board))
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
