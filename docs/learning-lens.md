# Learning Lens

Pure, side-effect-free evaluation of what the network has learned beyond raw teacher agreement. Supervised imitation training remains completely unchanged (verified bit-identical weights with Lens on vs. off).

![Live training with the Learning Lens panel](images/live-training-light.png)

## 1. Metrics and Motivation

Raw live agreement conflates harmless near-ties (~38 % of default exam positions have top-2 moves within 5 % of the legal value spread), replay-buffer memorization, and phase-specific weaknesses. Learning Lens reuses `TeacherDecision.values` across all four directions:

| Metric | Definition |
|---|---|
| **Regret** | `(best - selected) / (best - worst)` over **legal** teacher move values (`0 %` = optimal, `100 %` = worst legal or illegal move). |
| **Near-ties (live)** | Share of last 100 live boards where top-2 legal moves differ by `< 5 %` of `(best - worst)`. |
| **Exam accuracy & regret** | Legal-move agreement and mean regret on the held-out 160-board exam (dashed curve in *Progress*). |
| **Blunders & Flips** | Exam boards with regret `> 50 %`; count of exam predictions changed since the previous evaluation (spikes signal forgetting). |
| **Skills by phase** | Exam accuracy split into *opening* (max tile ≤ 64), *midgame* (128–256), *endgame* (≥ 512), and *crowded* (≤ 3 empty cells). |

## 2. Held-Out Exam & Leakage Guard

- **Generation & Cache:** 160 boards (40/phase) from separate seeded games (`depth-1 corner` + 10 % random moves), labeled once by the active heuristic teacher (or fallback `corner` depth 2 during human/MCP teaching). Built asynchronously in the worker and cached via `core.storage` as `data/exam-v2-<teacher>-<depth>-<size>-<seed>.npz` (bump `EXAM_VERSION` in `core/lens.py` whenever exam positions or labels change).
- **Zero Leakage & Zero Side Effects:** Any exam board matching the replay buffer under any of the **8 board symmetries** is excluded from scoring (skipped count displayed). Evaluation runs under `torch.no_grad()`, preserves train/eval state, touches no RNG, and runs every 100 moves (min interval 2.0 s, ~1 ms batched forward pass).

## 3. Module Boundaries & Config (`SessionConfig.lens`)

- `core/lens.py`: regret/margin math, canonical symmetry hashing, `ExamSet`, `LensTracker`, `LensController`.
- `core/session.py`: calls `observe_move()` before gradient steps (FR-LIV-01) and `maybe_evaluate()` post-step.
- `core/messages.py` & `gui/widgets/lens_panel.py`: `MoveLensInfo` + coalescable non-critical `LensEvent` ([ADR 0002](adr/0002-event-flow.md)); GUI and MCP never import `core.lens`.
- **Defaults:** `enabled=true` (live key `lens_enabled`), `exam_size=160`, `exam_seed=2048`, `eval_every_moves=100`, `min_interval_s=2.0`, `fallback_teacher="corner"`, `fallback_depth=2`.
- **Known limits:** Late-game corner-loss spread inflates live near-tie share (~90 % live vs. 38 % exam); generator defines endgame as max tile ≥ 512; MCP exam tools are deferred to backlog.
