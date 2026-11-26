# Learning Lens

The Learning Lens measures what the network has *really* learned. It does not just count how often the network copies the teacher. It is pure measurement and does not change training: the learning method stays supervised imitation learning.

![Live training with the Learning Lens panel](images/live-training-light.png)

## Why

"Agreement" (the share of moves where the network picks the teacher's move) is the only learning signal the app showed before. It misleads in three ways:

1. **Near-ties.** In many positions two moves are almost equally good. With the default teacher (*Hold the corner*, look-ahead 3), the two best moves differ by less than 5 % of the best-to-worst spread in **38 % of the exam positions**. A "miss" there costs nothing, and a miss in a sharp position can lose the game. Agreement counts both the same.
2. **Memorisation.** Live agreement is measured on positions that the replay buffer may already contain.
3. **One number.** It hides *which* skills the network has, such as openings versus crowded end positions.

The teacher already computes a value for every move (`TeacherDecision.values`). Before, these values were thrown away after choosing the best move. The Lens uses them.

## What you see

| Element | Meaning |
|---|---|
| **Regret** (in *Last decision*) | Value the network's move loses against the teacher's best move, as a share of the spread between the best and the worst legal move. 0 % = as good as the teacher. Illegal or worst move = 100 %. |
| **Exam accuracy** | Share of held-out exam positions where the network picks the teacher's move (legal moves only). Also drawn as the dashed line in the *Progress* chart, next to live agreement. |
| **Exam regret** | Mean regret on the exam. |
| **Blunders** | Exam positions with regret above 50 %: the move is closer to the worst move than to the best. |
| **Near-ties (live)** | Share of the last 100 live positions whose two best moves are within 5 % of the spread. |
| **Insight sentence** | Exact matches against "as good as the teacher" (near-tie aware), agreement on clear positions against near-ties, exam flips, and skipped positions. |
| **Skills by game phase** | Exam accuracy for *opening* (max tile ≤ 64), *midgame* (128–256), *endgame* (≥ 512) and *crowded board* (≤ 3 empty cells). |

**Example from a real 75 s turbo session (corner, look-ahead 3, 2,600 moves):**
- Exact matches: 50 %.
- Agreement on clear positions: 72 %.
- Agreement on near-ties: 49 %.
- Exam: 48 % accuracy, 16 % blunders.
- By game phase: openings 57 %, crowded boards 33 %.

So the network has learned the clear cases first and still struggles on full boards. The plain agreement number cannot show either of these.

## The exam

- **160 positions** (configurable), 40 per game phase. They come from games that are **separate from training**: a seeded mixed policy (depth-1 corner teacher with 10 % random moves).
- **Labelled once** by the reference teacher, with all four move values. The reference is the live heuristic teacher and look-ahead. When a human or an AI agent teaches, the reference is *Hold the corner* with look-ahead 2.
- **Built in a background thread** in the worker (about 6 s at look-ahead 3). It is cached as `data/exam-v2-<teacher>-<depth>-<size>-<seed>.npz` through `core.storage`, so later sessions load it instantly.
- **No leakage.** Exam positions found in the replay buffer under any of the 8 board symmetries are skipped. The skipped count is shown.
- **No side effects.** Evaluation runs under `torch.no_grad`, restores train/eval mode and uses no random number generator. A test verifies that training with the Lens on and off gives bit-identical weights.
- **Pacing.** The exam is evaluated every 100 moves and at most every 2 s, in one batched forward pass (about 1 ms). "Flips" counts exam answers that changed since the previous exam. A spike after a teacher switch shows forgetting.

## Architecture

```text
core/lens.py      pure maths (regret, margin, categories, canonical boards),
                  ExamSet build/cache/evaluate, LensTracker, LensController
core/session.py   observe_move() after the agreement check (FR-LIV-01 order unchanged),
                  maybe_evaluate() after each step; emits LensEvent (latest wins)
core/messages.py  MoveLensInfo (on MoveEvent), LensEvent, LensExam, LensLive
gui/widgets/lens_panel.py   renders LensEvent only (no torch, no core internals)
```

- **Event classification.** `lens` is a *coalescable* event: only the latest is delivered, and it is never critical (see [ADR 0002](adr/0002-event-flow.md)).
- **Both backends.** The worker and the service send it automatically, because it travels through the session's normal `emit`.
- **GUI boundary.** The import-linter contracts forbid the GUI and the MCP server from importing `core.lens`.

## Configuration (`SessionConfig.lens`)

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Turn the Lens on or off. Live update key: `lens_enabled`. |
| `exam_size` | `160` | Number of exam positions. |
| `exam_seed` | `2048` | Seed for the exam games. |
| `eval_every_moves` | `100` | Exam cadence in moves. |
| `min_interval_s` | `2.0` | Minimum seconds between exams. |
| `fallback_teacher`, `fallback_depth` | `corner`, `2` | Reference teacher when a human or an AI agent teaches. |

## Known limitations

- **Late games inflate near-ties.** Near-ties are measured against the per-position best-to-worst spread. In late-game positions the corner heuristic's worst move (giving up the corner) is catastrophic, so the spread is large and many live positions count as near-ties (live: about 90 %; exam: 38 %). A per-teacher calibrated scale is in the backlog.
- **Exam phases depend on the generator.** The exam uses a cheap generator policy, so "endgame" means a max tile ≥ 512, not ≥ 2048.
- **No MCP access yet.** MCP agents cannot take the exam yet. This is deferred by the architecture review and is in the backlog.
