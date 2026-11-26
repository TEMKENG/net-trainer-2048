# Innovation report: five-agent review (2026-11)

This report documents how the next development step was chosen. Five specialised agents reviewed the repository independently, all read-only. Their findings were merged, and one agent then reviewed the merged proposals critically. This page lists every idea, including the rejected ones, and the scoring behind the choice.

## The five agents

| Agent | Perspective | Key findings |
|---|---|---|
| **1 – Product strategist** | Features and unused potential | The teacher computes a value for every move but only the best move was used. **Measured:** 54 % of corner/look-ahead-3 positions are near-ties (< 1 % value gap), and teachers agree with each other on only 35–69 % of moves. So "agreement" is partly label noise and not comparable across teachers. |
| **2 – ML specialist** | Teacher, training, evaluation | Traced the full data flow and found real defects: sweep validation leaked data (split per board, not per game); validation accuracy was unmasked while live agreement is masked; the buffer trained 4 × 32 copies of the first sample; dedup bookkeeping broke on eviction. **Measured:** symmetry augmentation produces only 33 % correct labels for the asymmetric corner teacher. |
| **3 – UI/UX designer** | Visual identity, layout, interactions | Rendered the app offscreen in all themes and languages (baseline screenshots below). The global `QWidget` background rule made panels look patchy. Other issues: unstyled sliders, scrollbars and checkboxes; clipped "?" icons; scrambled experiment toggle order; a legend without real colours; many untranslated strings; 18 px 3D tiles with unreadable numbers; the selected run drawn in decision-path orange. |
| **4 – Performance / Qt engineer** | Measured bottlenecks | The 3D view painted constantly (35–48 ms per paint); `on_move` triggered a 50–60 ms synchronous repaint; pipe drains took up to 1 s; 44–124 record events/s; `get_records` cost O(games) per move; teacher depth 3 was 30–56 ms; startup took 3.1–3.5 s. Wrote the responsiveness test. |
| **5 – Architect and critical reviewer** | Boundaries, risks, review | Baseline gates were green except one non-hermetic GUI test that read real QSettings. Found: three independent `seq` counters; a hub dropping critical events (FR-WS-04); no move pacing below turbo; the decision path drawn on the wrong board (FR-VIS-10); worker/service drift; service mode never enabling Start. In the second round it **rejected the original branch order** (perf and UI both rewrite `net3d.py`), **cut the feature scope** by more than half, set a **binding coalescing rule**, and required record pacing to go through an ADR. |

Two agents found the same core idea independently. Agent 1 proposed a "Board Exam & Regret Lens"; Agent 2 proposed "Learning Diagnostics" with regret, near-tie agreement and a probe set. They were merged into **F1 – Learning Lens**.

## All feature ideas and the scoring matrix

Weights: user value 25 %, innovation 20 %, feasibility 15 %, scientific value 15 %, UX 15 %, maintainability 10 %.

| # | Idea | Value | Innov. | Feas. | Science | UX | Maint. | **Total** |
|---|---|---|---|---|---|---|---|---|
| **F1** | **Learning Lens**: regret-aware evaluation with a held-out exam (merged Agent 1 A + Agent 2) | 9 | 8 | 8 | 10 | 8 | 8 | **8.55** |
| A | Board Exam & Regret Lens, incl. human quiz and MCP exam (Agent 1) | 9 | 8 | 8 | 9 | 8 | 8 | 8.40 |
| C | DAgger as a sweep axis: network-driven data, teacher labels (Agent 1) | 7 | 8 | 8 | 9 | 6 | 8 | 7.60 |
| B | Mistake Atlas: stored and classified misses (Agent 1) | 8 | 7 | 7 | 8 | 8 | 7 | 7.55 |
| E | Ask the Human: active querying of uncertain boards (Agent 1) | 8 | 9 | 6 | 7 | 8 | 6 | 7.55 |
| F | Board Lab: occlusion saliency and editable board (Agents 1 + 2) | 8 | 7 | 7 | 7 | 9 | 7 | 7.55 |
| D | Teacher Tribunal: teacher agreement matrix and soft-label training (Agents 1 + 2) | 7 | 8 | 7 | 9 | 6 | 7 | 7.35 |
| G | Learning time-lapse: weight snapshots replayed (Agent 1) | 7 | 8 | 6 | 7 | 8 | 6 | 7.10 |
| H | Confusion matrix and calibration / ECE (Agent 2) | 6 | 5 | 9 | 8 | 6 | 8 | 6.75 |
| I | Replay buffer coverage statistics (Agent 2) | 5 | 5 | 9 | 7 | 5 | 8 | 6.20 |

Agent 5 also proposed five architecture ideas. Three are **implemented**:
- one event envelope with a single sequencer;
- a presentation scheduler in the UI;
- contract tests.

Two are **in the backlog**:
- a shared `SessionController` used by both the worker and the service;
- splitting `LiveSession` into builder, records, teaching and loop.

## Why F1 won

1. **It fixes the measurement the whole app is built around.** Every view, record and experiment ranking relies on agreement. Both Agent 1 and Agent 2 measured independently that this signal is distorted by near-ties and memorisation.
2. **It uses signal that already existed.** The teacher's move values were computed and discarded. Using them costs almost nothing per move.
3. **It links the subsystems:** engine (exam positions), teacher (labels), network (evaluation), live training (regret per move), visualisation (exam curve, phase skills), storage (exam cache) and the sweep and analysis tools later.
4. **It fits the rules.** It is pure measurement with no reinforcement learning. It needs no new dependencies and no paid AI. All computation is in core or the worker, and the GUI only renders events.
5. **It is the foundation for the backlog:** B (Mistake Atlas), D (Tribunal), E (Ask the Human) and an MCP exam can all reuse the regret maths, the categories and the cached labels.

**Agent 5's scope cut, which was followed:**
- **Kept:** per-move regret and near-tie agreement; the cached, leak-free, side-effect-free exam; a minimal panel.
- **Deferred:** calibration UI, the blunder list with board preview, and MCP tools.
- **Rejected for this cycle:** the saliency overlay (F), which would have conflicted with the 3D rewrite.

## What was implemented

See [Learning Lens](learning-lens.md) for the feature, [Performance](performance.md) for the measurements and [ADR 0002](adr/0002-event-flow.md) for the event-flow decisions. In short:

- **Learning Lens:** per-move regret, near-tie agreement, exam accuracy, regret, blunders, flips, skills by game phase, and an exam curve in the progress chart. It works in DE, EN and FR, in both themes, and with both backends.
- **ML correctness fixes:**
  - Validation is split by game.
  - A legal-move validation accuracy (`val_acc_legal`) is added next to `val_acc`.
  - The buffer trains only once a full batch exists.
  - Dedup bookkeeping is fixed.
  - The agreement window resets when the teacher changes.
  - **Fixed:** the desktop teacher selector had no effect at all. It sent `teacher_kind`, but the session read only `teacher`.
- **Performance:** see the table in [Performance](performance.md).
- **UI/UX:**
  - **Design system:** an "instrument panel" design with neutral surfaces, colour reserved for meaning, tokens only, and contrast tests.
  - **Live layout:** a KPI strip, a docked control bar, a painted legend and painted probability bars.
  - **3D view:** a readable perspective board, size-encoded activations, a glowing decision path, a dashed teacher path, verdict badges, layer labels anchored on a rail, and the staged firing sequence on the correct board.
  - **Experiments:** correct toggle order, effect and Shapley bar charts, cleaned-up parallel coordinates (neutral selected run, constant axes dropped), and a tidy run table.
  - **Translations:** every string translated.

## Backlog (ranked)

1. **MCP exam tools.** `get_exam` / `submit_exam_answers` over the `TeachingBridge` protocol, plus a service route. This makes networks, humans and AI agents comparable on the same positions (idea A).
2. **Calibrated near-tie scale per teacher**, estimated on the exam, instead of the per-position spread. See the Lens limitations.
3. **Mistake Atlas (B)**, built on Lens regret: stored, classified misses that open in the live view.
4. **DAgger sweep axis (C):** makes the behavioural-cloning compounding error visible.
5. **Teacher Tribunal and soft-label training (D):** an agreement matrix and contested positions.
6. **Palette-only QSS**, to bring theme switching under 300 ms (performance gap).
7. **Shared `SessionController` for worker and service**, and a `LiveSession` split (architecture).
8. **Ask the Human (E)**, **Board Lab saliency (F)**, **time-lapse (G)**, **calibration UI (H)**, **buffer coverage (I)**.

## Before (baseline) screenshots

| Live training (dark, FR, before) | Experiments (light, before) |
|---|---|
| ![before](images/before-live-dark.png) | ![before](images/before-experiments-light.png) |

## After

| Live training (light) | Live training (dark, FR) |
|---|---|
| ![after](images/live-training-light.png) | ![after](images/live-training-dark-fr.png) |
| **Progress with exam curve (dark)** | **Experiments (light)** |
| ![after](images/progress-exam-dark.png) | ![after](images/experiments-light.png) |
