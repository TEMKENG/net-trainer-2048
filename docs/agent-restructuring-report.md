# Agent-Optimized Restructuring & Startup Report

This report documents the structural changes made to `net-trainer-2048` so coding agents can read less context, save tokens, and edit independent domains in parallel without merge conflicts — alongside the startup playability fix.

## 1. Before vs. After: Module Sizes

Five high-churn monolithic modules (549–768 lines each) were split into focused, backward-compatible subpackages. All existing public imports remain unchanged via `__init__.py` re-exports.

| Domain | Before | After | Max Module Reduction |
|---|---|---|---|
| **SQLite Storage** | `core/storage.py` (768 L, 26.4 KB, ~6,758 tok) | `core/storage/schema.py` (166 L, ~1,423 tok)<br>`core/storage/games.py` (440 L, ~3,677 tok)<br>`core/storage/sweeps.py` (166 L, ~1,439 tok)<br>`core/storage/__init__.py` (34 L, ~254 tok) | **−42.7%** max file<br>**−78.7%** sweeps task |
| **Learning Lens** | `core/lens.py` (662 L, 24.3 KB, ~6,221 tok) | `core/lens/regret.py` (157 L, ~1,363 tok)<br>`core/lens/exam.py` (225 L, ~1,971 tok)<br>`core/lens/controller.py` (233 L, ~2,174 tok)<br>`core/lens/__init__.py` (54 L, ~296 tok) | **−64.8%** max file<br>**−78.1%** regret task |
| **Experiments UI** | `gui/views/experiments.py` (717 L, 26.7 KB, ~6,835 tok) | `gui/views/experiments/controls.py` (254 L, ~2,124 tok)<br>`gui/views/experiments/results.py` (245 L, ~2,494 tok)<br>`gui/views/experiments/view.py` (251 L, ~2,487 tok)<br>`gui/views/experiments/__init__.py` (9 L, ~69 tok) | **−64.6%** max file<br>**−68.9%** controls task |
| **Common Widgets** | `gui/widgets/common.py` (614 L, 22.7 KB, ~5,811 tok) | `gui/widgets/common/icons.py` (261 L, ~2,326 tok)<br>`gui/widgets/common/charts.py` (324 L, ~3,334 tok)<br>`gui/widgets/common/__init__.py` (36 L, ~162 tok) | **−47.2%** max file<br>**−60.0%** icons task |
| **MCP Server** | `mcpserver/server.py` (549 L, 23.3 KB, ~5,965 tok) | `mcpserver/_game_tools.py` (334 L, ~3,693 tok)<br>`mcpserver/_teaching_tools.py` (89 L, ~975 tok)<br>`mcpserver/server.py` (168 L, ~1,623 tok) | **−39.2%** max file<br>**−83.7%** records/prompt task |

Additionally, two torch-free core modules were extracted so `LiveSession` never blocks startup on PyTorch:

- `core/fast_model.py` (161 L, 6.3 KB, ~1,602 tok) — NumPy-only `FastBootModel`, `PredictionResult`, `compute_decision_path`.
- `core/buffer.py` (109 L, 4.1 KB, ~1,059 tok) — stdlib-only `ReplayBuffer`.

Token counts are estimated at `bytes // 4` and now automatically published in `src/INDEX.md` by `scripts/build_index.py`.

## 2. Parallel-Agent Scenarios

### Scenario 1: Parallel Sweep Storage + Game Records Feature
- **Task:** Agent A adds a new sweep-query helper; Agent B adjusts game-record aggregation.
- **Before:** Both agents read and edit `core/storage.py` (2 × ~6,758 tok = **~13,516 tok**), causing a guaranteed Git merge conflict.
- **After:** Agent A edits `core/storage/sweeps.py` (~1,439 tok); Agent B edits `core/storage/games.py` (~3,677 tok).
- **Result:** **~5,116 tok** combined (**−62.1% tokens**), **0 overlapping files**, zero merge conflicts.

### Scenario 2: Learning Lens Regret Bugfix
- **Task:** Adjust `normalized_regret()` / `teacher_margin()` without touching exam caching or threading.
- **Before:** Agent reads `core/lens.py` (**~6,221 tok**), including PyTorch evaluation and background thread code.
- **After:** Agent reads only `core/lens/regret.py` (**~1,363 tok**), which is pure math with zero PyTorch dependency.
- **Result:** **−78.1% tokens**, faster reasoning, and no risk of breaking exam threading.

### Scenario 3: Parallel Experiments UI Controls + Results Table Update
- **Task:** Agent A updates the search-space toggle panel; Agent B adjusts CSV export and table formatting.
- **Before:** Both agents read and edit `gui/views/experiments.py` (2 × ~6,835 tok = **~13,670 tok**) with overlapping edits.
- **After:** Agent A edits `gui/views/experiments/controls.py` (~2,124 tok); Agent B edits `gui/views/experiments/results.py` (~2,494 tok).
- **Result:** **~4,618 tok** combined (**−66.2% tokens**), **0 overlapping files**.

### Scenario 4: MCP Game Tool + Records/Prompt Update in Parallel
- **Task:** Agent A updates `make_move` / `preview_moves`; Agent B updates `get_records` / `play_2048` prompt text.
- **Before:** Both agents read and edit `mcpserver/server.py` (2 × ~5,965 tok = **~11,930 tok**).
- **After:** Agent A edits `mcpserver/_game_tools.py` (~3,693 tok); Agent B edits `mcpserver/_teaching_tools.py` (~975 tok).
- **Result:** **~4,668 tok** combined (**−60.9% tokens**), **0 overlapping files**.

## 3. Startup & Playability Improvements

### Root Causes Found (Measured on Windows)
1. `import torch` blocked the worker process before `ReadyEvent` (`~3.84 s` warm, `~8.60 s` cold).
2. `create_optimizer` (`torch.optim.Adam`) stalled on the first training step (`~3.16 s` warm).
3. In Human Play (`"I play"`), selecting the mode left focus on `teacher_combo` (`QComboBox`), which consumed Arrow keys before `MainWindow.keyPressEvent` ran.

### Fixes & Measured Results
- **Deferred PyTorch warm-up:** `LiveSession(defer_torch=True)` boots instantly with `FastBootModel` (NumPy) and `ReplayBuffer` (stdlib), emits `ReadyEvent`/`SnapshotEvent`, and warms up `torch`, `Net2048`, and `torch.optim.Adam` in a background daemon thread.
- **Lazy `SweepRunner` & `Lens`:** `worker/main.py` imports `SweepRunner` only when a sweep starts; `core/lens/exam.py` imports `torch` only when evaluating an exam.
- **Reliable Human Play keys:** Added an application-level `eventFilter` in `MainWindow` (active only when the main window is active, on tab 0, in human mode, and no text/spin input or modal dialog has focus) plus `teacher_combo.clearFocus()` on mode switch.

| Metric | Before | After |
|---|---|---|
| Worker `ReadyEvent` | ~4.5–9.3 s (blocked on `import torch`) | **1.46 s** |
| Worker `SnapshotEvent` | ~4.6–9.4 s | **1.51 s** |
| First heuristic move | ~7.7–12.5 s (blocked on `torch.optim`) | **1.57 s** (57 ms after snapshot) |
| First human move | ~7.7–12.5 s + focus bug | **2.17 s** (Arrow/WASD work reliably) |

## 4. Tooling Improvements for Agents
- **`src/INDEX.md` (`scripts/build_index.py`):** Now reports `~tok` (`bytes // 4`) per module so agents can budget reads upfront.
- **`scripts/affected_tests.py`:** Mapped all new subpackages to their exact minimal test suites.
- **`pyproject.toml` (`import-linter`):** Updated architecture contracts to cover `core.fast_model`, `core.buffer`, and `core.storage` (`sqlite3` remains isolated to `core.storage` only).
