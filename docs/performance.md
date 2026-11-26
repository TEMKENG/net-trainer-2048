# Performance: measurements and optimisations

**Measurement setup:**
- Machine: Windows 11, 16 logical cores, Python 3.12, PyTorch 2.15 (CPU).
- "Before": `develop` at `3d104e9`, measured by the performance review before any change.
- "After": the work packages described here, measured with **the same scripts on the same machine**.
- The scripts live in `benchmarks/`; see [Re-running](#re-running) at the end.
- Wall-clock numbers on a desktop vary by about ±20 % between runs. Ranges show repeated runs.

## Summary

| Metric (requirement) | Before | After | Status |
|---|---|---|---|
| 5 ms UI timer, 30 s turbo training, depth 3: mean / max lateness (no tick > 50 ms) | 204–222 ms / **625 ms** | 3.5 ms / **40 ms** | met |
| Same, depth 1 | 418 ms / **1,035 ms** | 12.7 ms / **48 ms** | met |
| Same, 60 s turbo (pytest `test_responsiveness`) | — | mean 4–5 ms, p99 26–37 ms, max 51–79 ms (1–6 of about 6,000 ticks > 50 ms) | close: rare outliers remain |
| 8-run sweep: max lateness | 26 ms (Experiments tab) / 70 ms (Live tab) | 14–45 ms | met (one 77 ms outlier in 1 of 5 runs) |
| One UI pipe drain (≤ 10 ms per task) | 256–400 ms mean, 1.04 s max | 0.5 ms mean, 1.4 ms max | met |
| `on_move` handler in the real event flow | 50–60 ms (synchronous `QProgressBar` repaint) | 0.15 ms | met |
| 3D view paint, 940×700, hidden [32,16] / 4×64 | 34–38 / 46–48 ms | 12.7 / 14.2 ms (8 ms idle, about 13 ms while the worker trains) | improved, still above 10 ms |
| 3D frame scheduling | 16 ms timer, always repainting (about 100 % UI load when idle) | time-based; 30 FPS while animating or rotating, 60 FPS while dragging, stopped when hidden or with reduce motion | ≥ 30 FPS during training is met |
| `record` events per second, turbo depth 1 / 2 / 3 | 84 / 124 / 44 | 2.6–5 / — / 6.3–8.4 | met |
| `move` events at speed 0.94 (not "turbo") | about 200 / s, unthrottled | ≤ 30 / s at every speed | met |
| Live training speed, depth 3 (moves/s) | 17 | 33.8 | 2× faster |
| Teacher decision, corner / score / space at depth 3 (NFR-02 ≤ 15 ms) | 31.8 / 26.5 / 52.4 ms | 16.3 / 15.1 / 20.6 ms | close |
| `storage.get_records` at 10k / 200k stored games | 25 / 722 ms per call, 1–2 calls per move | 9 / 224 ms uncached; 0.05 ms cached (almost every move) | met |
| Usable window after start (≤ 2 s) | 3.07–3.49 s | 2.56–2.75 s (one run under load 3.69 s) | improved, not met |
| Tab switch (≤ 100 ms) | 26–44 ms | 15–49 ms | met |
| Language switch (≤ 300 ms) | 38–47 ms | 38–50 ms | met |
| Theme switch (≤ 300 ms) | 390–447 ms | 450–750 ms | **not met, regressed** (see Known gaps) |
| Worker ready (PyTorch + SQLite) | 10.7–11.3 s | 11.8–12.3 s | unchanged (see Known gaps) |

## What was wrong and what changed

### 1. Event flow between worker and UI ([ADR 0002](adr/0002-event-flow.md))

**Before:**
- The UI read at most 20 pipe messages per 16 ms tick, and rendered each one fully.
- During turbo training the worker produced more than that, so a backlog of stale moves built up. A single drain blocked the UI thread for up to a second.
- When the pipe filled up, the worker's `conn.send` blocked, so the slow UI also throttled training.

**After:**
- `LocalBackend._poll_pipe` reads everything available within a **4 ms budget**.
- It then applies `core.messages.coalesce_events`: only the latest training move per game is kept, critical events are never dropped or reordered, and human and agent moves are never merged.
- It dispatches **once per frame**.

**At the source:**
- **Move events:** limited to 30/s at *every* speed, where before only in turbo. The final move of a game and moves that reach a new best tile are always sent.
- **Record events:** the first record per metric and game is still sent at once. Further score, length and agreement improvements are sent at most twice per second, and the latest value is flushed before `game_over`. Best-tile records are never throttled.
- **Sequence numbers:** a single `EventSequencer` stamps strictly increasing numbers. Before, `ready` and `snapshot` both had `seq = 1`.

### 2. Presentation scheduler in the Live view

- **3D scene:** receives every move.
- **Text panels, KPIs and probability bars:** updated at most 10 times per second from the latest event.
- **Learning curve:** appends in O(1) to a NumPy ring buffer and redraws at most 5 times per second. Best-tile markers are rebuilt only when they change, which brought the flush from 7.5 ms to 0.9 ms.
- **Bars and badges:** the probability bars and best-tile badges are custom painted. They only call `update()`, so they no longer trigger synchronous repaints or `setStyleSheet` calls on every move.

### 3. 3D network view (still QPainter; no new technology needed)

Measured section by section and fixed one by one:

| Section | Before | After | Change |
|---|---|---|---|
| Tiles | 7.4 ms | about 3 ms | Tile font sizes quantised; they changed every frame and re-rasterised glyphs. Beams batched. |
| Connection mesh | 4.3 ms | 1.4 ms | Capped at 5 samples per layer, opaque pre-blended colour, one `drawLines` call. |
| Neurons | 4.1 ms | 3.0 ms | Cached antialiased circle sprites instead of `drawEllipse`. |
| Projection | — | — | One vectorised NumPy call per frame. |

`pyqtgraph.opengl` was **not** introduced. The measured bottlenecks were avoidable CPU work, not GPU limits. Replacing the renderer would add a dependency and visual differences, with no measured benefit.

### 4. PyTorch intra-op threads

- **Before:** the worker gave PyTorch 15 threads for a network with a few thousand weights.
- **Measured:** one or two threads train *faster* (2.0 ms against 2.5 ms per step). The spinning OpenMP threads took the CPU from the UI process, which doubled the 3D paint time during training.
- **After:** `INTRA_OP_THREAD_CAP = 2`. The configured value stays an upper bound, as FR-CPU-03 requires ("at most").

### 5. Core speed-ups (results are bit-identical)

- **Teacher:** a per-decision transposition table for expectimax max nodes and leaf evaluations. 480 of 480 sampled decisions have identical values. Row lookup tables are built with NumPy, cutting the teacher import from 1.07 s to 0.73 s.
- **Storage:** `get_records` is one aggregate query instead of 1 plus 15. Results are cached until a local write or a commit by another connection (`PRAGMA data_version`), so the stdio MCP server writing to the same database is handled.

### 6. Startup

- **Deferred:** pyqtgraph loads 300 ms after the first frame. The Experiments tab is built and pre-polished at idle time (1.5 s), so the first tab switch costs 20–40 ms.
- **Fixed:** a panel that showed a parentless widget, which briefly created 14 native windows (0.4 s).

## Known gaps (honest status)

- **Theme switch: 450–750 ms.** Qt re-polishes every widget when the application stylesheet changes, and the redesign has more widgets and rules. Planned fix: a stylesheet that references only `palette()` roles, so a theme switch becomes a palette change without a re-polish.
- **Startup: 2.6–2.7 s.** About 1 s is importing PySide6, NumPy and pydantic, and about 0.8 s is the first stylesheet polish. Further steps: smaller first-frame UI, deferred side panels.
- **3D paint: about 13 ms per frame during training.** Above the 10 ms per-task guideline, but at 30 FPS it uses about 40 % of one core. Next steps: render the static mesh into a cached pixmap while the camera is still.
- **Worker ready: about 12 s.** 4 s is importing PyTorch and 2.9 s is `torch._dynamo`, which `torch.optim.Adam()` loads lazily. Sending `ready` earlier is not allowed (3.5.1: `ready` means PyTorch is ready).
- **60 s responsiveness test.** It still shows 1–6 isolated ticks above 50 ms out of about 6,000. Each handler stays under 25 ms; the outliers come from several handlers landing in the same frame together with OS scheduling. The test stays strict, is marked `slow`, and runs as an informational CI step.

## Re-running

```bash
# Hermetic settings and data (never touches your real preferences):
export NETTRAINER_SETTINGS_FILE=/tmp/nt.ini NETTRAINER_DATA_DIR=/tmp/nt-data

uv run python benchmarks/bench_gui_e2e.py         # startup, turbo, sweep, switches (BENCH_* env vars)
uv run python benchmarks/bench_net3d.py           # 3D paint cost
uv run python benchmarks/bench_teacher.py         # teacher speed + identity vs. a saved copy
NT_RESP_TURBO_S=60 uv run pytest tests/gui/test_responsiveness.py -s   # 5 ms timer, turbo + 8-run sweep
```
