# Performance: Measurements and Optimisations

> Historical benchmark record (Windows 11, 16 logical cores, Python 3.12, CPU PyTorch 2.15; desktop wall-clock variance ±20 %). Re-run scripts under [Re-running](#re-running) before claiming new improvements.

## 1. Measured Before vs. After

| Metric (target) | Before | After | Status |
|---|---|---|---|
| 5 ms UI timer, 30 s turbo, depth 3: mean / max lateness (≤ 50 ms) | 204–222 ms / **625 ms** | 3.5 ms / **40 ms** | met |
| 5 ms UI timer, 30 s turbo, depth 1: mean / max lateness | 418 ms / **1,035 ms** | 12.7 ms / **48 ms** | met |
| 60 s turbo (`test_responsiveness`) | — | mean 4–5 ms, p99 26–37 ms, max 51–79 ms (1–6 / ~6,000 ticks > 50 ms) | close (marked `slow`) |
| 8-run sweep: max UI lateness | 26–70 ms | 14–45 ms (1 outlier 77 ms in 5 runs) | met |
| Single UI pipe drain (≤ 10 ms) | 256–400 ms mean, 1.04 s max | 0.5 ms mean, 1.4 ms max | met |
| `on_move` handler cost | 50–60 ms (sync `QProgressBar` repaint) | 0.15 ms (custom-painted bars/badges) | met |
| 3D QPainter frame (`940×700`, `[32,16]` / `4×64`) | 34–38 / 46–48 ms (always ticking) | 12.7 / 14.2 ms training (8 ms idle; 30 FPS active, 60 FPS drag, 0 FPS hidden) | ≥ 30 FPS met |
| `record` events/s (turbo depth 1 / 3) & `move` events/s | 84 / 44 rec/s; ~200 move/s at 0.94 | 2.6–8.4 rec/s; ≤ 30 move/s at all speeds | met |
| Live training throughput (depth 3) & teacher decision (≤ 15 ms) | 17 moves/s; 26.5–52.4 ms | 33.8 moves/s (2×); 15.1–20.6 ms | close |
| `storage.get_records` (10k / 200k games) | 25 / 722 ms × 1–2/move | 9 / 224 ms cold; **0.05 ms** cached (`PRAGMA data_version`) | met |
| Window usable (≤ 2 s) / Tab (≤ 100 ms) / Lang / Theme (≤ 300 ms) | 3.1–3.5 s / 26–44 ms / 38–47 ms / 390–447 ms | 2.56–2.75 s / 15–49 ms / 38–50 ms / **450–750 ms** | theme regressed |

## 2. Implemented Optimisations

1. **Transport & Pacing ([ADR 0002](adr/0002-event-flow.md)):** 4 ms pipe-drain budget in `LocalBackend._poll_pipe` + `coalesce_events` (1 dispatch/frame), single `EventSequencer`, ≤ 30 moves/s across all speeds (final move & best tile guaranteed), and 0.5 s record-event coalescing flushed before `game_over`.
2. **Live View & 3D QPainter:** Text/KPIs capped at 10 Hz, O(1) NumPy ring buffer for learning curve at 5 Hz, quantised tile glyph sizes, batched beams/lines (≤ 5 samples/layer), cached neuron sprites, and vectorised NumPy projection (no `pyqtgraph.opengl` dependency needed).
3. **PyTorch & Core:** `INTRA_OP_THREAD_CAP = 2` eliminates OpenMP spin contention (faster steps: 2.0 ms vs. 2.5 ms); bit-identical per-decision expectimax transposition table + NumPy row tables in `core/teacher.py`; single-query `get_records` cached with `PRAGMA data_version` cross-process invalidation; deferred `pyqtgraph` (300 ms) and idle Experiments-tab pre-polish (1.5 s).

## 3. Open Gaps

- **Theme switch (450–750 ms):** Full QSS re-polish across expanded widget tree; needs palette-role QSS.
- **Window startup (2.6–2.7 s) & Worker ready (~12 s):** Dominated by PySide6/NumPy/Pydantic + QSS polish (UI) and PyTorch/`torch._dynamo` lazy import on `Adam()` (worker).
- **3D paint (~13 ms while training):** Static mesh pixmap caching while camera is stationary remains available if needed.

## Re-running

```bash
export NETTRAINER_SETTINGS_FILE=/tmp/nt.ini NETTRAINER_DATA_DIR=/tmp/nt-data
uv run python benchmarks/bench_gui_e2e.py
uv run python benchmarks/bench_net3d.py
uv run python benchmarks/bench_teacher.py
NT_RESP_TURBO_S=60 uv run pytest tests/gui/test_responsiveness.py -s
```
