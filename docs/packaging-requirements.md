# Packaging Requirements: Standalone Desktop App

Yes — **2048 Net Trainer** can be built and distributed as a standalone desktop application without requiring users to install Python or `uv`. Because the project uses **PySide6**, **PyOpenGL**, and **CPU-only PyTorch** with a spawned worker process (`multiprocessing`), packaging requires a dedicated freeze strategy rather than a simple single-file script bundle.

## 1. Goals & Distribution Targets

| Platform | Bundle Format | Installer / Artifact |
|---|---|---|
| **Windows 10/11 (x64)** | PyInstaller `onedir` | Inno Setup or NSIS `.exe` installer (+ portable `.zip`) |
| **macOS 13+ (arm64 / x64)** | PyInstaller `onedir` `.app` bundle | Signed `.dmg` |
| **Linux (x64, glibc 2.35+)** | PyInstaller `onedir` | `.AppImage` (or `.tar.gz`) |

> **Why `onedir` instead of `onefile`?** `onefile` unpacks PyTorch + Qt (~350–500 MB) into a temp directory on every launch, severely hurting startup time. `onedir` starts immediately from disk.

## 2. Functional Requirements

1. **Dual Entry / Frozen Worker Support**
   - Call `multiprocessing.freeze_support()` at the very start of `nettrainer.gui.main:main()`.
   - When `getattr(sys, "frozen", False)` is true, spawn the worker using a bundled subcommand flag (e.g. `nettrainer.exe --worker`) or `multiprocessing` frozen bootstrap instead of relying on an editable Python source tree.
   - Keep the GUI process **PyTorch-free** even when packaged (do not force-import `torch` in the main entry hook; bundle `torch` as worker-only runtime modules or isolate worker into a second executable `nettrainer-worker.exe` sharing `_internal/`).
2. **Bundled Non-Python Assets**
   - `src/nettrainer/gui/i18n/*.ts` (English, German, French translations)
   - `src/nettrainer/gui/help/*.md` (built-in help pages)
   - Application icons (`.ico`, `.icns`, `.png`) and optional default exam cache `.npz` (to avoid building the exam on first launch).
3. **Optional CLI & MCP Binaries**
   - Ship `nettrainer-cli` and `nettrainer-mcp` as secondary console entrypoints inside the same bundle directory (optional, zero duplication of Python/PyTorch libraries).
4. **Writable User Data Paths**
   - Never write SQLite DB, settings, models, or exam caches inside the install directory (`Program Files` / `.app`). Always use `resolve_data_dir()` / OS user data directories (`%LOCALAPPDATA%\2048NetTrainer`, `~/Library/Application Support/2048NetTrainer`, `~/.local/share/2048NetTrainer`).
5. **Version & Auto-Update Readiness**
   - Single version source from `pyproject.toml` (`nettrainer.__version__`).
   - Optional update check against GitHub Releases (`latest.json` or release API) — no silent auto-install without user confirmation.

## 3. Non-Functional Requirements & Budgets

| Metric | Target | Notes |
|---|---|---|
| **Installed size (Windows)** | ≤ 650 MB (compressed installer ≤ 220 MB) | CPU-only PyTorch (~180 MB) + PySide6 (~160 MB) + NumPy/OpenGL/Python |
| **Time to first window** | ≤ 2.5 s (cold) | Lazy-load Experiments tab & OpenGL helpers |
| **Time to playable (`ready`)** | ≤ 8 s (cold) | Background exam build strictly after `ready` |
| **Antivirus false positives** | Minimized via code signing (Windows EV/OV, macOS Developer ID + notarization) | Unsigned PyInstaller binaries trigger SmartScreen/Gatekeeper warnings |
| **Reproducibility** | Built strictly from locked `uv.lock` in CI | Matrix build in `.github/workflows/release.yaml` on tag `v*` |

## 4. Technical Risks & Mitigations

- **PyTorch hidden imports & bloat:** Use a minimal PyInstaller spec/hook excluding unused `torch.cuda`, `torch.distributed`, `torch.onnx`, `matplotlib`, `scipy`, and test frameworks.
- **PySide6 + PyOpenGL plugin discovery:** Explicitly collect Qt platform plugins (`qwindows.dll`, `libqcocoa.dylib`, `libqxcb.so`), `QtWebSockets`, `QtNetwork`, and `OpenGL` platform handlers (`win32`, `cocoa`, `glx`).
- **Windows `spawn` + `multiprocessing`:** Verify spawned worker starts cleanly inside the frozen `.exe` without opening a second GUI window or crashing on missing `sys.stderr`.
- **SQLite file locking on upgrade:** Ensure clean shutdown (`stop_backend()`) before installer replaces binaries.

## 5. Acceptance Criteria (Definition of Done)

1. Fresh VM / clean machine **without Python or `uv`** installs the package and launches `2048 Net Trainer` from Start Menu / Applications.
2. User can immediately press **Start** / **Step** and switch to **I play** (2D and 3D views both render cleanly).
3. Switching languages (EN/DE/FR), themes (Light/Dark), opening Help (`F1`), and running a small sweep all work.
4. Closing and reopening preserves settings, records, and SQLite games in the OS user data directory.
5. `nettrainer --worker` / spawned worker exits cleanly on app close (no orphan background process in Task Manager).
6. CI artifact workflow builds Windows `.exe`, macOS `.dmg`, and Linux `.AppImage` automatically from a version tag.

## 6. Suggested Implementation Order

1. Add `multiprocessing.freeze_support()` and a dedicated `nettrainer.spec` (PyInstaller `onedir`).
2. Add bundled-resource path resolver (`sys._MEIPASS` aware) for `i18n/` and `help/`.
3. Smoke-test frozen Windows build on a clean user profile (verify 3D view, worker pipe, SQLite persistence, clean shutdown).
4. Add Inno Setup (`.iss`) script and wire platform builds into `.github/workflows/release.yaml`.
5. Add code signing & macOS notarization once certificates are available.
