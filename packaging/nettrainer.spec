# -*- mode: python ; coding: utf-8 -*-
"""Size-optimized PyInstaller onedir spec for 2048 Net Trainer (Windows)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"

datas = [
    (str(SRC / "nettrainer" / "gui" / "i18n" / "*.ts"), "nettrainer/gui/i18n"),
    (str(SRC / "nettrainer" / "gui" / "help" / "*.md"), "nettrainer/gui/help"),
    (str(ROOT / "packaging" / "assets" / "nettrainer.ico"), "nettrainer/gui/assets"),
]

hiddenimports = [
    "nettrainer._bootstrap",
    "nettrainer.worker.main",
    "nettrainer.core.session",
    "nettrainer.core.session.live",
    "nettrainer.core.session.records",
    "nettrainer.core.session.teaching",
    "nettrainer.core.model",
    "nettrainer.core.fast_model",
    "nettrainer.core.buffer",
    "nettrainer.core.training",
    "nettrainer.core.experiments",
    "nettrainer.core.lens",
    "nettrainer.core.storage",
    "nettrainer.mcpserver.server",
    "nettrainer.mcpserver.http",
    "OpenGL.platform.win32",
    "OpenGL.arrays.numpymodule",
]

excludes = [
    # Dev / docs / test packages
    "tkinter",
    "test",
    "tests",
    "matplotlib",
    "scipy",
    "pytest",
    "mypy",
    "ruff",
    "hypothesis",
    "zensical",
    "mkdocs",
    "IPython",
    "jupyter",
    "notebook",
    # Unused heavy PyTorch subpackages (keep unittest, torch.cuda, torch.distributed,
    # torch.onnx, and torch.testing because torch/torch.optim import them at runtime)
    "torch.utils.tensorboard",
    "torch.utils.benchmark",
    "caffe2",
    "triton",
    # Unused PySide6 modules
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtCharts",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtPrintSupport",
    "PySide6.QtTextToSpeech",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtVirtualKeyboard",
    "PySide6.QtWebChannel",
    "PySide6.QtHttpServer",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    # Unused FastAPI/service/CLI frameworks in desktop bundle
    "fastapi",
    "uvloop",
]

a = Analysis(
    [str(SRC / "nettrainer" / "gui" / "main.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

# Drop unused Qt DLLs, non-en/de/fr Qt translations, and PyTorch headers/static libs/tests
_DROP_BINARY_SUBSTRINGS = (
    "qt6quick",
    "qt6qml",
    "qt6webengine",
    "qt6multimedia",
    "qt6pdf",
    "qt6designer",
    "qt6sql",
    "qt6test",
    "qt6shadertools",
    "qt6virtualkeyboard",
    "qt63d",
    "qt6charts",
    "qt6graphs",
    "qt6location",
    "qt6positioning",
    "qt6bluetooth",
    "qt6nfc",
    "qt6sensors",
    "qt6serialport",
    "qt6texttospeech",
    "qt6remoteobjects",
    "qt6scxml",
    "qt6statemachine",
    "qt6printsupport",
    "qt6httpserver",
    "torch\\lib\\protoc",
    "torch/lib/protoc",
)

def _keep_binary(entry: tuple[str, str, str]) -> bool:
    name_low = entry[0].replace("\\", "/").lower()
    if any(tok.replace("\\", "/") in name_low for tok in _DROP_BINARY_SUBSTRINGS):
        return False
    if name_low.endswith(".lib") and "torch/" in name_low:
        return False
    return True

def _keep_data(entry: tuple[str, str, str]) -> bool:
    name_low = entry[0].replace("\\", "/").lower()
    # Strip PyTorch headers, cmake files, share, test assets
    if any(
        p in name_low
        for p in (
            "torch/include/",
            "torch/share/",
            "torch/test/",
            "torch/lib/",
            "numpy/core/include/",
            "numpy/f2py/",
            "numpy/tests/",
        )
    ):
        return False
    # Keep only de/en/fr Qt translations
    if "/translations/qt" in name_low and name_low.endswith(".qm"):
        return any(name_low.endswith(f"_{lang}.qm") for lang in ("de", "en", "fr"))
    return True

a.binaries = [b for b in a.binaries if _keep_binary(b)]
a.datas = [d for d in a.datas if _keep_data(d)]

# Deduplicate exact DLL copies placed both at root `_internal/` and inside package dirs
# (`torch/lib/`, `numpy.libs/`). Keeping the package-relative copy saves ~338 MB.
_sub_dll_basenames: set[str] = set()
for _dest, _src, _kind in a.binaries:
    _norm = _dest.replace("\\", "/")
    if "/" in _norm and _norm.lower().endswith(".dll"):
        _sub_dll_basenames.add(Path(_norm).name.lower())
a.binaries = [
    b
    for b in a.binaries
    if not (
        "/" not in b[0].replace("\\", "/")
        and b[0].lower().endswith(".dll")
        and b[0].lower() in _sub_dll_basenames
    )
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="2048NetTrainer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=str(ROOT / "packaging" / "assets" / "nettrainer.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="2048NetTrainer",
)
