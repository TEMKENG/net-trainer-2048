#!/usr/bin/env python3
"""Map changed git files to a concise pytest command (<= 8 test files)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MAX_FILES = 8

DIRECT_MAP: dict[str, list[str]] = {
    "src/nettrainer/core/engine.py": ["tests/core/test_engine.py"],
    "src/nettrainer/core/fast_model.py": [
        "tests/core/test_ml_correctness.py",
        "tests/core/test_model_training_session.py",
    ],
    "src/nettrainer/core/buffer.py": [
        "tests/core/test_ml_correctness.py",
        "tests/core/test_model_training_session.py",
    ],
    "src/nettrainer/core/teacher.py": ["tests/core/test_teacher.py"],
    "src/nettrainer/core/model.py": [
        "tests/core/test_ml_correctness.py",
        "tests/core/test_model_training_session.py",
    ],
    "src/nettrainer/core/training.py": [
        "tests/core/test_ml_correctness.py",
        "tests/core/test_model_training_session.py",
    ],
    "src/nettrainer/core/experiments.py": ["tests/core/test_storage_experiments_analysis.py"],
    "src/nettrainer/core/analysis.py": ["tests/core/test_storage_experiments_analysis.py"],
    "src/nettrainer/core/games.py": [
        "tests/core/test_storage_experiments_analysis.py",
        "tests/mcpserver/test_mcpserver.py",
    ],
    "src/nettrainer/core/messages.py": ["tests/test_contracts.py", "tests/test_event_flow.py"],
    "src/nettrainer/core/config.py": ["tests/test_contracts.py", "tests/core/test_model_training_session.py"],
}

PREFIX_MAP: list[tuple[str, list[str]]] = [
    ("src/nettrainer/core/storage/", ["tests/core/test_storage_experiments_analysis.py"]),
    ("src/nettrainer/core/lens/", ["tests/core/test_lens.py"]),
    (
        "src/nettrainer/core/session/",
        [
            "tests/core/test_model_training_session.py",
            "tests/core/test_lens.py",
            "tests/test_event_flow.py",
        ],
    ),
    ("src/nettrainer/service/", ["tests/service/test_service.py", "tests/test_event_flow.py"]),
    ("src/nettrainer/mcpserver/", ["tests/mcpserver/test_mcpserver.py"]),
    ("src/nettrainer/worker/", ["tests/test_event_flow.py", "tests/gui/test_gui.py"]),
    ("src/nettrainer/gui/views/experiments/", ["tests/gui/test_gui.py"]),
    ("src/nettrainer/gui/widgets/common/", ["tests/gui/test_design_system.py", "tests/gui/test_gui.py"]),
    (
        "src/nettrainer/gui/theme.py",
        ["tests/gui/test_design_system.py", "tests/gui/test_gui.py"],
    ),
    (
        "src/nettrainer/gui/i18n/",
        ["tests/gui/test_design_system.py", "tests/gui/test_gui.py"],
    ),
    (
        "src/nettrainer/gui/views/live",
        ["tests/gui/test_design_system.py", "tests/gui/test_gui.py"],
    ),
    (
        "src/nettrainer/gui/views/_live_panels",
        ["tests/gui/test_design_system.py", "tests/gui/test_gui.py"],
    ),
    (
        "src/nettrainer/gui/widgets/net3d",
        ["tests/gui/test_design_system.py", "tests/gui/test_gui.py"],
    ),
    (
        "src/nettrainer/gui/widgets/_net3d_math",
        ["tests/gui/test_design_system.py", "tests/gui/test_gui.py"],
    ),
    ("src/nettrainer/gui/", ["tests/gui/test_gui.py"]),
]


def _git_lines(*args: str) -> list[str]:
    res = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return []
    return [line.strip().replace("\\", "/") for line in res.stdout.splitlines() if line.strip()]


def _changed_files() -> list[str]:
    files: set[str] = set()
    base = _git_lines("merge-base", "HEAD", "develop")
    if base:
        files.update(_git_lines("diff", "--name-only", base[0]))
    files.update(_git_lines("diff", "--name-only"))
    files.update(_git_lines("diff", "--cached", "--name-only"))
    files.update(_git_lines("ls-files", "--others", "--exclude-standard"))
    if not files:
        files.update(_git_lines("diff", "--name-only", "HEAD~1", "HEAD"))
    return sorted(files)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    changed = _changed_files()
    selected: list[str] = []

    def add(path: str) -> None:
        if path not in selected and (root / path).exists():
            selected.append(path)

    src_changed = False
    for f in changed:
        if f.startswith("tests/") and f.endswith(".py") and Path(f).name != "conftest.py":
            add(f)
            continue
        if f.startswith("src/"):
            src_changed = True
        if f in DIRECT_MAP:
            for t in DIRECT_MAP[f]:
                add(t)
            continue
        for prefix, tests in PREFIX_MAP:
            if f.startswith(prefix):
                for t in tests:
                    add(t)
                break

    if src_changed or not selected:
        add("tests/test_contracts.py")

    selected = selected[:MAX_FILES]
    has_gui = any(t.startswith("tests/gui/") for t in selected)
    flags = ["-q", "-x"]
    if has_gui:
        flags.extend(["-m", '"not slow"'])
    else:
        flags.extend(["-p", "no:pytest-qt"])

    cmd = f"uv run pytest {' '.join(flags)} {' '.join(selected)}"
    if "--list" in sys.argv[1:]:
        print("\n".join(selected))
    else:
        print(cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
