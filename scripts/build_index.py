#!/usr/bin/env python3
"""Generate or verify ``src/INDEX.md`` from AST inspection of ``src/nettrainer/**/*.py``."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

HEADER = (
    "<!-- GENERIERT aus src/nettrainer/**/*.py – nicht hier bearbeiten. "
    "Nach Änderungen `python scripts/build_index.py` ausführen. -->\n"
)


def _extract_symbols(path: Path) -> tuple[int, int, str]:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    lines = text.count("\n") + (0 if text.endswith("\n") or not text else 1)
    size_bytes = len(raw)
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError:
        return lines, size_bytes, "*(SyntaxError)*"

    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                n.name
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not n.name.startswith("_")
            ]
            if methods:
                preview = ", ".join(methods[:6]) + (", …" if len(methods) > 6 else "")
                symbols.append(f"`{node.name}` ({preview})")
            else:
                symbols.append(f"`{node.name}`")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith(
            "_"
        ):
            symbols.append(f"`{node.name}()`")
    return lines, size_bytes, "; ".join(symbols) if symbols else "–"


def render_index(root: Path) -> str:
    pkg_dir = root / "src" / "nettrainer"
    files = sorted(pkg_dir.rglob("*.py"))
    rows = [
        HEADER,
        "# src/INDEX.md — Modul- und Symbolindex\n\n",
        "Generierte Übersicht aller Python-Module unter `src/nettrainer/`.\n\n",
        "| Modul | Zeilen | KB | ~tok | Öffentliche Klassen & Funktionen |\n",
        "|---|---:|---:|---:|---|\n",
    ]
    for f in files:
        rel = f.relative_to(root / "src").as_posix()
        lines, size_b, syms = _extract_symbols(f)
        rows.append(
            f"| `{rel}` | {lines} | {size_b / 1024:.1f} | {size_b // 4} | {syms} |\n"
        )
    return "".join(rows)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_path = root / "src" / "INDEX.md"
    expected = render_index(root)
    if "--check" in sys.argv[1:]:
        if not out_path.exists():
            print("src/INDEX.md fehlt: python scripts/build_index.py", file=sys.stderr)
            return 1
        actual = out_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if actual != expected:
            print("src/INDEX.md veraltet: python scripts/build_index.py", file=sys.stderr)
            return 1
        print(f"src/INDEX.md aktuell ({expected.count(chr(10)) - 6} Module).")
        return 0
    out_path.write_text(expected, encoding="utf-8", newline="\n")
    print(f"src/INDEX.md geschrieben ({expected.count(chr(10)) - 6} Module).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
