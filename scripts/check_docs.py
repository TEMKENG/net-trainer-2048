#!/usr/bin/env python3
"""ICM-Dokumentationsprüfer: prüft alle relativen Markdown-Links, #Anker, @Pointer,
`## Inputs`-Vertragspfade sowie das Verbot vergänglicher Arbeitsbranch-Namen in der Doku.
"""
import re
import sys
import urllib.parse
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SKIP = {"node_modules", "dist", "target", "site", "_archive", "_templates", "raw"}
LINK = re.compile(r"\[[^\]]*\]\((<[^>]+>|[^)\s]+)\)")
TICK = re.compile(r"`([^`\s]+)`")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
IMPORT = re.compile(r"^@(\S+\.md)\s*$")
BRANCH_REF = re.compile(
    r"(?:(?<!/)\b(?:feat|feature|fix|perf|chore|hotfix)/[a-z0-9_-]+(?![a-z0-9_./-])|\bFeature-Branch(?:es)?\b|\bFix-Branch(?:es)?\b|\bFolgebranch(?:es)?\b)",
    re.I,
)


def github_slug(heading_text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", heading_text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"\s", "-", text)
    return text


def lines_outside_fences(body: str):
    fence = None
    for line in body.splitlines():
        s = line.lstrip()
        if s.startswith("```") or s.startswith("~~~"):
            mark = s[:3]
            fence = None if fence == mark else (fence or mark)
            continue
        if fence is None:
            yield line


def collect_anchors(md_path: Path) -> set[str]:
    text = md_path.read_text(encoding="utf-8-sig", errors="replace")
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for line in lines_outside_fences(text):
        m = HEADING.match(line)
        if not m:
            continue
        base = github_slug(m.group(2))
        if not base:
            continue
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        anchors.add(base if idx == 0 else f"{base}-{idx}")
    return anchors


def looks_like_path(s: str) -> bool:
    if any(c in s for c in "{}<>*?|") or re.match(r"^[a-z]+:", s):
        return False
    return "/" in s or bool(re.search(r"\.\w{1,5}$", s))


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    files = sorted(
        f
        for f in root.rglob("*.md")
        if not any(p.startswith(".") or p in SKIP for p in f.relative_to(root).parts[:-1])
    )
    anchor_cache: dict[Path, set[str]] = {}
    broken: list[str] = []
    branch_hits: list[str] = []
    checked = 0

    def check_link(src: Path, rel: str, raw_target: str):
        nonlocal checked
        if re.match(r"^[a-z]+:", raw_target) or "{" in raw_target:
            return
        checked += 1
        target_part, _, frag = raw_target.partition("#")
        target_path = src if not target_part else (src.parent / urllib.parse.unquote(target_part)).resolve()
        if not target_path.exists():
            broken.append(f"{rel}: fehlendes Ziel '{raw_target}'")
            return
        if frag and target_path.suffix.lower() == ".md":
            anchors = anchor_cache.setdefault(target_path, collect_anchors(target_path))
            want = urllib.parse.unquote(frag).lower()
            if want not in anchors:
                broken.append(f"{rel}: fehlender Anker '#{frag}' in '{target_part or src.name}'")

    for f in files:
        rel = f.relative_to(root).as_posix()
        text = f.read_text(encoding="utf-8-sig", errors="replace")
        in_inputs = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if rel != "CHANGELOG.md":
                for m in BRANCH_REF.finditer(line):
                    branch_hits.append(f"{rel}:{lineno}: unerlaubter Branch-Bezug '{m.group(0)}'")

        for line in lines_outside_fences(text):
            h = HEADING.match(line)
            if h:
                in_inputs = h.group(2).strip().lower() == "inputs"
                continue
            imp = IMPORT.match(line.strip())
            if imp and not re.match(r"^(~|/|[A-Za-z]:)", imp.group(1)):
                check_link(f, rel, imp.group(1))
            for m in LINK.finditer(line):
                raw = m.group(1)[1:-1] if m.group(1).startswith("<") else m.group(1)
                check_link(f, rel, raw)
            if in_inputs and re.match(r"\s*[-*]\s", line):
                strict = "reference" in line.lower()
                for m in TICK.finditer(line):
                    p = m.group(1).rstrip(",")
                    if not looks_like_path(p):
                        continue
                    checked += 1
                    hits = [(f.parent / p).resolve(), (root / p).resolve()]
                    if not any(h.exists() or (not strict and h.parent.is_dir()) for h in hits):
                        broken.append(f"{rel}: Input-Pfad `{p}` existiert nicht")

    for err in broken + branch_hits:
        print(err)
    print(
        f"{len(files)} Markdown-Dateien, {checked} Links/Inputs geprüft, "
        f"{len(broken)} gebrochen, {len(branch_hits)} Branch-Bezüge"
    )
    return 1 if (broken or branch_hits) else 0


if __name__ == "__main__":
    sys.exit(main())
