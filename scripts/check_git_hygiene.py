#!/usr/bin/env python3
"""Verify Git repository hygiene (no secrets, local paths, caches, .ai-local, or large binaries)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_PREFIXES = (".ai-local/", ".venv/", "node_modules/", ".runtime/", "dist/")
SECRET_RE = re.compile(r"(AIza[0-9A-Za-z\-_]{30,}|sk-[0-9A-Za-z]{20,}|ghp_[0-9A-Za-z]{20,})")
# A home folder with a concrete user name (drive letter, then Users, then a name; or /home/<name>/, /Users/<name>/),
# plain or JSON-escaped. Teaching placeholders ("...", "TenBan", "<name>") are allowed.
LOCAL_PATH_RE = re.compile(
    r"[A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)(?!\.\.\.|TenBan\b|<)[A-Za-z0-9._-]+"
    r"|(?<![\w.])/(?:home|Users)/(?!\.\.\.|TenBan\b|<)[A-Za-z0-9._-]+/"
)
# Markdown links to file:// open nothing on the site and can carry a local path.
FILE_LINK_RE = re.compile(r"\]\(file://")
TEXT_SUFFIXES = {".md", ".py", ".ts", ".tsx", ".json", ".yml", ".yaml", ".js", ".mjs", ".ipynb", ".txt", ".html", ".css"}
MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB


def main() -> int:
    proc = subprocess.run(["git", "ls-files"], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: git ls-files failed")
        return 1

    tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    errors: list[str] = []

    for rel in tracked:
        if any(rel.startswith(p) for p in FORBIDDEN_PREFIXES):
            errors.append(f"Forbidden tracked path: {rel}")
            continue
        p = ROOT / rel
        if not p.exists():
            continue
        size = p.stat().st_size
        if size > MAX_FILE_BYTES:
            errors.append(f"Tracked file exceeds 2MB ({size} bytes): {rel}")
        if p.suffix.lower() in TEXT_SUFFIXES:
            text = p.read_text(encoding="utf-8", errors="ignore")
            if SECRET_RE.search(text):
                errors.append(f"Potential secret detected in {rel}")
            if LOCAL_PATH_RE.search(text):
                errors.append(f"Local home-folder path in {rel}")
            if p.suffix.lower() == ".md" and FILE_LINK_RE.search(text):
                errors.append(f"Markdown link to file:// in {rel}")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return 1

    print(f"PASS: Git hygiene clean across {len(tracked)} tracked files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
