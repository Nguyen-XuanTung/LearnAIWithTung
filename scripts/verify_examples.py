#!/usr/bin/env python3
"""Execute Python teaching examples in .venv and emit verified JSON artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from local_paths import scrub_local_paths

ROOT = Path(__file__).resolve().parent.parent
CURRICULUM_PATH = ROOT / "content" / "curriculum.json"
EXAMPLES_DIR = ROOT / "examples"
GENERATED_EXAMPLES_DIR = ROOT / "src" / "generated" / "examples"
DOWNLOADS_EXAMPLES_DIR = ROOT / "public" / "downloads" / "examples"

SNIPPET_RE = re.compile(r"^#\s*===\s*SNIPPET:\s*([a-zA-Z0-9_-]+)\s*\|\s*(.+?)\s*===\s*$")


def resolve_python() -> str:
    venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    unix_py = ROOT / ".venv" / "bin" / "python"
    if unix_py.exists():
        return str(unix_py)
    return sys.executable


def extract_snippets(code: str) -> list[dict[str, object]]:
    snippets: list[dict[str, object]] = []
    current_key: str | None = None
    current_title: str | None = None
    current_lines: list[str] = []
    start_line = 1

    for idx, line in enumerate(code.splitlines(), start=1):
        match = SNIPPET_RE.match(line)
        if match:
            if current_key is not None:
                snippets.append(
                    {
                        "key": current_key,
                        "title": current_title,
                        "startLine": start_line,
                        "code": "\n".join(current_lines).strip("\n"),
                    }
                )
            current_key = match.group(1)
            current_title = match.group(2)
            current_lines = []
            start_line = idx + 1
        elif current_key is not None:
            current_lines.append(line)

    if current_key is not None:
        snippets.append(
            {
                "key": current_key,
                "title": current_title,
                "startLine": start_line,
                "code": "\n".join(current_lines).strip("\n"),
            }
        )
    return snippets


def run_single_example(py_exe: str, lesson: dict[str, object], timeout: int = 30) -> dict[str, object]:
    lesson_id = str(lesson["id"])
    course = str(lesson["course"])
    src_path = EXAMPLES_DIR / course / f"{lesson_id}.py"
    if not src_path.exists():
        return {"id": lesson_id, "course": course, "status": "MISSING", "error": f"Missing {src_path}"}

    source_text = src_path.read_text(encoding="utf-8")
    sha256 = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    snippets = extract_snippets(source_text)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["MPLBACKEND"] = "Agg"

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [py_exe, str(src_path)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"id": lesson_id, "course": course, "status": "FAIL", "error": f"Timeout after {timeout}s"}

    elapsed = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        return {
            "id": lesson_id,
            "course": course,
            "status": "FAIL",
            "exitCode": proc.returncode,
            "elapsedSec": elapsed,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    if not proc.stdout.strip():
        return {
            "id": lesson_id,
            "course": course,
            "status": "FAIL",
            "exitCode": 0,
            "elapsedSec": elapsed,
            "error": "Example produced empty stdout",
        }

    GENERATED_EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = GENERATED_EXAMPLES_DIR / f"{lesson_id}.json"
    payload = {
        "id": lesson_id,
        "course": course,
        "fileName": f"{lesson_id}.py",
        "sha256": sha256,
        "fullCode": source_text,
        "snippets": snippets,
        "stdout": scrub_local_paths(proc.stdout.rstrip("\n")),
        "stderr": scrub_local_paths(proc.stderr.rstrip("\n")),
        "elapsedSec": elapsed,
        "verified": True,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    dl_dir = DOWNLOADS_EXAMPLES_DIR / course
    dl_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dl_dir / f"{lesson_id}.py")

    return {
        "id": lesson_id,
        "course": course,
        "status": "PASS",
        "elapsedSec": elapsed,
        "sha256": sha256[:12],
        "snippetCount": len(snippets),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute and verify Python teaching examples.")
    parser.add_argument("--course", help="Verify only examples for a specific course.")
    parser.add_argument("--lesson", help="Verify only a specific lesson ID.")
    parser.add_argument("--timeout", type=int, default=60, help="Per-example timeout in seconds.")
    args = parser.parse_args()

    curriculum = json.loads(CURRICULUM_PATH.read_text(encoding="utf-8"))
    lessons = curriculum["lessons"]
    if args.course:
        lessons = [l for l in lessons if l["course"] == args.course]
    if args.lesson:
        lessons = [l for l in lessons if l["id"] == args.lesson]

    if not lessons:
        print("No matching lessons found.")
        return 1

    # Lecture-format lessons may have no runnable example; skip those instead of failing.
    def is_lecture_without_example(lesson: dict[str, object]) -> bool:
        course, lid = str(lesson["course"]), str(lesson["id"])
        if (EXAMPLES_DIR / course / f"{lid}.py").exists():
            return False
        md = ROOT / "content" / course / f"{lid}.md"
        if not md.exists():
            return False
        head = md.read_text(encoding="utf-8").split("---", 2)
        return len(head) >= 3 and re.search(r"^format:\s*lecture\s*$", head[1], re.M) is not None

    skipped = [l for l in lessons if is_lecture_without_example(l)]
    lessons = [l for l in lessons if not is_lecture_without_example(l)]
    if skipped:
        print(f"Skipping {len(skipped)} lecture lessons without a Python example.")

    py_exe = resolve_python()
    results = []
    failures = 0
    for lesson in lessons:
        res = run_single_example(py_exe, lesson, timeout=args.timeout)
        results.append(res)
        if res["status"] != "PASS":
            failures += 1
            print(f"[FAIL] {res['id']}: {res.get('error') or res.get('stderr')}")
        else:
            print(f"[PASS] {res['id']} ({res['elapsedSec']}s, {res['snippetCount']} snippets)")

    manifest_path = ROOT / "src" / "generated" / "examples-manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, object] = {}
    if manifest_path.exists() and (args.course or args.lesson):
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    for res in results:
        existing[str(res["id"])] = res
    manifest_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    passed = len(results) - failures
    print(f"SUMMARY: {passed}/{len(results)} Python examples verified.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
