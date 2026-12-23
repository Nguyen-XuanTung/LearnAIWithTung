#!/usr/bin/env python3
"""Build a lesson notebook from its verified example file.

Lecture lessons (V3) keep the verified example as the single source of code. Their notebook is generated from
it: the code before the first snippet marker, then one markdown heading and one code cell per snippet, in file
order. A first cell makes the notebook run both inside the repository and on Colab: it finds the repository
root, sets __file__ as if the example were run from its own path, and downloads the data files the example
reads when they are missing (on Colab). Which files the example reads is found by running it once with an
audit hook that records every file opened under the repository root.

Run scripts/verify_notebooks.py --lesson <id> afterwards: it executes the notebook, stores the outputs and
copies it to public/downloads.

Usage: build_notebooks.py <lesson-id> [<lesson-id> ...] | --v3-done
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
SNIPPET_RE = re.compile(r"^#\s*===\s*SNIPPET:\s*([a-zA-Z0-9_-]+)\s*\|\s*(.+?)\s*===\s*$")
RAW_BASE = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/"

PROBE = r"""
import os, runpy, sys
root = os.path.realpath(sys.argv[1])
example = os.path.realpath(sys.argv[2])
seen = set()
def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.realpath(os.fsdecode(args[0]))
        if p.startswith(root + os.sep) and os.path.isfile(p):
            seen.add(os.path.relpath(p, root).replace(os.sep, "/"))
sys.addaudithook(hook)
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    runpy.run_path(example, run_name="__main__")
print("\n".join(sorted(seen)))
"""


def data_files(example: Path) -> list[str]:
    """Files under datasets/ or public/ that the example opens when it runs."""
    out = subprocess.run(
        [sys.executable, "-c", PROBE, str(ROOT), str(example)],
        capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True,
        env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"},
    )
    files = [line for line in out.stdout.splitlines() if line.startswith(("datasets/", "public/"))]
    return sorted(set(files))


def split_snippets(source: str) -> tuple[str, list[tuple[str, str]]]:
    preamble: list[str] = []
    snippets: list[tuple[str, list[str]]] = []
    for line in source.splitlines():
        m = SNIPPET_RE.match(line)
        if m:
            snippets.append((m.group(2), []))
        elif snippets:
            snippets[-1][1].append(line)
        else:
            preamble.append(line)
    clean = [(label, "\n".join(lines).strip("\n")) for label, lines in snippets]
    return "\n".join(preamble).strip("\n"), clean


def opencv_pin() -> str:
    """The OpenCV version the examples were verified with, as pinned in requirements/dl-cv-nlp.txt."""
    for line in (ROOT / "requirements" / "dl-cv-nlp.txt").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("opencv-python-headless=="):
            return line.strip().split("==", 1)[1]
    raise SystemExit("requirements/dl-cv-nlp.txt must pin opencv-python-headless")


def setup_cell(course: str, lesson_id: str, files: list[str], uses_cv2: bool = False) -> str:
    listed = "".join(f'    "{f}",\n' for f in files)
    version_check = ""
    if uses_cv2:
        short = ".".join(opencv_pin().split(".")[:3])
        version_check = (
            "\n\nimport cv2\n"
            f'print("OpenCV đang dùng:", cv2.__version__, "| bản đã kiểm chứng: {short}")'
        )
    return (
        "# Chạy được trong repo (Jupyter mở ở thư mục bất kỳ bên trong repo) và trên Colab.\n"
        "# __file__ được đặt như khi chạy file ví dụ, để các đường dẫn dữ liệu trong ví dụ vẫn đúng.\n"
        "from pathlib import Path\n"
        "import urllib.request\n\n"
        'ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "examples").is_dir()), Path.cwd())\n'
        f'__file__ = str(ROOT / "examples" / "{course}" / "{lesson_id}.py")\n'
        f"DATA_FILES = [\n{listed}]\n"
        "for rel in DATA_FILES:\n"
        "    target = ROOT / rel\n"
        "    if not target.exists():\n"
        "        target.parent.mkdir(parents=True, exist_ok=True)\n"
        f'        urllib.request.urlretrieve("{RAW_BASE}" + rel, target)\n'
        'print("Số file dữ liệu:", len(DATA_FILES))' + version_check
    )


def build(lesson: dict[str, object]) -> Path:
    course, lesson_id, title = str(lesson["course"]), str(lesson["id"]), str(lesson["title"])
    example = ROOT / "examples" / course / f"{lesson_id}.py"
    if not example.exists():
        raise SystemExit(f"{lesson_id}: no example file {example.relative_to(ROOT)}")
    preamble, snippets = split_snippets(example.read_text(encoding="utf-8"))
    if not snippets:
        raise SystemExit(f"{lesson_id}: example has no snippet markers")
    files = data_files(example)
    rel = f"examples/{course}/{lesson_id}.py"
    uses_cv2 = bool(re.search(r"^\s*import cv2\b", example.read_text(encoding="utf-8"), flags=re.M))
    cv2_note = (
        f"\n\nSố in ra đã kiểm chứng với OpenCV `opencv-python-headless=={opencv_pin()}`, phiên bản ghim trong "
        "`requirements/dl-cv-nlp.txt`. Colab có thể cài sẵn bản khác; ô đầu tiên in bản đang dùng để bạn so. "
        "Khi số lệch, cài đúng bản đã ghim."
        if uses_cv2
        else ""
    )
    cells = [
        nbformat.v4.new_markdown_cell(
            f"# {title}\n\n"
            f"Notebook này được sinh tự động từ `{rel}`, file ví dụ đã chạy kiểm chứng của bài. "
            "Mỗi ô dưới đây là một đoạn của file đó, theo đúng thứ tự. Chạy lần lượt từ trên xuống.\n\n"
            "Trên Colab, ô đầu tiên tải các file dữ liệu mà ví dụ cần từ GitHub." + cv2_note
        ),
        nbformat.v4.new_code_cell(setup_cell(course, lesson_id, files, uses_cv2)),
    ]
    if preamble:
        cells.append(nbformat.v4.new_code_cell(preamble))
    for label, code in snippets:
        cells.append(nbformat.v4.new_markdown_cell(f"## {label}"))
        cells.append(nbformat.v4.new_code_cell(code))
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["generated_from"] = rel
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"{lesson_id}-{i:02d}"
    out = ROOT / "notebooks" / course / f"{lesson_id}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    return out


def main() -> int:
    args = sys.argv[1:]
    curriculum = json.loads((ROOT / "content" / "curriculum.json").read_text(encoding="utf-8"))
    lessons = {str(l["id"]): l for l in curriculum["lessons"]}
    if args == ["--v3-done"]:
        status = json.loads((ROOT / "docs" / "audit" / "v3_status.json").read_text(encoding="utf-8"))
        ids = [k for k, v in status.items() if v.get("status") == "done"
               and (ROOT / "notebooks" / str(lessons[k]["course"]) / f"{k}.ipynb").exists()]
    else:
        ids = args
    if not ids:
        print(__doc__)
        return 2
    for lesson_id in ids:
        path = build(lessons[lesson_id])
        print(f"[built] {lesson_id} -> {path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
