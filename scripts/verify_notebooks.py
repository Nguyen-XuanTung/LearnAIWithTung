#!/usr/bin/env python3
"""Validate and execute Jupyter notebooks top-to-bottom on CPU."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from local_paths import scrub_notebook_outputs

ROOT = Path(__file__).resolve().parent.parent
CURRICULUM_PATH = ROOT / "content" / "curriculum.json"
NOTEBOOKS_DIR = ROOT / "notebooks"
DOWNLOADS_NOTEBOOKS_DIR = ROOT / "public" / "downloads" / "notebooks"

ABS_PATH_RE = re.compile(r"(?:^|[\s'\"])(?:[A-Za-z]:\\(?![ntr])|/Users/|/home/|C:/Users/)")
SECRET_RE = re.compile(r"(AIza[0-9A-Za-z\-_]{30,}|sk-[0-9A-Za-z]{20,}|ghp_[0-9A-Za-z]{20,})")


def verify_notebook_path(
    item_id: str,
    group: str,
    nb_path: Path,
    dl_path: Path,
    timeout: int = 60,
    write_outputs: bool = True,
    execute: bool = True,
) -> dict[str, object]:
    if not nb_path.exists():
        return {"id": item_id, "course": group, "status": "MISSING", "error": f"Missing {nb_path}"}

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    if "kernelspec" not in nb.metadata:
        nb.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }

    # Check static hygiene before running
    for idx, cell in enumerate(nb.cells):
        src = cell.get("source", "")
        if ABS_PATH_RE.search(src):
            return {"id": item_id, "course": group, "status": "FAIL", "error": f"Hardcoded absolute path in cell {idx}"}
        if SECRET_RE.search(src):
            return {"id": item_id, "course": group, "status": "FAIL", "error": f"Potential secret in cell {idx}"}

    elapsed = 0.0
    if execute:
        old_mpl = os.environ.get("MPLBACKEND")
        old_io = os.environ.get("PYTHONIOENCODING")
        # Unset Agg so ipykernel uses matplotlib_inline and embeds real PNG plot outputs
        os.environ.pop("MPLBACKEND", None)
        os.environ["PYTHONIOENCODING"] = "utf-8"

        t0 = time.perf_counter()
        try:
            client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
            client.execute()
        except Exception as exc:
            return {"id": item_id, "course": group, "status": "FAIL", "error": str(exc)}
        finally:
            if old_mpl is None:
                os.environ.pop("MPLBACKEND", None)
            else:
                os.environ["MPLBACKEND"] = old_mpl
            if old_io is None:
                os.environ.pop("PYTHONIOENCODING", None)
            else:
                os.environ["PYTHONIOENCODING"] = old_io

        elapsed = round(time.perf_counter() - t0, 3)

        # Ensure no cell error outputs
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        return {
                            "id": item_id,
                            "course": group,
                            "status": "FAIL",
                            "error": f"Cell {idx} error: {out.get('ename')}: {out.get('evalue')}",
                        }

        scrub_notebook_outputs(nb)
        if write_outputs:
            nbformat.write(nb, nb_path)

    dl_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(nb_path, dl_path)

    return {
        "id": item_id,
        "course": group,
        "status": "PASS",
        "elapsedSec": elapsed,
        "cellCount": len(nb.cells),
    }


def is_lecture_lesson(course: str, lesson_id: str) -> bool:
    md_path = ROOT / "content" / course / f"{lesson_id}.md"
    if not md_path.exists():
        return False
    head = md_path.read_text(encoding="utf-8").split("---", 2)
    return len(head) >= 3 and re.search(r"^format:\s*lecture\s*$", head[1], re.M) is not None


def verify_notebook(lesson: dict[str, object], timeout: int = 60, write_outputs: bool = True) -> dict[str, object]:
    lesson_id = str(lesson["id"])
    course = str(lesson["course"])
    nb_path = NOTEBOOKS_DIR / course / f"{lesson_id}.ipynb"
    dl_path = DOWNLOADS_NOTEBOOKS_DIR / course / f"{lesson_id}.ipynb"
    if not nb_path.exists() and is_lecture_lesson(course, lesson_id):
        # Lecture-format lessons ship a verified .py example instead of a notebook.
        return {"id": lesson_id, "course": course, "status": "SKIP", "reason": "lecture lesson without notebook"}
    return verify_notebook_path(lesson_id, course, nb_path, dl_path, timeout=timeout, write_outputs=write_outputs, execute=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and execute Jupyter notebooks.")
    parser.add_argument("--course", help="Verify notebooks for a single course.")
    parser.add_argument("--lesson", help="Verify notebook for a single lesson ID.")
    parser.add_argument("--projects", action="store_true", help="Verify project starter and solution notebooks.")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--smoke", action="store_true", help="Do not rewrite executed outputs in place.")
    args = parser.parse_args()

    if args.projects:
        proj_path = ROOT / "content" / "projects" / "projects.json"
        if not proj_path.exists():
            proj_path = ROOT / "src" / "generated" / "projects.json"
        projects = json.loads(proj_path.read_text(encoding="utf-8"))
        results = []
        failures = 0
        for pr in projects:
            pid = str(pr["id"])
            st_rel = Path(str(pr["starterNotebook"]))
            so_rel = Path(str(pr["solutionNotebook"]))
            st_res = verify_notebook_path(
                f"{pid}_starter", "projects", ROOT / st_rel, ROOT / "public" / "downloads" / st_rel,
                timeout=args.timeout, write_outputs=False, execute=False,
            )
            so_res = verify_notebook_path(
                f"{pid}_solution", "projects", ROOT / so_rel, ROOT / "public" / "downloads" / so_rel,
                timeout=args.timeout, write_outputs=not args.smoke, execute=True,
            )
            for res in (st_res, so_res):
                results.append(res)
                if res["status"] != "PASS":
                    failures += 1
                    print(f"[FAIL] {res['id']}: {res.get('error')}")
                else:
                    print(f"[PASS] {res['id']} ({res['elapsedSec']}s, {res['cellCount']} cells)")
        passed = len(results) - failures
        print(f"SUMMARY: {passed}/{len(results)} project notebooks verified.")
        return 1 if failures else 0

    curriculum = json.loads(CURRICULUM_PATH.read_text(encoding="utf-8"))
    lessons = curriculum["lessons"]
    if args.course:
        lessons = [l for l in lessons if l["course"] == args.course]
    if args.lesson:
        lessons = [l for l in lessons if l["id"] == args.lesson]

    results = []
    failures = 0
    for lesson in lessons:
        res = verify_notebook(lesson, timeout=args.timeout, write_outputs=not args.smoke)
        if res["status"] == "SKIP":
            print(f"[SKIP] {res['id']}: {res['reason']}")
            continue
        results.append(res)
        if res["status"] != "PASS":
            failures += 1
            print(f"[FAIL] {res['id']}: {res.get('error')}")
        else:
            print(f"[PASS] {res['id']} ({res['elapsedSec']}s, {res['cellCount']} cells)")

    manifest_path = ROOT / "src" / "generated" / "notebook-manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, object] = {}
    if manifest_path.exists() and (args.course or args.lesson):
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    for res in results:
        existing[str(res["id"])] = res
    manifest_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    passed = len(results) - failures
    print(f"SUMMARY: {passed}/{len(results)} notebooks verified.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
