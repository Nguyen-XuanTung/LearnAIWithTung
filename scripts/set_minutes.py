"""Write estimatedMinutes for every lecture lesson outside Xử lý ảnh from its main reading path.

The number is the study time of what a learner must read: see study_minutes in validate_content.py.
Xử lý ảnh lessons keep the study time that scripts/xla_curriculum/apply_xla.py sets.
Run after editing lesson prose, then run validate_content.py.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("validate_content", ROOT / "scripts" / "validate_content.py")
vc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vc)  # type: ignore[union-attr]


def main() -> int:
    path = ROOT / "content" / "curriculum.json"
    cur = json.loads(path.read_text(encoding="utf-8"))
    changed = []
    for lesson in cur["lessons"]:
        lid = lesson["id"]
        if lid.startswith("xla-"):
            continue
        md = ROOT / "content" / lesson["course"] / f"{lid}.md"
        if not md.exists():
            continue
        front, body = vc.parse_frontmatter(md.read_text(encoding="utf-8"))
        if front.get("format", "classic") != "lecture":
            continue
        want = vc.study_minutes(body.strip())
        if lesson["estimatedMinutes"] != want:
            changed.append(f"{lid}: {lesson['estimatedMinutes']} -> {want}")
            lesson["estimatedMinutes"] = want
    path.write_text(json.dumps(cur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(changed)} lessons changed")
    for line in changed:
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
