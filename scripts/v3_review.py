"""Build docs/audit/V3_CURRICULUM_REVIEW.md: one row per published lesson.

    .venv/Scripts/python.exe scripts/v3_review.py
    .venv/Scripts/python.exe scripts/v3_review.py --baseline a3cfabf   (once: measure the released lessons)

Inputs:
- content/curriculum.json and src/generated/lessons/*.json (run validate_content.py first): measured
  length of the main reading, figures, sims, diagrams and self-check of each lesson;
- docs/audit/v3_plan.json: the idea to understand and the visuals each lesson needs (written by hand);
- docs/audit/v3_status.json: what was done and checked, and what is still limited (updated by hand
  after each lesson is reworked).

The main reading excludes fenced blocks (code, output, figures), display math, folded callouts (deep,
solution, hint, book, sources) and the optional "Thực hành với code" section, the parts the V3 brief
does not count. Inline math counts as one word. Vietnamese is counted in syllables.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs" / "audit"

FOLDED = re.compile(r"(?m)^> \[!(deep|solution|hint|book|sources)\].*?(?=\n(?!>)|\Z)", re.S)


def main_syllables(body: str) -> int:
    text = re.split(r"(?m)^## Thực hành với code", body)[0]
    text = FOLDED.sub("", text)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    text = re.sub(r"\$[^$\n]+\$", "X", text)
    return len(re.findall(r"\w+", text))


def visuals(body: str) -> dict[str, int]:
    return {
        "fig": len(re.findall(r"^```figure", body, re.M)) + len(re.findall(r"!\[", body)),
        "sim": len(re.findall(r"^```(sim|playground)", body, re.M)),
        "diag": len(re.findall(r"^```(sequence|pipeline|stack|matrix)", body, re.M)),
        "check": len(re.findall(r"\[!solution\]", body)),
    }


def write_baseline(ref: str) -> None:
    """Measure every lesson as released at `ref`, so the review can show before and after."""
    cur = json.loads((ROOT / "content" / "curriculum.json").read_text(encoding="utf-8"))
    out = {"ref": ref, "lessons": {}}
    for lesson in cur["lessons"]:
        lid = lesson["id"]
        raw = subprocess.run(
            ["git", "show", f"{ref}:src/generated/lessons/{lid}.json"], cwd=ROOT, capture_output=True, check=True
        ).stdout.decode("utf-8")
        gen = json.loads(raw)
        body = gen["body"]
        out["lessons"][lid] = {"format": gen["format"], "syllables": main_syllables(body), **visuals(body)}
    (AUDIT / "v3_baseline.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"baseline {ref}: {len(out['lessons'])} lessons")


def main() -> None:
    cur = json.loads((ROOT / "content" / "curriculum.json").read_text(encoding="utf-8"))
    plan = json.loads((AUDIT / "v3_plan.json").read_text(encoding="utf-8"))
    status_path = AUDIT / "v3_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    base_path = AUDIT / "v3_baseline.json"
    baseline = json.loads(base_path.read_text(encoding="utf-8"))["lessons"] if base_path.exists() else {}
    courses = {c["id"]: c for c in cur["courses"]}
    by_course: dict[str, list[dict]] = defaultdict(list)
    for lesson in cur["lessons"]:
        by_course[lesson["course"]].append(lesson)

    order = [cid for g in cur["homeGroups"] for cid in g["courses"]]
    totals = {"lessons": 0, "done": 0, "kept": 0, "todo": 0}
    sections: list[str] = []
    summary_rows: list[str] = []
    for cid in order:
        lessons = sorted(by_course[cid], key=lambda l: l["order"])
        rows = []
        counts = {"done": 0, "kept": 0, "todo": 0}
        for lesson in lessons:
            lid = lesson["id"]
            gen = json.loads((ROOT / "src" / "generated" / "lessons" / f"{lid}.json").read_text(encoding="utf-8"))
            body = gen["body"]
            v = visuals(body)
            syl = main_syllables(body)
            st = status.get(lid, {})
            if cid == "image-processing" and not st:
                st = {
                    "status": "kept",
                    "done": "Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung",
                    "limits": "Theo XLA_OVERHAUL.md",
                }
            state = st.get("status", "todo")
            counts[state] += 1
            idea, visual = plan.get(lid, ["", ""])
            now = (
                f"{gen['format']}, {syl} âm tiết đọc chính ({gen['readingMinutes']} phút), "
                f"hình {v['fig']}, mô phỏng {v['sim']}, sơ đồ {v['diag']}, tự kiểm tra {v['check']}"
            )
            label = {"done": "Đã sửa", "kept": "Giữ nguyên", "todo": "Chưa sửa"}[state]
            b = baseline.get(lid)
            if b and state == "done":
                now += (
                    f" (trước: {b['format']}, {b['syllables']} âm tiết, hình {b['fig']}, "
                    f"mô phỏng {b['sim']}, sơ đồ {b['diag']}, tự kiểm tra {b['check']})"
                )
            rows.append(
                "| "
                + " | ".join(
                    [
                        lid,
                        idea or lesson["title"],
                        now,
                        visual if state == "todo" else st.get("visual", visual),
                        st.get("quick", "") if state != "todo" else "",
                        label + (f". Trước: {st['before']}" if st.get("before") else "") + (f". Đã làm: {st['done']}" if st.get("done") else ""),
                        st.get("limits", ""),
                    ]
                ).replace("\n", " ")
                + " |"
            )
        for k in counts:
            totals[k] += counts[k]
        totals["lessons"] += len(lessons)
        title = courses[cid]["shortTitle"]
        summary_rows.append(f"| {title} | {len(lessons)} | {counts['done']} | {counts['kept']} | {counts['todo']} |")
        sections.append(
            f"## {title} (`{cid}`)\n\n"
            "| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |\n"
            "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
        )

    head = (
        "# Rà soát học liệu đợt V3\n\n"
        "Tệp này do `scripts/v3_review.py` sinh ra từ `content/curriculum.json`, các bài đã dựng trong "
        "`src/generated/lessons`, kế hoạch `docs/audit/v3_plan.json` và trạng thái `docs/audit/v3_status.json`. "
        "Sửa hai tệp JSON rồi chạy lại script, đừng sửa tay tệp này.\n\n"
        "Cột hiện trạng đo phần đọc chính: bỏ code, output, hình, công thức hiển thị, các khối gập (đào sâu, "
        "lời giải, gợi ý, đối chiếu giáo trình, nguồn) và mục Thực hành với code. Tiếng Việt đếm theo âm tiết, "
        "khoảng 200 âm tiết một phút. Mục tiêu V3: phần đọc chính dưới khoảng 700 âm tiết.\n\n"
        "Cột việc đã làm ghi lại lúc viết lại từng bài. Ngày 23/12/2026 bảy tệp dữ liệu mẫu được sinh lại "
        "bằng `scripts/gen_datasets.py` (xem `datasets/README.md`), nên các con số của bài dùng những tệp đó "
        "trong cột này có thể khác bài hiện hành; con số đúng là con số trong bài và trong stdout đã kiểm.\n\n"
        "## Tổng hợp\n\n"
        "| Môn | Số bài | Đã sửa | Giữ nguyên | Chưa sửa |\n|---|---|---|---|---|\n"
        + "\n".join(summary_rows)
        + f"\n| Tổng | {totals['lessons']} | {totals['done']} | {totals['kept']} | {totals['todo']} |\n\n"
    )
    (AUDIT / "V3_CURRICULUM_REVIEW.md").write_text(head + "\n".join(sections), encoding="utf-8")
    print(f"lessons {totals['lessons']}, done {totals['done']}, kept {totals['kept']}, todo {totals['todo']}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--baseline":
        write_baseline(sys.argv[2])
    else:
        main()
