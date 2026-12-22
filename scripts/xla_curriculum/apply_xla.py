"""Merge the Xử lý ảnh plan and per-lesson metadata (xla_meta/<id>.json) into content/curriculum.json.

Only lessons with a metadata file are touched, so lessons not yet rewritten keep their old entry.
Usage: python scripts/xla_curriculum/apply_xla.py [repo root], then run scripts/validate_content.py, then this script again
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from xla_plan import CH, PLAN  # noqa: E402

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
META_DIR = Path(__file__).parent / "xla_meta"

CHAPTERS = {
    "1": dict(
        pages="17-24",
        summary="Xử lý ảnh là mọi phép biến đổi lên dữ liệu ảnh số nhằm một mục đích: làm ảnh dễ nhìn hơn, lấy thông tin ra khỏi ảnh hoặc lưu, truyền ảnh gọn hơn.",
        goals=[
            "Nói được ảnh vào, kết quả ra của xử lý mức thấp, mức trung và mức cao.",
            "Kể vài ứng dụng quen thuộc và chỉ ra chỗ xử lý ảnh nằm trong đó.",
            "Nêu ba lĩnh vực gần với xử lý ảnh: thị giác máy, nén phim và ảnh, xử lý ảnh viễn thám.",
        ],
        lab=None,
    ),
    "2": dict(
        pages="25-57",
        summary="Từ ánh sáng tới con số: mắt và cảm biến thu ảnh thế nào, lấy mẫu chọn bao nhiêu điểm, lượng tử hóa chọn bao nhiêu mức xám, và ảnh số được cất trong máy ra sao.",
        goals=[
            "Phân biệt lấy mẫu (bao nhiêu điểm ảnh) với lượng tử hóa (bao nhiêu mức xám).",
            "Giải thích vì sao lấy mẫu thưa sinh ra răng cưa và vân giả, còn ít mức xám sinh ra viền giả.",
            "Viết ảnh dưới dạng ma trận và tính dung lượng M × N × k × c bit.",
        ],
        lab="tool=sample",
    ),
    "3": dict(
        pages="59-87",
        summary="Các phép biến đổi nhận một ảnh xám và trả lại một ảnh xám cùng cỡ: trượt cửa sổ để nhân rồi cộng, đổi từng mức xám theo một đường cong, co giãn vật trong ảnh nhị phân, dùng lược đồ xám và miền tần số.",
        goals=[
            "Tính tay kết quả của một cửa sổ 3 × 3 tại một điểm, kể cả ở biên ảnh.",
            "Đoán tác dụng của một cửa sổ từ các hệ số của nó.",
            "Tính ảnh âm tính, luật số mũ, xói mòn, mở rộng, opening, closing trên ví dụ nhỏ.",
            "Lập lược đồ xám và cân bằng lược đồ xám bằng bảng tính.",
            "Nói được tần số thấp, tần số cao của ảnh là gì.",
        ],
        lab="tool=histeq",
    ),
    "4": dict(
        pages="89-150",
        summary="Làm ảnh tốt lên: bớt nhiễu, tăng tương phản, tách vật khỏi nền, sửa ảnh nhị phân, rồi khôi phục ảnh bị nhiễu hoặc bị nhòe khi biết nó hỏng thế nào.",
        goals=[
            "Chọn được giữa lọc trung bình, Gaussian và trung vị khi nhìn loại nhiễu.",
            "Giải thích vì sao làm mượt làm mất biên và vì sao trung vị giữ biên tốt hơn.",
            "Nhận ra các loại nhiễu qua hình dạng lược đồ xám của chúng.",
            "Giải thích vì sao lọc ngược khuếch đại nhiễu và lọc Wiener sửa điều đó thế nào.",
        ],
        lab="tool=noise",
    ),
    "5": dict(
        pages="151-175",
        summary="Một điểm ảnh màu là ba con số. Có nhiều cách chọn ba con số ấy (RGB, CMY, HSI, YCbCr), mỗi cách hợp với một việc: hiển thị, in ấn, chỉnh màu hay nén.",
        goals=[
            "Đổi tay một màu giữa RGB, CMY, HSI và YCbCr.",
            "Biết khi nào xử lý từng kênh, khi nào chỉ xử lý kênh độ sáng.",
            "Tách một vật theo màu và tô màu giả cho ảnh xám.",
        ],
        lab="tool=channels",
    ),
    "6": dict(
        pages="177-200",
        summary="Lấy ra những thứ có ý nghĩa: cạnh là chỗ độ sáng đổi đột ngột, phân vùng là chia ảnh thành vật và nền.",
        goals=[
            "Tính gradient bằng Roberts, Prewitt, Sobel và Laplace trên ma trận nhỏ.",
            "Kể các bước của Canny và tác dụng của từng bước.",
            "Chọn ngưỡng phân vùng từ lược đồ xám và hiểu vì sao tách cạnh chưa phải là phân vùng.",
        ],
        lab="tool=edges",
    ),
    "7": dict(
        pages="201-231",
        summary="Ảnh có nhiều dư thừa nên nén được. Nén không mất thông tin dùng mã thông minh hơn; JPEG chấp nhận mất một ít chi tiết mắt khó thấy để đổi lấy tệp nhỏ hơn nhiều.",
        goals=[
            "Kể ba kiểu dư thừa và tính entropy của một nguồn nhỏ.",
            "Dựng mã Huffman, mã loạt dài, tính tỷ lệ nén.",
            "Mô tả các bước của JPEG và chỉ ra bước nào làm mất thông tin.",
        ],
        lab="tool=jpeg",
    ),
    "A": dict(
        pages="233-275",
        summary="Phần đọc thêm cho ai muốn hiểu sâu: tích chập, Fourier, DCT viết đầy đủ bằng toán, và cách đổi các ví dụ MATLAB của sách sang Python.",
        goals=[],
        lab=None,
    ),
}

DESCRIPTION = (
    "Bám theo bảy chương của giáo trình Lê Thanh Hà. Mỗi bài ngắn chỉ nói vài ý, bắt đầu bằng hình kết quả thật "
    "của thuật toán, rồi mới đến công thức và ví dụ tính tay. Cuối mỗi chương có bài tập kèm gợi ý và lời giải."
)


# Lessons of the core path: what a learner needs to understand each chapter on a first pass. This is
# the website's reading plan, not an exam scope; the course page says so. Exercise lessons, appendices
# and narrower topics are "đọc sau" and stay in the full path.
CORE = {
    "xla-15",
    "xla-18", "xla-19", "xla-20",
    "xla-21", "xla-22", "xla-23", "xla-05", "xla-24", "xla-03", "xla-06",
    "xla-26", "xla-27", "xla-28", "xla-02", "xla-30", "xla-09",
    "xla-33", "xla-35", "xla-10", "xla-36",
    "xla-39", "xla-40", "xla-41", "xla-11", "xla-12",
    "xla-43", "xla-44", "xla-45", "xla-13", "xla-14",
}


def study_minutes(pid: str, planned: int) -> int:
    """Study time covers reading plus figures, code and self-check: at least 1,5 x reading time."""
    gen = ROOT / "src" / "generated" / "lessons" / f"{pid}.json"
    if not gen.exists():
        return planned
    reading = json.loads(gen.read_text(encoding="utf-8")).get("readingMinutes") or 0
    return max(planned, math.ceil(reading * 1.5))


def main() -> None:
    path = ROOT / "content" / "curriculum.json"
    cur = json.loads(path.read_text(encoding="utf-8"))
    lessons = cur["lessons"]
    by_id = {l["id"]: l for l in lessons}
    order = {pid: i + 1 for i, pid in enumerate(p[0] for p in PLAN)}
    written = []
    for pid, ch, section, pages, title, eng, minutes, slug in PLAN:
        mf = META_DIR / f"{pid}.json"
        if not mf.exists():
            # Old lesson not rewritten yet: keep its text and title, but place it in book order.
            if pid in by_id:
                by_id[pid].update(order=order[pid], part=CH[ch], section=section, pages=pages)
            continue
        extra = json.loads(mf.read_text(encoding="utf-8"))
        old = by_id.get(pid, {})
        entry = {
            "id": pid,
            "slug": old.get("slug", slug),
            "course": "image-processing",
            "order": order[pid],
            "title": title,
            "englishTitle": eng,
            "difficulty": "beginner",
            "estimatedMinutes": study_minutes(pid, minutes),
            "prerequisites": extra.get("prerequisites", []),
            "tags": extra.get("tags", []),
            "sources": extra.get("sources", ["xla-lth"]),
            "libraries": extra.get("libraries", []),
            "objectives": extra["objectives"],
            "playground": None,
            "isSupplementary": ch == "A",
            "core": pid in CORE,
            "lede": extra["lede"],
            "pages": pages,
            "section": section,
            "part": CH[ch],
        }
        if pid in by_id:
            idx = lessons.index(by_id[pid])
            lessons[idx] = entry
        else:
            # keep course lessons together: insert after the last image-processing entry
            last = max(i for i, l in enumerate(lessons) if l["course"] == "image-processing")
            lessons.insert(last + 1, entry)
        by_id[pid] = entry
        written.append(pid)
    course = next(c for c in cur["courses"] if c["id"] == "image-processing")
    chapters = []
    for cid, info in CHAPTERS.items():
        ids = [p[0] for p in PLAN if p[1] == cid and p[0] in by_id]
        ex = [p[0] for p in PLAN if p[1] == cid and p[0] in by_id and p[4].startswith("Bài tập")]
        core = [i for i in ids if i not in ex]
        chapters.append(
            {
                "id": cid,
                "title": CH[cid].split(". ", 1)[1],
                "pages": info["pages"],
                "summary": info["summary"],
                "goals": info["goals"],
                "lessons": core,
                **({"exercises": ex[0]} if ex else {}),
                **({"lab": info["lab"]} if info["lab"] else {}),
            }
        )
    course["chapters"] = chapters
    course["description"] = DESCRIPTION
    course["mandatoryCount"] = sum(
        1 for l in lessons if l["course"] == "image-processing" and not l.get("isSupplementary")
    )
    course.pop("outline", None)
    path.write_text(json.dumps(cur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("updated", len(written), "lessons:", " ".join(written))


if __name__ == "__main__":
    main()
