"""HNS-16: Ghi báo cáo an toàn và đọc CSV có BOM. Chỉ dùng thư viện chuẩn.

"Máy sập" ở đây được giả lập bằng một ngoại lệ ném ra giữa lúc ghi. Mất điện thật có thể để lại
file rỗng hoặc một phần khác, nhưng ý chính giống nhau: ghi thẳng vào file đích thì file đích dở dang.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import tempfile
from pathlib import Path

OLD = "# Doanh thu tháng 11\nTổng: 110,95 triệu đồng\n"
NEW = (
    "# Doanh thu tháng 11\n"
    "Hà Nội: 28,5 triệu đồng\n"
    "Đà Nẵng: 13,5 triệu đồng\n"
    "TP.HCM: 37,95 triệu đồng\n"
    "Tổng: 79,95 triệu đồng\n"
)


# === SNIPPET: write_atomic | Ghi vào file tạm cùng thư mục rồi đổi tên ===
def write_atomic(path, text):
    folder = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)  # đổi tên trên cùng ổ đĩa: hoặc file cũ, hoặc file mới đầy đủ


# === SNIPPET: crash | Sập giữa lúc ghi: ghi thẳng và ghi qua file tạm ===
class Crash(Exception):
    """Giả lập máy sập giữa lúc ghi."""


def write_direct_crash(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text[: len(text) // 2])
        raise Crash


def write_atomic_crash(path, text):
    folder = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text[: len(text) // 2])
        raise Crash  # chưa kịp tới os.replace


def crash_demo() -> None:
    for writer in (write_direct_crash, write_atomic_crash):
        reports = Path(tempfile.mkdtemp(prefix="hns16_")) / "reports"
        reports.mkdir()
        path = reports / "2026-11-doanh-thu.md"
        write_atomic(str(path), OLD)
        try:
            writer(str(path), NEW)
        except Crash:
            pass
        lines = path.read_text(encoding="utf-8").splitlines()
        tmp_left = len(list(reports.glob("*.tmp")))
        print(f"== {writer.__name__} ==")
        print(f"dòng cuối của báo cáo: {lines[-1]!r}")
        print(f"số dòng: {len(lines)}, file .tmp còn lại: {tmp_left}")
        shutil.rmtree(reports.parent)


# === SNIPPET: bom | CSV UTF-8 có BOM: ba byte đầu và tên cột đầu tiên ===
def bom_demo() -> None:
    raw = "\ufeffngay,so_tien\n2026-11-01,9000000\n".encode("utf-8")
    print("7 byte đầu:", raw[:7].hex(" "))
    for enc in ("utf-8", "utf-8-sig"):
        row = next(csv.DictReader(io.StringIO(raw.decode(enc))))
        first = next(iter(row))
        print(f"{enc}: {first!r} dài {len(first)}, có 'ngay': {'ngay' in row}")


# === SNIPPET: main_run | Chạy cả hai ví dụ ===
def main() -> None:
    crash_demo()
    print()
    bom_demo()


if __name__ == "__main__":
    main()
